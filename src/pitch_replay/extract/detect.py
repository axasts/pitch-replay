"""Replaceable detectors exchanging BGR input and plain detection tables."""

from pathlib import Path
from typing import Protocol
from collections.abc import Iterable
import cv2
import numpy as np
import pandas as pd
from . import import_ultralytics
from .device import select_device

DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "confidence", "cls"]


class Detector(Protocol):
    def detect(self, frames: Iterable[tuple[int, np.ndarray]]) -> pd.DataFrame: ...


class RFDetrDetector:
    def __init__(
        self,
        size: str = "nano",
        resolution: int = 768,
        device: str = "auto",
        person_conf: float = 0.3,
        ball_conf: float = 0.15,
        weights: Path | None = None,
        class_map: dict[int, str] | None = None,
        batch: int = 4,
    ):
        if size not in ("nano", "small", "medium", "large"):
            raise ValueError("Apache sizes: nano, small, medium, large")
        if batch < 1 or resolution < 1:
            raise ValueError("batch and resolution must be positive")
        self.size, self.resolution, self.device = size, resolution, device
        self.person_conf, self.ball_conf, self.weights = person_conf, ball_conf, weights
        self.class_map = (
            class_map if class_map is not None else {1: "person", 37: "ball"}
        )
        self.batch = batch
        self._model = None

    def _load(self):
        if self._model is None:
            import rfdetr

            cls = getattr(
                rfdetr,
                {
                    "nano": "RFDETRNano",
                    "small": "RFDETRSmall",
                    "medium": "RFDETRMedium",
                    "large": "RFDETRLarge",
                }[self.size],
            )
            kwargs = {
                "resolution": self.resolution,
                "device": select_device(self.device),
            }
            if self.weights is not None:
                kwargs["pretrain_weights"] = str(Path(self.weights).resolve())
            self._model = cls(**kwargs)
        return self._model

    def detect(self, frames: Iterable[tuple[int, np.ndarray]]) -> pd.DataFrame:
        rows, pending = [], []

        def flush():
            model = self._load()
            predictions = model.predict(
                [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for _, im in pending],
                threshold=min(self.person_conf, self.ball_conf),
            )
            if not isinstance(predictions, list):
                predictions = [predictions]
            for (f, _), det in zip(pending, predictions, strict=True):
                for box, conf, category in zip(det.xyxy, det.confidence, det.class_id):
                    role = self.class_map.get(int(category))
                    threshold = self.ball_conf if role == "ball" else self.person_conf
                    if (
                        role in ("person", "ball", "referee", "goalkeeper")
                        and conf >= threshold
                    ):
                        rows.append((f, *map(float, box), float(conf), role))
            pending.clear()

        for item in frames:
            pending.append(item)
            if len(pending) == self.batch:
                flush()
        if pending:
            flush()
        return pd.DataFrame(rows, columns=DET_COLUMNS)


class UltralyticsDetector:
    def __init__(
        self,
        weights: Path,
        device: str = "auto",
        imgsz: int = 1280,
        class_map: dict[int, str] | None = None,
    ):
        self.model = import_ultralytics()(str(weights))
        self.weights, self.device, self.imgsz = Path(weights), device, imgsz
        # Standard COCO YOLO indices; custom football models should supply a map.
        self.class_map = (
            class_map if class_map is not None else {0: "person", 32: "ball"}
        )

    def detect(self, frames):
        from .auto_pitch import as_numpy

        rows = []
        for f, image in frames:
            prediction = self.model.predict(
                image,
                device=select_device(self.device),
                imgsz=self.imgsz,
                conf=0.15,
                verbose=False,
            )[0]
            boxes = prediction.boxes
            if boxes is None:
                continue
            for box, conf, c in zip(
                as_numpy(boxes.xyxy), as_numpy(boxes.conf), as_numpy(boxes.cls)
            ):
                name = self.class_map.get(int(c))
                if name in ("person", "ball", "referee", "goalkeeper"):
                    rows.append((f, *box, float(conf), name))
        return pd.DataFrame(rows, columns=DET_COLUMNS)


class FakeDetector:
    def __init__(self, boxes: pd.DataFrame, drop_ball_every: int = 0):
        self.boxes, self.drop_ball_every = boxes.copy(), drop_ball_every

    def detect(self, frames):
        selected = {f for f, _ in frames}
        df = self.boxes.loc[self.boxes.frame.isin(selected)].copy()
        if "cls" not in df:
            df["cls"] = df.role.map(
                {"ball": "ball", "referee": "referee", "goalkeeper": "goalkeeper"}
            ).fillna("person")
        if "confidence" not in df:
            df["confidence"] = 1.0
        if self.drop_ball_every:
            df = df.loc[~(df.cls.eq("ball") & df.frame.mod(self.drop_ball_every).eq(0))]
        return df.reindex(columns=DET_COLUMNS).reset_index(drop=True)


def tile_windows(width: int, height: int, tile: int, overlap: float = 0.25):
    """Overlapping square-ish windows covering the image; one window if it fits."""
    if tile <= 0 or not 0 <= overlap < 1:
        raise ValueError("tile must be positive and overlap in [0, 1)")

    def starts(size):
        if size <= tile:
            return [0]
        stride = max(1, int(tile * (1 - overlap)))
        s = list(range(0, size - tile, stride))
        return s + [size - tile]

    tw, th = min(tile, width), min(tile, height)
    return [(x, y, tw, th) for y in starts(height) for x in starts(width)]


def _nms(df: pd.DataFrame, iou: float) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.sort_values("confidence", ascending=False)
    b = df[["x1", "y1", "x2", "y2"]].to_numpy(float)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep, alive = [], np.ones(len(b), bool)
    for i in range(len(b)):
        if not alive[i]:
            continue
        keep.append(i)
        xx1, yy1 = np.maximum(b[i, 0], b[:, 0]), np.maximum(b[i, 1], b[:, 1])
        xx2, yy2 = np.minimum(b[i, 2], b[:, 2]), np.minimum(b[i, 3], b[:, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        # Intersection over the smaller box also merges a partial edge box
        # into the full box of the same person from a neighbouring tile.
        overlap = np.maximum(
            inter / (area[i] + area - inter + 1e-9),
            inter / (np.minimum(area[i], area) + 1e-9),
        )
        alive &= overlap < iou
    return df.iloc[keep]


def _content_box(image, threshold: int = 12):
    """Bounding box (x, y, w, h) of pixels brighter than near-black bars."""
    bright = image.max(axis=2) > threshold if image.ndim == 3 else image > threshold
    rows = np.flatnonzero(bright.mean(axis=1) > 0.02)
    cols = np.flatnonzero(bright.mean(axis=0) > 0.02)
    if not len(rows) or not len(cols):
        return 0, 0, 0, 0
    return int(cols[0]), int(rows[0]), int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1)


class TiledDetector:
    """Run a detector on overlapping tiles so distant small players are larger.

    Wide panoramic frames are otherwise shrunk to the model resolution, which
    makes far-side players a few pixels tall. Boxes cut by an interior tile
    edge are dropped when a neighbouring tile sees that area fully, then
    duplicates from overlaps are merged per class.
    """

    def __init__(self, base, tile: int = 960, overlap: float = 0.25, iou: float = 0.5):
        tile_windows(tile, tile, tile, overlap)  # validate arguments
        self.base, self.tile, self.overlap, self.iou = base, tile, overlap, iou

    def detect(self, frames):
        parts = []
        for f, image in frames:
            # Letterboxed panoramas: tile only the picture, not the black bars.
            ox, oy, w, h = _content_box(image)
            if w == 0 or h == 0:
                continue
            content = image[oy : oy + h, ox : ox + w]
            windows = tile_windows(w, h, self.tile, self.overlap)
            found = self.base.detect(
                (k, content[y : y + th, x : x + tw])
                for k, (x, y, tw, th) in enumerate(windows)
            )
            rows = []
            for k, (x, y, tw, th) in enumerate(windows):
                d = found.loc[found.frame.eq(k)].copy()
                if d.empty:
                    continue
                edge = 2.0
                cut = (
                    ((d.x1 <= edge) & (x > 0))
                    | ((d.y1 <= edge) & (y > 0))
                    | ((d.x2 >= tw - edge) & (x + tw < w))
                    | ((d.y2 >= th - edge) & (y + th < h))
                )
                d = d.loc[~cut]
                d[["x1", "x2"]] += x + ox
                d[["y1", "y2"]] += y + oy
                rows.append(d)
            if not rows:
                continue
            merged = pd.concat(rows, ignore_index=True)
            merged["frame"] = f
            parts.append(
                pd.concat(
                    [_nms(g, self.iou) for _, g in merged.groupby("cls")],
                    ignore_index=True,
                )
            )
        if not parts:
            return pd.DataFrame(columns=DET_COLUMNS)
        return pd.concat(parts, ignore_index=True).reindex(columns=DET_COLUMNS)
