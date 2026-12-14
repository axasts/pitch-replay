"""One-off calibration of a fixed (possibly distorted, panoramic) camera.

A stitched panoramic camera bends straight pitch lines, so no single
homography maps its pixels to the pitch. This module fits a smooth
image-to-pitch warp once, from clicked landmarks plus extra points on
known lines, and then *rectifies* every frame: the rectified image is the
closest perspective view of the pitch, where one homography ``H`` is exact.
The rest of the pipeline then runs unchanged on rectified frames with a
fixed ``H``, so detection, tracking, colours and annotation all share one
pixel space.

The calibration is saved as JSON and reused for every match recorded by
the same, unmoved camera at the same output resolution.
"""

from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from ..tracking import Segment
from .calibration import FrameMapping
from .homography import CalibrationError, project
from .pitch_model import landmarks

FORMAT_VERSION = 1
# Named straight lines that extra points can be clicked on. Value: (axis, coordinate fn).
LINE_NAMES = (
    "touchline_far",
    "touchline_near",
    "goal_line_left",
    "goal_line_right",
    "halfway_line",
)


def line_constraint(name: str, length: float, width: float) -> tuple[int, float]:
    """Return (axis, value): points on the line have ``pitch[axis] == value``."""
    table = {
        "touchline_far": (1, -width / 2),
        "touchline_near": (1, width / 2),
        "goal_line_left": (0, -length / 2),
        "goal_line_right": (0, length / 2),
        "halfway_line": (0, 0.0),
    }
    if name not in table:
        raise ValueError(f"unknown line {name!r}; expected one of {LINE_NAMES}")
    return table[name]


@dataclass
class FixedCameraCalibration:
    image_width: int
    image_height: int
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    points: dict[str, tuple[float, float]] = field(default_factory=dict)
    line_points: list[tuple[str, float, float]] = field(default_factory=list)
    smoothing: float = 0.0
    video: str | None = None
    frame: int = 0


def save_fixed_calibration(c: FixedCameraCalibration, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"format_version": FORMAT_VERSION, "kind": "fixed_camera", **asdict(c)}
    path.write_text(json.dumps(data, indent=2) + "\n")


def load_fixed_calibration(path: Path) -> FixedCameraCalibration:
    data = json.loads(Path(path).read_text())
    if data.pop("format_version", None) != FORMAT_VERSION or data.pop("kind", None) != "fixed_camera":
        raise ValueError(f"{path} is not a fixed-camera calibration (format 1)")
    data["points"] = {n: tuple(p) for n, p in data.get("points", {}).items()}
    data["line_points"] = [tuple(p) for p in data.get("line_points", [])]
    c = FixedCameraCalibration(**data)
    table = landmarks(c.pitch_length, c.pitch_width)
    unknown = set(c.points) - set(table)
    if unknown:
        raise ValueError(f"unknown landmarks: {sorted(unknown)}")
    for name, *_ in c.line_points:
        line_constraint(name, c.pitch_length, c.pitch_width)
    return c


class _Warp:
    """Homography plus thin-plate-spline residual: smooth and exact at sparse points."""

    def __init__(self, src, dst, smoothing):
        src, dst = np.asarray(src, float), np.asarray(dst, float)
        H, _ = cv2.findHomography(src, dst, 0)
        if H is None or not np.isfinite(H).all():
            raise CalibrationError("degenerate landmark basis")
        H = H / H[2, 2]
        # H and -H are the same mapping; choose the sign that puts the clicked
        # points in front of the camera, so "denominator > 0" means ground.
        if np.median(np.column_stack((src, np.ones(len(src)))) @ H[2]) < 0:
            H = -H
        self.H = H
        base = project(self.H, src)
        self.scale = float(np.std(src)) or 1.0
        self.offset = src.mean(axis=0)
        self.rbf = RBFInterpolator(
            (src - self.offset) / self.scale,
            dst - base,
            kernel="thin_plate_spline",
            degree=1,
            smoothing=smoothing,
        )

    def __call__(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        return project(self.H, pts) + self.rbf((pts - self.offset) / self.scale)


@dataclass
class FixedCameraModel:
    """Fitted warp. ``H`` maps *rectified* pixels to pitch metres exactly."""

    calibration: FixedCameraCalibration
    H: np.ndarray
    error_m: float
    image_to_pitch: _Warp
    pitch_to_image: _Warp
    map_x: np.ndarray
    map_y: np.ndarray

    def rectify(self, image: np.ndarray) -> np.ndarray:
        return cv2.remap(
            image, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    def source_to_pitch(self, pts):
        return self.image_to_pitch(pts)

    def boxes_to_rectified(self, dets):
        """Move source-frame detection boxes into rectified pixels.

        Detection runs on the original frames, where people stand upright;
        rectification shears tall objects. Each box keeps its size and is
        moved so its ground point (feet; centre for the ball) lands on the
        rectified pixel of the same pitch position.
        """
        out = dets.copy()
        if out.empty:
            return out
        ball = out.cls.eq("ball").to_numpy()
        cx = ((out.x1 + out.x2) / 2).to_numpy(float)
        gy = np.where(ball, (out.y1 + out.y2) / 2, out.y2).astype(float)
        pitch = self.image_to_pitch(np.column_stack((cx, gy)))
        q = project(np.linalg.inv(self.H), pitch)
        dx, dy = q[:, 0] - cx, q[:, 1] - gy
        out[["x1", "x2"]] = out[["x1", "x2"]].add(dx, axis=0)
        out[["y1", "y2"]] = out[["y1", "y2"]].add(dy, axis=0)
        return out.loc[np.isfinite(q).all(axis=1)].reset_index(drop=True)


def _correspondences(c: FixedCameraCalibration, warp=None):
    table = landmarks(c.pitch_length, c.pitch_width)
    # Alias names share coordinates; keep one image point per pitch point.
    unique = {}
    for name, px in c.points.items():
        unique.setdefault(table[name], px)
    img = [px for px in unique.values()]
    pitch = [list(p) for p in unique]
    if warp is not None:
        for name, x, y in c.line_points:
            axis, value = line_constraint(name, c.pitch_length, c.pitch_width)
            estimate = warp([(x, y)])[0]
            estimate[axis] = value
            # A point clicked on top of another adds nothing and makes the
            # spline system singular.
            if min(np.hypot(px - x, py - y) for px, py in img) < 1.0:
                continue
            img.append((x, y))
            pitch.append(list(estimate))
    return np.array(img, float), np.array(pitch, float)


def _fit_warp(c: FixedCameraCalibration, iterations: int = 6):
    img, pitch = _correspondences(c)
    if len(img) < 6:
        raise CalibrationError(
            f"at least six distinct landmarks required, got {len(img)}"
        )
    warp = _Warp(img, pitch, c.smoothing)
    # Points on lines only constrain one coordinate: alternate between
    # snapping their estimate onto the line and refitting.
    for _ in range(iterations if c.line_points else 0):
        img, pitch = _correspondences(c, warp)
        warp = _Warp(img, pitch, c.smoothing)
    return warp, img, pitch


def leave_one_out_error(c: FixedCameraCalibration) -> float:
    """RMS metres predicting each named landmark from a fit without it."""
    table = landmarks(c.pitch_length, c.pitch_width)
    names = list({table[n]: n for n in c.points}.values())
    errors = []
    for name in names:
        reduced = FixedCameraCalibration(
            **{**asdict(c), "points": {n: p for n, p in c.points.items() if table[n] != table[name]}}
        )
        try:
            warp, _, _ = _fit_warp(reduced)
        except (CalibrationError, np.linalg.LinAlgError, ValueError):
            continue
        errors.append(np.linalg.norm(warp([c.points[name]])[0] - table[name]))
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")


def fit_fixed_camera(
    c: FixedCameraCalibration, grid_step: int = 8, margin_m: float = 15.0
) -> FixedCameraModel:
    warp, img, pitch = _fit_warp(c)
    inverse = _Warp(pitch, img, c.smoothing)
    # The rectified view is the best single-homography camera through the clicks.
    H = warp.H
    w, h = c.image_width, c.image_height
    xs = np.arange(0, w + grid_step, grid_step, dtype=float)
    ys = np.arange(0, h + grid_step, grid_step, dtype=float)
    gx, gy = np.meshgrid(xs, ys)
    q = np.column_stack((gx.ravel(), gy.ravel()))
    denom = np.column_stack((q, np.ones(len(q)))) @ H[2]
    ground = project(H, q)
    lim = np.array([c.pitch_length / 2 + margin_m, c.pitch_width / 2 + margin_m])
    valid = (denom > 0) & np.isfinite(ground).all(axis=1) & (np.abs(ground) <= lim).all(axis=1)
    if valid.sum() < 16:
        raise CalibrationError("calibration leaves no visible pitch area")
    disp = np.zeros_like(q)
    disp[valid] = inverse(ground[valid]) - q[valid]
    # Beyond the pitch and margin (sky, stands) keep the displacement of the
    # nearest valid grid point, so the rectified image stays continuous.
    shape = gx.shape
    invalid = (~valid).reshape(shape).astype(np.uint8)
    if invalid.any():
        _, labels = cv2.distanceTransformWithLabels(
            invalid, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        zero_idx = np.flatnonzero(invalid.ravel() == 0)
        # Labels enumerate zero pixels in raster order.
        lut = np.zeros(labels.max() + 1, int)
        lut[1 : len(zero_idx) + 1] = zero_idx
        nearest = lut[labels.ravel()]
        disp[~valid] = disp[nearest[~valid]]
    dx = disp[:, 0].reshape(shape).astype(np.float32)
    dy = disp[:, 1].reshape(shape).astype(np.float32)
    full_x, full_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    # The warp is smooth, so a coarse grid upsampled bilinearly is enough.
    map_x = full_x + _upsample(dx, grid_step, w, h)
    map_y = full_y + _upsample(dy, grid_step, w, h)
    return FixedCameraModel(c, H, leave_one_out_error(c), warp, inverse, map_x, map_y)


def _upsample(grid: np.ndarray, step: int, w: int, h: int) -> np.ndarray:
    """Bilinear interpolation of a grid whose node (i, j) is pixel (j*step, i*step)."""
    x = np.arange(w, dtype=np.float32) / step
    y = np.arange(h, dtype=np.float32) / step
    x0 = np.minimum(x.astype(int), grid.shape[1] - 2)
    y0 = np.minimum(y.astype(int), grid.shape[0] - 2)
    fx, fy = (x - x0)[None, :], (y - y0)[:, None]
    a = grid[y0][:, x0]
    b = grid[y0][:, x0 + 1]
    c = grid[y0 + 1][:, x0]
    d = grid[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy).astype(np.float32)


class RectifiedReader:
    """VideoReader facade that serves rectified frames of the same size."""

    def __init__(self, reader, model: FixedCameraModel):
        info = reader.info
        c = model.calibration
        if (info.width, info.height) != (c.image_width, c.image_height):
            raise CalibrationError(
                f"calibration is for {c.image_width}x{c.image_height} video, "
                f"got {info.width}x{info.height}"
            )
        self._reader, self.model = reader, model
        self.info, self.first, self.path = info, reader.first, reader.path

    def read(self, frame: int) -> np.ndarray:
        return self.model.rectify(self._reader.read(frame))

    def read_source(self, frame: int) -> np.ndarray:
        return self._reader.read(frame)

    def __iter__(self):
        for frame in range(self.info.n_frames):
            yield frame, self.read(frame)

    def close(self):
        self._reader.close()


class FixedCameraMapper:
    """Same exact homography for every usable frame of rectified video."""

    def __init__(self, model: FixedCameraModel):
        self.model = model
        self.calibration = model.calibration  # pipeline reads pitch_length/width here

    def map_frames(self, reader, segments: list[Segment]) -> list[FrameMapping]:
        result = [FrameMapping(None, float("inf"), False) for _ in range(reader.info.n_frames)]
        for sid, s in enumerate(segments):
            if s.usable:
                for f in range(s.start_frame, s.end_frame + 1):
                    result[f] = FrameMapping(self.model.H.copy(), self.model.error_m, True, sid)
        return result
