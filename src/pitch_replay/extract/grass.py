"""The grass colour of one video, learned zone by zone.

A fixed rule for "green" fails on kits close to it (a light-blue shirt lost
over 90% of its pixels to an HSV grass mask). Instead, the pitch is learned
from the video itself: a per-pixel median of frames spread over the clip
removes the players, and each zone of the image gets its own CIELAB
Gaussian, so sun, shade and distance across a panorama are all modelled. A
pixel is grass when it is statistically close to its zone's grass.
"""

from dataclasses import dataclass
import cv2
import numpy as np

# Squared Mahalanobis distance in 3-D: 25 keeps grass shading (5 sigma)
# while any kit that differs visibly from the turf stays out.
GRASS_D2 = 25.0
LINE_L_SIGMAS = 2.5


@dataclass
class GrassModel:
    rows: int
    cols: int
    width: int
    height: int
    mean: np.ndarray  # rows x cols x 3
    inv_cov: np.ndarray  # rows x cols x 3 x 3

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        r = int(np.clip(y / self.height * self.rows, 0, self.rows - 1))
        c = int(np.clip(x / self.width * self.cols, 0, self.cols - 1))
        return r, c

    def distance2(self, lab: np.ndarray, x: float, y: float) -> np.ndarray:
        """Squared Mahalanobis distance of CIELAB pixels to the grass at (x, y)."""
        r, c = self._cell(x, y)
        d = lab.reshape(-1, 3) - self.mean[r, c]
        return np.einsum("ni,ij,nj->n", d, self.inv_cov[r, c], d)

    def is_grass(self, lab: np.ndarray, x: float, y: float) -> np.ndarray:
        return self.distance2(lab, x, y) < GRASS_D2


class GrassOverTime:
    """One grass model per time window: dusk and floodlights change the turf."""

    def __init__(self, starts: list[int], models: list[GrassModel]):
        self.starts, self.models = np.asarray(starts), models

    def at(self, frame: int) -> GrassModel:
        i = int(np.searchsorted(self.starts, frame, side="right")) - 1
        return self.models[max(0, i)]


def fit_grass_over_time(
    read, n_frames: int, pitch_mask: np.ndarray, fps: float, window_s: float = 180.0,
    samples: int = 15,
) -> GrassOverTime:
    """Fit a grass model for every ``window_s`` of video from ``read(frame)``."""
    window = max(1, int(round(window_s * fps)))
    starts, models = [], []
    for start in range(0, max(1, n_frames), window):
        end = min(n_frames, start + window)
        picks = np.linspace(start, end - 1, min(samples, end - start)).astype(int)
        background = median_frame([read(int(f)) for f in picks])
        starts.append(start)
        models.append(fit_grass(background, pitch_mask))
    return GrassOverTime(starts, models)


def median_frame(frames: list[np.ndarray]) -> np.ndarray:
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def fit_grass(
    background: np.ndarray, pitch_mask: np.ndarray, rows: int = 4, cols: int = 12
) -> GrassModel:
    """Fit per-zone CIELAB Gaussians to the pitch pixels of a player-free image.

    Painted lines (bright, low chroma) and anything else far from the zone's
    turf are trimmed iteratively, so only grass shapes each Gaussian. Zones
    with too little pitch borrow the whole-pitch model.
    """
    h, w = background.shape[:2]
    lab = cv2.cvtColor(background.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    pix_all = lab[pitch_mask]
    g_mean, g_icov = _robust_gaussian(pix_all)
    mean = np.empty((rows, cols, 3))
    icov = np.empty((rows, cols, 3, 3))
    for r in range(rows):
        for c in range(cols):
            ys = slice(r * h // rows, (r + 1) * h // rows)
            xs = slice(c * w // cols, (c + 1) * w // cols)
            px = lab[ys, xs][pitch_mask[ys, xs]]
            if len(px) < 200:
                mean[r, c], icov[r, c] = g_mean, g_icov
            else:
                mean[r, c], icov[r, c] = _robust_gaussian(px)
    return GrassModel(rows, cols, w, h, mean, icov)


def _robust_gaussian(px: np.ndarray, rounds: int = 4):
    keep = np.ones(len(px), bool)
    # Lines are far brighter than turf: drop the bright tail first.
    L = px[:, 0]
    keep &= L < np.median(L) + LINE_L_SIGMAS * (np.percentile(L, 75) - np.percentile(L, 25)) / 1.35 + 1
    for _ in range(rounds):
        mu = px[keep].mean(axis=0)
        cov = np.cov(px[keep].T) + np.eye(3) * 0.5  # floor: flat turf is not a point
        inv = np.linalg.inv(cov)
        d = px - mu
        keep = np.einsum("ni,ij,nj->n", d, inv, d) < 3.0**2 * 3
    return mu, inv


def pitch_mask_from_model(model, margin_m: float = -1.0, step: int = 4) -> np.ndarray:
    """Source pixels that map inside the pitch (shrunk by ``-margin_m``)."""
    c = model.calibration
    w, h = c.image_width, c.image_height
    xs, ys = np.arange(0, w, step, dtype=float), np.arange(0, h, step, dtype=float)
    gx, gy = np.meshgrid(xs, ys)
    q = np.column_stack((gx.ravel(), gy.ravel()))
    pts = model.image_to_pitch(q)
    # Above the horizon a homography maps sky back onto the ground plane.
    front = np.column_stack((q, np.ones(len(q)))) @ model.image_to_pitch.H[2] > 0
    lim = np.array([c.pitch_length / 2 + margin_m, c.pitch_width / 2 + margin_m])
    inside = front & np.isfinite(pts).all(axis=1) & (np.abs(pts) <= lim).all(axis=1)
    inside = inside.reshape(gx.shape)
    return cv2.resize(inside.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
