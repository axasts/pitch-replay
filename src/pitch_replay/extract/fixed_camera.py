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
# Named straight markings that extra points can lie on.
LINE_NAMES = (
    "touchline_far",
    "touchline_near",
    "goal_line_left",
    "goal_line_right",
    "halfway_line",
    "left_penalty_area_front",
    "left_penalty_area_far",
    "left_penalty_area_near",
    "right_penalty_area_front",
    "right_penalty_area_far",
    "right_penalty_area_near",
    "left_goal_area_front",
    "left_goal_area_far",
    "left_goal_area_near",
    "right_goal_area_front",
    "right_goal_area_far",
    "right_goal_area_near",
    "centre_circle",
)
CIRCLE_RADIUS = 9.15


def line_segment(name: str, length: float, width: float) -> tuple[int, float, float, float]:
    """(axis, value, lo, hi): points have ``pitch[axis] == value`` and the
    other coordinate within [lo, hi]."""
    l, w = length / 2, width / 2
    table = {
        "touchline_far": (1, -w, -l, l),
        "touchline_near": (1, w, -l, l),
        "goal_line_left": (0, -l, -w, w),
        "goal_line_right": (0, l, -w, w),
        "halfway_line": (0, 0.0, -w, w),
    }
    for side, sign in (("left", -1), ("right", 1)):
        for area, depth, half in (("penalty_area", 16.5, 20.16), ("goal_area", 5.5, 9.16)):
            goal, front = sign * l, sign * (l - depth)
            lo, hi = sorted((goal, front))
            table[f"{side}_{area}_front"] = (0, front, -half, half)
            table[f"{side}_{area}_far"] = (1, -half, lo, hi)
            table[f"{side}_{area}_near"] = (1, half, lo, hi)
    if name not in table:
        raise ValueError(f"unknown line {name!r}; expected one of {LINE_NAMES}")
    return table[name]


def line_constraint(name: str, length: float, width: float) -> tuple[int, float]:
    """Return (axis, value): points on the line have ``pitch[axis] == value``."""
    return line_segment(name, length, width)[:2]


def snap_to_marking(name: str, point, length: float, width: float) -> np.ndarray:
    """Closest point of the named marking (as an infinite line, or the circle)."""
    p = np.array(point, float)
    if name == "centre_circle":
        r = np.linalg.norm(p)
        return p * (CIRCLE_RADIUS / r) if r > 1e-9 else np.array([CIRCLE_RADIUS, 0.0])
    axis, value = line_constraint(name, length, width)
    p[axis] = value
    return p


def marking_samples(name: str, length: float, width: float, spacing: float):
    """Pitch points along a marking and unit tangents, ``spacing`` metres apart."""
    if name == "centre_circle":
        n = max(8, int(2 * np.pi * CIRCLE_RADIUS / spacing))
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pts = CIRCLE_RADIUS * np.column_stack((np.cos(a), np.sin(a)))
        return pts, np.column_stack((-np.sin(a), np.cos(a)))
    axis, value, lo, hi = line_segment(name, length, width)
    ts = np.arange(lo + 0.5, hi - 0.5 + 1e-9, spacing)
    pts = np.zeros((len(ts), 2))
    pts[:, axis], pts[:, 1 - axis] = value, ts
    tangent = np.zeros_like(pts)
    tangent[:, 1 - axis] = 1.0
    return pts, tangent


@dataclass
class FixedCameraCalibration:
    image_width: int
    image_height: int
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    points: dict[str, tuple[float, float]] = field(default_factory=dict)
    line_points: list[tuple[str, float, float]] = field(default_factory=list)
    smoothing: float = 1e-3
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
        snap_to_marking(name.removeprefix("auto:"), (1.0, 1.0), c.pitch_length, c.pitch_width)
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


class _InverseWarp:
    """Pitch metres -> source pixels, the exact inverse of a forward warp.

    A spline fitted the other way round only agrees with the forward warp at
    the clicks; between them the two can disagree by tens of pixels, which
    is more than a far player's height. Start from that spline and polish
    with Newton steps on the forward warp so round trips land on the pixel.
    """

    def __init__(self, forward: _Warp, guess: _Warp, iterations: int = 6, eps: float = 0.5):
        self.forward, self.guess = forward, guess
        self.iterations, self.eps = iterations, eps

    def __call__(self, pts):
        target = np.asarray(pts, float).reshape(-1, 2)
        q = self.guess(target)
        e = self.eps
        for _ in range(self.iterations):
            ok = np.isfinite(q).all(axis=1)
            if not ok.any():
                break
            f = self.forward(np.concatenate([q[ok], q[ok] + (e, 0), q[ok] + (0, e)]))
            n = int(ok.sum())
            f0, fx, fy = f[:n], f[n : 2 * n], f[2 * n :]
            jx, jy = (fx - f0) / e, (fy - f0) / e
            r = target[ok] - f0
            det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
            safe = np.abs(det) > 1e-12
            det = np.where(safe, det, 1.0)
            step = np.column_stack(
                ((jy[:, 1] * r[:, 0] - jy[:, 0] * r[:, 1]) / det,
                 (jx[:, 0] * r[:, 1] - jx[:, 1] * r[:, 0]) / det)
            )
            # Cap steps so a poorly conditioned point cannot run away.
            step = np.where(safe[:, None], np.clip(step, -200.0, 200.0), 0.0)
            q[ok] = q[ok] + step
            if np.abs(step).max(initial=0.0) < 0.01:
                break
        return q


@dataclass
class FixedCameraModel:
    """Fitted warp. ``H`` maps *rectified* pixels to pitch metres exactly."""

    calibration: FixedCameraCalibration
    H: np.ndarray
    error_m: float
    image_to_pitch: _Warp
    pitch_to_image: "_InverseWarp"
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
        Hinv = np.linalg.inv(self.H)
        return _shift_boxes(dets, self.image_to_pitch, lambda p: project(Hinv, p))

    def boxes_to_source(self, boxes):
        """Inverse of :meth:`boxes_to_rectified`, for sampling source pixels."""
        return _shift_boxes(boxes, lambda q: project(self.H, q), self.pitch_to_image)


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
            estimate = snap_to_marking(
                name.removeprefix("auto:"), warp([(x, y)])[0], c.pitch_length, c.pitch_width
            )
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
    inverse = _InverseWarp(warp, _Warp(pitch, img, c.smoothing))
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


def _shift_boxes(dets, ground_from, ground_to):
    out = dets.copy()
    if out.empty:
        return out
    ball = out.cls.eq("ball").to_numpy()
    cx = ((out.x1 + out.x2) / 2).to_numpy(float)
    gy = np.where(ball, (out.y1 + out.y2) / 2, out.y2).astype(float)
    q = ground_to(ground_from(np.column_stack((cx, gy))))
    out[["x1", "x2"]] = out[["x1", "x2"]].add(q[:, 0] - cx, axis=0)
    out[["y1", "y2"]] = out[["y1", "y2"]].add(q[:, 1] - gy, axis=0)
    return out.loc[np.isfinite(q).all(axis=1)].reset_index(drop=True)


class _SourceFrames:
    """Iterate a RectifiedReader's original frames (for colour sampling)."""

    def __init__(self, reader):
        self._reader, self.info = reader, reader.info

    def read(self, frame):
        return self._reader.read_source(frame)

    def __iter__(self):
        for frame in range(self.info.n_frames):
            yield frame, self.read(frame)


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

    def source_frames(self):
        return _SourceFrames(self)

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


def white_line_mask(image: np.ndarray) -> np.ndarray:
    """Float 0..1 response of thin bright, unsaturated markings."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32)
    s = hsv[..., 1].astype(np.float32)
    # Top-hat keeps structures thinner than the kernel: painted lines, not sky.
    tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    response = np.clip(tophat / 60.0, 0, 1) * np.clip((110 - s) / 60.0, 0, 1)
    return cv2.GaussianBlur(response, (3, 3), 0)


def _cross_validated(c, manual, found, max_residual_m):
    """Keep found line points that a fit *without them* puts on their line.

    Two folds: each half is checked against a fit to the other half, so a
    point snapped to the wrong marking (or a player) cannot vouch for itself.
    """
    kept, errors = [], []
    for k in (0, 1):
        train = [p for i, p in enumerate(found) if i % 2 != k]
        test = [p for i, p in enumerate(found) if i % 2 == k]
        warp, _, _ = _fit_warp(
            FixedCameraCalibration(**{**asdict(c), "line_points": manual + train})
        )
        for item in test:
            q = warp([item[1:]])[0]
            e = float(np.linalg.norm(q - snap_to_marking(item[0][5:], q, c.pitch_length, c.pitch_width)))
            if e <= max_residual_m:
                kept.append(item)
                errors.append(e)
    return kept, errors


def prune_landmarks(
    c: FixedCameraCalibration, max_error_m: float = 1.5, min_landmarks: int = 8
) -> tuple[FixedCameraCalibration, list[str]]:
    """Drop clicked landmarks that disagree with everything else.

    Repeatedly removes the landmark with the largest leave-one-out error
    while it exceeds ``max_error_m``. Useful after line refinement, when the
    painted lines outvote a careless click.
    """
    table = landmarks(c.pitch_length, c.pitch_width)
    current, dropped = c, []
    while len(current.points) > min_landmarks:
        worst, worst_e = None, max_error_m
        for name in current.points:
            reduced = FixedCameraCalibration(
                **{
                    **asdict(current),
                    "points": {n: q for n, q in current.points.items() if n != name},
                }
            )
            try:
                warp, _, _ = _fit_warp(reduced)
            except (CalibrationError, np.linalg.LinAlgError, ValueError):
                continue
            e = float(np.linalg.norm(warp([current.points[name]])[0] - table[name]))
            if e > worst_e:
                worst, worst_e = name, e
        if worst is None:
            break
        dropped.append(worst)
        current = FixedCameraCalibration(
            **{
                **asdict(current),
                "points": {n: q for n, q in current.points.items() if n != worst},
            }
        )
    return current, dropped


def refine_with_lines(
    c: FixedCameraCalibration,
    image: np.ndarray,
    rounds: int = 3,
    search_px: float = 14.0,
    spacing_m: float = 2.0,
    min_response: float = 0.35,
    max_residual_m: float = 0.6,
) -> tuple[FixedCameraCalibration, float]:
    """Add line points snapped to painted markings near the current fit.

    Each round projects every marking, searches along the image normal for
    the strongest white response, refits, and drops points the new fit
    cannot place on their line. Clicked landmarks are kept as they are.
    Returns the refined calibration and the RMS line residual in metres.
    """
    if image.shape[:2] != (c.image_height, c.image_width):
        raise CalibrationError("image size does not match the calibration")
    mask = white_line_mask(image)
    h, w = mask.shape
    manual = [p for p in c.line_points if not p[0].startswith("auto:")]
    current = FixedCameraCalibration(**{**asdict(c), "line_points": list(manual)})
    residual = float("nan")
    for r in range(rounds):
        warp, _, _ = _fit_warp(current)
        inverse = _Warp(*_correspondences(current, warp)[::-1], current.smoothing)
        radius = search_px * (0.6**r)
        found = []
        for name in LINE_NAMES:
            pitch, tangent_m = marking_samples(name, c.pitch_length, c.pitch_width, spacing_m)
            px = inverse(pitch)
            tangent = inverse(pitch + 0.25 * tangent_m) - inverse(pitch - 0.25 * tangent_m)
            normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
            normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
            offsets = np.linspace(-radius, radius, int(2 * radius) * 2 + 1)
            for p, n in zip(px, normal):
                samples = p[None] + offsets[:, None] * n[None]
                xi, yi = samples[:, 0].round().astype(int), samples[:, 1].round().astype(int)
                ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
                if ok.sum() < len(offsets) * 0.8:
                    continue
                values = np.zeros(len(offsets))
                values[ok] = mask[yi[ok], xi[ok]]
                k = int(np.argmax(values))
                if values[k] < min_response or k in (0, len(offsets) - 1):
                    continue
                # Sub-pixel peak from the weighted neighbourhood.
                lo_k, hi_k = max(0, k - 2), min(len(offsets), k + 3)
                weights = values[lo_k:hi_k]
                offset = float((offsets[lo_k:hi_k] * weights).sum() / weights.sum())
                q = p + offset * n
                found.append((f"auto:{name}", float(q[0]), float(q[1])))
        kept, errors = _cross_validated(current, manual, found, max_residual_m)
        current = FixedCameraCalibration(**{**asdict(c), "line_points": manual + kept})
        residual = float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")
    return current, residual


def estimate_pitch_size(
    c: FixedCameraCalibration,
    image: np.ndarray,
    lengths=(95.0, 100.0, 105.0, 110.0),
    widths=(56.0, 60.0, 64.0, 68.0),
) -> list[tuple[float, float, float]]:
    """Rank candidate pitch sizes by leave-one-out landmark error.

    Penalty/goal areas and the centre circle have fixed regulation sizes,
    so a wrong overall length or width makes them disagree with the corners,
    halfway line and touchlines. Returns ``(error_m, length, width)`` sorted
    best first. A rough estimate: prefer measured dimensions when known.
    """
    ranked = []
    for length in lengths:
        for width in widths:
            trial = FixedCameraCalibration(
                **{**asdict(c), "pitch_length": float(length), "pitch_width": float(width)}
            )
            trial.line_points = [p for p in trial.line_points if not p[0].startswith("auto:")]
            try:
                refined, _ = refine_with_lines(trial, image, rounds=2)
                ranked.append((leave_one_out_error(refined), float(length), float(width)))
            except (CalibrationError, np.linalg.LinAlgError, ValueError):
                continue
    return sorted(r for r in ranked if np.isfinite(r[0]))
