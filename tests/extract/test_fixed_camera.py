import cv2
import numpy as np
import pandas as pd
import pytest

from pitch_replay.extract.fixed_camera import (
    FixedCameraCalibration,
    FixedCameraMapper,
    fit_fixed_camera,
    load_fixed_calibration,
    save_fixed_calibration,
)
from pitch_replay.extract.detect import DET_COLUMNS, TiledDetector, tile_windows
from pitch_replay.extract.homography import CalibrationError, project
from pitch_replay.extract.pitch_model import landmarks
from pitch_replay.tracking import Segment

W, H_IMG = 3840, 800
# A wide, high camera: pitch metres -> undistorted pixels.
H_TRUE = cv2.getPerspectiveTransform(
    np.float32([[-52.5, -34], [52.5, -34], [52.5, 34], [-52.5, 34]]),
    np.float32([[900, 150], [2940, 150], [3740, 650], [100, 650]]),
).astype(float)
K = 2e-8  # barrel distortion around the image centre


def to_image(pitch):
    u = project(H_TRUE, pitch)
    c = np.array([W / 2, H_IMG / 2])
    d = u - c
    r2 = (d**2).sum(axis=1, keepdims=True)
    return c + d * (1 - K * r2)


def undistort(px, iters=30):
    c = np.array([W / 2, H_IMG / 2])
    target = np.asarray(px, float) - c
    d = target.copy()
    for _ in range(iters):
        r2 = (d**2).sum(axis=1, keepdims=True)
        d = target / (1 - K * r2)
    return d + c


def to_pitch(px):
    return project(np.linalg.inv(H_TRUE), undistort(px))


def synthetic_calibration(lines=True):
    table = landmarks()
    names = {}
    for name, p in table.items():
        names.setdefault(p, name)
    points = {
        name: tuple(to_image(np.array([p]))[0]) for p, name in names.items()
    }
    line_points = []
    if lines:
        for x in np.linspace(-50, 50, 11):
            for name, y in (("touchline_near", 34.0), ("touchline_far", -34.0)):
                px = to_image(np.array([[x, y]]))[0]
                line_points.append((name, float(px[0]), float(px[1])))
    return FixedCameraCalibration(W, H_IMG, points=points, line_points=line_points)


def test_synthetic_distortion_is_inside_image():
    corners = to_image(np.array([[-52.5, -34], [52.5, -34], [52.5, 34], [-52.5, 34]]))
    assert ((corners >= 0) & (corners <= [W, H_IMG])).all()
    # Distortion must be strong enough that one homography is not enough.
    straight = project(H_TRUE, np.array([[-40, 34.0]]))[0]
    bent = to_image(np.array([[-40, 34.0]]))[0]
    assert np.linalg.norm(straight - bent) > 20


def test_warp_maps_distorted_pixels_to_pitch():
    model = fit_fixed_camera(synthetic_calibration())
    rng = np.random.default_rng(1)
    pitch = rng.uniform([-50, -32], [50, 32], (200, 2))
    err = np.linalg.norm(model.image_to_pitch(to_image(pitch)) - pitch, axis=1)
    assert np.percentile(err, 95) < 0.5
    assert np.isfinite(model.error_m) and model.error_m < 1.5


def test_line_points_reduce_touchline_error():
    near = np.column_stack((np.linspace(-45, 45, 19), np.full(19, 33.0)))
    without = fit_fixed_camera(synthetic_calibration(lines=False))
    with_lines = fit_fixed_camera(synthetic_calibration(lines=True))
    e0 = np.abs(without.image_to_pitch(to_image(near)) - near).max()
    e1 = np.abs(with_lines.image_to_pitch(to_image(near)) - near).max()
    assert e1 < e0 and e1 < 0.5


def test_rectified_pixels_follow_one_homography():
    model = fit_fixed_camera(synthetic_calibration())
    rng = np.random.default_rng(2)
    pitch = rng.uniform([-50, -32], [50, 32], (200, 2))
    q = project(np.linalg.inv(model.H), pitch)  # rectified pixels of pitch points
    inside = ((q >= 1) & (q < [W - 2, H_IMG - 2])).all(axis=1)
    assert inside.mean() > 0.9
    q = q[inside]
    xi, yi = q[:, 0].astype(int), q[:, 1].astype(int)
    source = np.column_stack((model.map_x[yi, xi], model.map_y[yi, xi]))
    err = np.linalg.norm(to_pitch(source) - pitch[inside], axis=1)
    # Integer pixel lookup adds up to a pixel of footprint (~0.15 m here).
    assert np.percentile(err, 95) < 0.6


def test_rectify_image_shape_and_mapper(tmp_path):
    model = fit_fixed_camera(synthetic_calibration())
    image = np.zeros((H_IMG, W, 3), np.uint8)
    assert model.rectify(image).shape == image.shape

    class Reader:
        class info:
            n_frames = 5

    mapped = FixedCameraMapper(model).map_frames(
        Reader, [Segment(0, 2, True), Segment(3, 4, False)]
    )
    assert [m.usable for m in mapped] == [True, True, True, False, False]
    assert np.allclose(mapped[0].H, model.H)


def test_save_load_round_trip(tmp_path):
    c = synthetic_calibration()
    save_fixed_calibration(c, tmp_path / "fixed.json")
    loaded = load_fixed_calibration(tmp_path / "fixed.json")
    assert loaded.points == c.points
    assert loaded.line_points == c.line_points


def test_rejects_too_few_points():
    c = synthetic_calibration(lines=False)
    c.points = dict(list(c.points.items())[:4])
    with pytest.raises(CalibrationError):
        fit_fixed_camera(c)


def test_tile_windows_cover_image():
    windows = tile_windows(3840, 800, 960)
    covered = np.zeros((800, 3840), bool)
    for x, y, w, h in windows:
        covered[y : y + h, x : x + w] = True
    assert covered.all()
    assert tile_windows(500, 400, 960) == [(0, 0, 500, 400)]


def test_tiled_detector_merges_overlaps():
    # A player at fixed image position; base detector finds it in any tile
    # containing it fully, and reports a cut box where a tile edge crosses it.
    player = np.array([700.0, 300.0, 760.0, 420.0])

    class Base:
        def detect(self, frames):
            rows = []
            for k, image in frames:
                rows.append((k, *image[0, 0, :4].astype(float), 0.9, "person"))
            return pd.DataFrame(rows, columns=DET_COLUMNS).dropna()

    class Stamped:
        # Encode each tile's own box of the player in pixel (0, 0).
        def __init__(self, image_w, image_h):
            self.w, self.h = image_w, image_h

    image_w, image_h = 1920, 600
    detector = TiledDetector(None, tile=800, overlap=0.25)

    class TileBase:
        def __init__(self, windows):
            self.windows = windows

        def detect(self, frames):
            rows = []
            for k, _ in frames:
                x, y, w, h = self.windows[k]
                b = player - [x, y, x, y]
                b = np.clip(b, 0, [w, h, w, h])
                if b[2] - b[0] > 1 and b[3] - b[1] > 1:
                    rows.append((k, *b, 0.9, "person"))
            return pd.DataFrame(rows, columns=DET_COLUMNS)

    detector.base = TileBase(tile_windows(image_w, image_h, 800, 0.25))
    out = detector.detect([(7, np.full((image_h, image_w, 3), 90, np.uint8))])
    assert len(out) == 1
    assert out.frame.tolist() == [7]
    assert np.allclose(out[["x1", "y1", "x2", "y2"]].to_numpy()[0], player)


def test_session_places_undoes_and_fits():
    from pitch_replay.extract.calibrate_fixed_ui import FixedCalibrationSession

    full = synthetic_calibration()
    session = FixedCalibrationSession(FixedCameraCalibration(W, H_IMG))
    assert session.model is None
    for name, p in full.points.items():
        session.landmark_index = session.names.index(name)
        session.place(*p)
    assert session.model is not None
    session.toggle_mode()
    session.line_index = 1  # touchline_near
    session.place(*full.line_points[0][1:])
    assert session.calibration.line_points[-1][0] == "touchline_near"
    session.undo()
    assert not session.calibration.line_points
    lines = session.template_pixels()
    assert lines and all(np.isfinite(line).all() for line in lines)


def test_calibrate_fixed_ui_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from pitch_replay.extract.calibrate_fixed_ui import run_calibrate_fixed

    class Info:
        path, fps, n_frames, width, height = tmp_path / "v.mp4", 25.0, 3, 640, 360

    class Reader:
        info, first = Info, 0

        def read(self, frame):
            return np.zeros((360, 640, 3), np.uint8)

    run_calibrate_fixed(Reader(), tmp_path / "fixed.json", max_frames=2)


def test_tiled_detector_skips_letterbox_bars():
    seen = []

    class Base:
        def detect(self, frames):
            for k, tile in frames:
                seen.append(tile.shape[:2])
                assert tile.min() > 0
            return pd.DataFrame(columns=DET_COLUMNS)

    image = np.zeros((1080, 1920, 3), np.uint8)
    image[340:740] = 90
    TiledDetector(Base(), tile=480).detect([(0, image)])
    assert seen and all(h <= 400 for h, _ in seen)


def test_boxes_move_to_rectified_ground_point():
    model = fit_fixed_camera(synthetic_calibration())
    pitch = np.array([[10.0, 20.0], [-30.0, -15.0]])
    feet = to_image(pitch)
    dets = pd.DataFrame(
        [
            (0, feet[0, 0] - 5, feet[0, 1] - 30, feet[0, 0] + 5, feet[0, 1], 0.9, "person"),
            (0, feet[1, 0] - 2, feet[1, 1] - 2, feet[1, 0] + 2, feet[1, 1] + 2, 0.5, "ball"),
        ],
        columns=DET_COLUMNS,
    )
    moved = model.boxes_to_rectified(dets)
    ground = np.column_stack(
        (
            (moved.x1 + moved.x2) / 2,
            np.where(moved.cls.eq("ball"), (moved.y1 + moved.y2) / 2, moved.y2),
        )
    )
    assert np.allclose(project(model.H, ground), pitch, atol=0.5)
    assert np.allclose(moved.x2 - moved.x1, dets.x2 - dets.x1)


def test_boxes_round_trip_to_the_same_source_pixels():
    # Colours are sampled from source frames, so a box mapped to rectified
    # pixels and back must land on the same player, not on nearby grass.
    model = fit_fixed_camera(synthetic_calibration())
    rng = np.random.default_rng(3)
    pitch = rng.uniform([-50, -32], [50, 32], (40, 2))
    feet = to_image(pitch)
    dets = pd.DataFrame(
        [(0, x - 4, y - 25, x + 4, y, 0.9, "person") for x, y in feet],
        columns=DET_COLUMNS,
    )
    back = model.boxes_to_source(model.boxes_to_rectified(dets))
    assert len(back) == len(dets)
    assert np.abs(back[["x1", "y1", "x2", "y2"]].to_numpy() - dets[["x1", "y1", "x2", "y2"]].to_numpy()).max() < 0.5


def _synthetic_pitch_image():
    from pitch_replay.extract.calibrate_ui import template_lines

    image = np.full((H_IMG, W, 3), (40, 120, 40), np.uint8)
    for line in template_lines():
        line = np.asarray(line, float)
        dense = np.vstack(
            [a + (b - a) * t for a, b in zip(line[:-1], line[1:]) for t in np.linspace(0, 1, 200)]
        )
        px = to_image(dense).round().astype(np.int32)
        cv2.polylines(image, [px], False, (235, 235, 235), 3, cv2.LINE_AA)
    return image


def test_refine_with_lines_snaps_to_painted_markings():
    from pitch_replay.extract.fixed_camera import refine_with_lines

    rng = np.random.default_rng(3)
    c = synthetic_calibration(lines=False)
    # Rough clicks: a few pixels off, and only a dozen landmarks.
    names = list(c.points)[::3]
    c.points = {n: tuple(np.add(c.points[n], rng.normal(0, 3, 2))) for n in names}
    rough = fit_fixed_camera(c)
    refined_c, residual = refine_with_lines(c, _synthetic_pitch_image())
    refined = fit_fixed_camera(refined_c)
    assert sum(p[0].startswith("auto:") for p in refined_c.line_points) > 100
    pitch = rng.uniform([-50, -32], [50, 32], (300, 2))
    before = np.linalg.norm(rough.image_to_pitch(to_image(pitch)) - pitch, axis=1)
    after = np.linalg.norm(refined.image_to_pitch(to_image(pitch)) - pitch, axis=1)
    assert np.median(after) < np.median(before)
    assert np.median(after) < 0.5
    assert residual < 0.3


def test_session_auto_refine_and_undo():
    from pitch_replay.extract.calibrate_fixed_ui import FixedCalibrationSession

    session = FixedCalibrationSession(synthetic_calibration(lines=False))
    session.auto_refine(_synthetic_pitch_image())
    assert any(p[0].startswith("auto:") for p in session.calibration.line_points)
    session.undo()
    assert session.calibration.line_points == []
