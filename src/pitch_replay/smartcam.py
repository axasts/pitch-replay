"""A virtual camera for the fixed panorama: follow and zoom on the play.

The panorama shows the whole pitch, so most of the picture is empty grass.
For every frame the camera aims at the ball (or, without one, at the
players' middle), frames the players taking part in the play, and is
smoothed over time like a camera operator would move: no jumps, slow zoom.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ACTION_RADIUS_M = 18.0  # players this close to the ball are in the play
MIN_PLAYERS = 6
PAD_X, PAD_TOP, PAD_BOTTOM = 0.10, 0.22, 0.08  # of the crop, around feet points
MIN_W = 760.0


def plan_camera(frames: pd.DataFrame, model, n_frames: int, fps: float, width: int, height: int) -> np.ndarray:
    """Crop window (cx, cy, w) in source pixels for every frame."""
    from scipy.ndimage import gaussian_filter1d

    max_w = min(width, height * 16 / 9)
    people = frames[frames.role.isin(["home", "away"])]
    ball = frames[frames.role.eq("ball")].set_index("frame")[["x", "y"]]
    by_frame = {f: g[["x", "y"]].to_numpy() for f, g in people.groupby("frame")}
    raw = np.full((n_frames, 3), np.nan)
    for f in range(n_frames):
        pts = by_frame.get(f)
        if pts is None or len(pts) == 0:
            continue
        centre = ball.loc[f].to_numpy() if f in ball.index else np.median(pts, axis=0)
        d = np.hypot(*(pts - centre).T)
        k = max(MIN_PLAYERS, int((d < ACTION_RADIUS_M).sum()))
        near = pts[np.argsort(d)[: min(k, len(pts))]]
        img = model.pitch_to_image(np.vstack([near, centre[None]]))
        img = img[np.isfinite(img).all(axis=1)]
        if len(img) == 0:
            continue
        x0, y0 = img.min(axis=0)
        x1, y1 = img.max(axis=0)
        # Feet points: leave room above for bodies, more so near the camera.
        w = max(MIN_W, (x1 - x0) * (1 + 2 * PAD_X), (y1 - y0) * (1 + PAD_TOP + PAD_BOTTOM) * 16 / 9)
        w = min(w, max_w)
        h = w * 9 / 16
        cx = (x0 + x1) / 2 * 0.6 + img[-1, 0] * 0.4  # lean towards the ball
        cy = (y0 + y1) / 2 - h * (PAD_TOP - PAD_BOTTOM) / 2
        raw[f] = cx, cy, w
    # Fill gaps, then smooth like a camera operator: pan faster than zoom.
    s = pd.DataFrame(raw).interpolate(limit_direction="both").to_numpy()
    if np.isnan(s).all():
        s[:] = (width / 2, height / 2, max_w)
    out = np.empty_like(s)
    out[:, 0] = gaussian_filter1d(s[:, 0], 0.7 * fps, mode="nearest")
    out[:, 1] = gaussian_filter1d(s[:, 1], 0.7 * fps, mode="nearest")
    out[:, 2] = gaussian_filter1d(s[:, 2], 1.5 * fps, mode="nearest")
    out[:, 2] = np.clip(out[:, 2], MIN_W, max_w)
    h = out[:, 2] * 9 / 16
    out[:, 0] = np.clip(out[:, 0], out[:, 2] / 2, width - out[:, 2] / 2)
    out[:, 1] = np.clip(out[:, 1], h / 2, height - h / 2)
    return out


def write_smart_video(folder: Path, video: Path, out: Path, size=(1280, 720)) -> None:
    import cv2
    from .extract.fixed_camera import fit_fixed_camera, load_fixed_calibration

    folder = Path(folder)
    meta = json.loads((folder / "match.json").read_text())
    fps = float(meta["fps"])
    frames = pd.read_parquet(folder / "frames.parquet")
    model = fit_fixed_camera(load_fixed_calibration(folder / "fixed_camera.json"))
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(meta.get("n_frames") or frames.frame.max() + 1)
    plan = plan_camera(frames, model, n, fps, W, H)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(float(meta.get("video_start_s") or 0) * fps)))
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
         "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE,
    )
    for f in range(n):
        ok, im = cap.read()
        if not ok:
            break
        cx, cy, w = plan[f]
        h = w * 9 / 16
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
        crop = im[max(0, y0) : y0 + int(round(h)), max(0, x0) : x0 + int(round(w))]
        proc.stdin.write(cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC).tobytes())
    proc.stdin.close()
    proc.wait()
    cap.release()
