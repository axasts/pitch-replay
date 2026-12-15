"""Build the review data for the player-validation page.

For our team only (rival identities do not matter), writes a JSON with:
  players: one card per track with a few crops, to name who is who;
  doubts:  each place where two tracker fragments were joined into one
           player and another team-mate was close by, with crops before
           and after the join, to confirm it is the same person.
Joins with nobody else around are kept as "clear" and not asked.

Usage: python tools/build_review.py build/iter-rev1 0 review/data.json [--team home]
"""

import argparse
import base64
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from pitch_replay.extract.fixed_camera import load_fixed_calibration, fit_fixed_camera

NEAR_M = 4.0  # a team-mate this close at a join makes it a real doubt
CARD_CROPS = 4

ap = argparse.ArgumentParser()
ap.add_argument("folder", type=Path)
ap.add_argument("start_s", type=float)
ap.add_argument("out", type=Path)
ap.add_argument("--team", default="home")
ap.add_argument("--video", default=r"..\videos\Prova 2 hq.mp4")
args = ap.parse_args()

frames = pd.read_parquet(args.folder / "frames.parquet")
boxes = pd.read_parquet(args.folder / "boxes.parquet")
meta = json.loads((args.folder / "match.json").read_text())
fps = float(meta.get("fps", 25))
role = frames.drop_duplicates("track_id").set_index("track_id").role
team = frames[frames.role.eq(args.team) & frames.observed]
cam = fit_fixed_camera(load_fixed_calibration(args.folder / "fixed_camera.json"))
src = cam.boxes_to_source(boxes.assign(cls="person"))
src = src[src.track_id.map(role).eq(args.team)].sort_values("frame")
pos = team.set_index(["frame", "track_id"])[["x", "y"]]

# Which crops are needed: (frame, track, fragment) -> key
want: dict[int, list] = {}
players, doubts = [], []


def ask(row, key):
    want.setdefault(int(row.frame), []).append((key, row.x1, row.y1, row.x2, row.y2))
    return key


for tid, g in src.groupby("track_id"):
    life_s = len(g) / fps
    if life_s < 2.0:
        continue
    idx = np.unique(np.linspace(0, len(g) - 1, CARD_CROPS).astype(int))
    p = team[team.track_id.eq(tid)]
    players.append(
        {
            "id": int(tid),
            "from_s": round(float(g.frame.min()) / fps + args.start_s, 1),
            "to_s": round(float(g.frame.max()) / fps + args.start_s, 1),
            "x": round(float(p.x.median()), 1),
            "y": round(float(p.y.median()), 1),
            "crops": [ask(r, f"p{tid}_{i}") for i, r in enumerate(g.iloc[idx].itertuples())],
        }
    )
    # Joins: where the fragment id changes along the track.
    frag = g.fragment.to_numpy()
    for j in np.flatnonzero(frag[1:] != frag[:-1]):
        a, b = g.iloc[: j + 1], g.iloc[j + 1 :]
        a = a[a.fragment.eq(frag[j])]
        b = b[b.fragment.eq(frag[j + 1])]
        end, start = a.iloc[-1], b.iloc[0]
        gap = (start.frame - end.frame) / fps
        try:
            ex, ey = pos.loc[(int(end.frame), int(tid))]
        except KeyError:
            continue
        at = team[team.frame.between(end.frame, start.frame) & team.track_id.ne(tid)]
        near = np.hypot(at.x - ex, at.y - ey).min() if len(at) else np.inf
        did = f"{tid}_{int(frag[j])}_{int(frag[j + 1])}"
        item = {
            "id": did,
            "track": int(tid),
            "t_s": round(float(end.frame) / fps + args.start_s, 1),
            "gap_s": round(float(gap), 1),
            "nearest_m": None if not np.isfinite(near) else round(float(near), 1),
            "doubt": bool(near < NEAR_M),
        }
        if item["doubt"]:
            # Shown as a short video with context, not still crops: a far
            # player is 15-20 px tall and only motion tells who he is.
            item["_clip"] = (int(tid), int(frag[j]), int(frag[j + 1]), int(end.frame), int(start.frame))
        doubts.append(item)

cap = cv2.VideoCapture(args.video)
first = int(round(args.start_s * cap.get(cv2.CAP_PROP_FPS)))
images = {}
for f in sorted(want):
    cap.set(cv2.CAP_PROP_POS_FRAMES, first + f)
    ok, im = cap.read()
    if not ok:
        continue
    h, w = im.shape[:2]
    for key, x1, y1, x2, y2 in want[f]:
        bw, bh = x2 - x1, y2 - y1
        # Some context around the player helps tell who it is.
        X1, X2 = int(max(0, x1 - 0.6 * bw)), int(min(w, x2 + 0.6 * bw))
        Y1, Y2 = int(max(0, y1 - 0.15 * bh)), int(min(h, y2 + 0.15 * bh))
        crop = im[Y1:Y2, X1:X2]
        if crop.size == 0:
            continue
        scale = 160 / crop.shape[0]
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
        images[key] = base64.b64encode(jpg.tobytes()).decode()

import shutil
import subprocess

PRE_S, POST_S = 3.0, 2.5
OUT_W, OUT_H = 960, 540
ORANGE, SKY, WHITE = (26, 122, 255), (232, 179, 79), (235, 235, 235)


def write_clip(path: Path, tid: int, fa: int, fb: int, f_end: int, f_start: int) -> dict:
    """A short video around one join: the player before in orange, after in
    blue, team-mates in thin white, cropped and enlarged around them."""
    lo = max(0, f_end - int(PRE_S * fps))
    hi = f_start + int(POST_S * fps)
    win = src[src.frame.between(lo, hi)]
    me = win[win.track_id.eq(tid)]
    if me.empty:
        return {}
    cx = float(((me.x1 + me.x2) / 2).median())
    cy = float(((me.y1 + me.y2) / 2).median())
    bh = float((me.y2 - me.y1).median())
    # About 14 player heights across: enough to see who is around.
    cw = max(480.0, 14 * bh * 16 / 9)
    ch = min(cw * 9 / 16, float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cw = ch * 16 / 9
    cap.set(cv2.CAP_PROP_POS_FRAMES, first + lo)
    ffmpeg = shutil.which("ffmpeg")
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{OUT_W}x{OUT_H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE,
    )
    by_frame = {f: g for f, g in win.groupby("frame")}
    for f in range(lo, hi + 1):
        ok, im = cap.read()
        if not ok:
            break
        H, W = im.shape[:2]
        x0 = int(np.clip(cx - cw / 2, 0, max(0, W - cw)))
        y0 = int(np.clip(cy - ch / 2, 0, max(0, H - ch)))
        crop = im[y0 : y0 + int(ch), x0 : x0 + int(cw)]
        sx, sy = OUT_W / crop.shape[1], OUT_H / crop.shape[0]
        frame = cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
        for r in by_frame.get(f, win.iloc[:0]).itertuples():
            p1 = (int((r.x1 - x0) * sx), int((r.y1 - y0) * sy))
            p2 = (int((r.x2 - x0) * sx), int((r.y2 - y0) * sy))
            if r.track_id == tid and r.fragment == fa:
                cv2.rectangle(frame, p1, p2, ORANGE, 3)
            elif r.track_id == tid and r.fragment == fb:
                cv2.rectangle(frame, p1, p2, SKY, 3)
            else:
                cv2.rectangle(frame, p1, p2, WHITE, 1)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    return {"clip": path.name, "pause_s": round((f_start - lo) / fps, 2)}


VIDEO_W = 2880


def write_full_video(path: Path) -> tuple[float, int]:
    """The whole reviewed range, scaled to VIDEO_W wide, for live review."""
    n = int(frames.frame.max()) + 1
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = VIDEO_W / W
    oh = int(round(H * s / 2)) * 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    proc = subprocess.Popen(
        [shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{VIDEO_W}x{oh}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium",
         "-crf", "24", "-pix_fmt", "yuv420p", "-g", str(int(fps)), "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE,
    )
    for _ in range(n):
        ok, im = cap.read()
        if not ok:
            break
        proc.stdin.write(cv2.resize(im, (VIDEO_W, oh), interpolation=cv2.INTER_AREA).tobytes())
    proc.stdin.close()
    proc.wait()
    return s, oh


scale, video_h = write_full_video(args.out.parent / "video.mp4")
# Per-frame boxes of our team in video pixels: [track, fragment, x1, y1, x2, y2].
track_boxes: dict[int, list] = {}
for r in src.itertuples():
    track_boxes.setdefault(int(r.frame), []).append(
        [int(r.track_id), int(r.fragment)] + [round(float(v) * scale, 1) for v in (r.x1, r.y1, r.x2, r.y2)]
    )
for d in doubts:
    spec = d.pop("_clip", None)
    if spec:
        tid, fa, fb, f_end, f_start = spec
        last = src[(src.track_id == tid) & (src.fragment == fa) & (src.frame == f_end)]
        d.update(
            {
                "frag_a": fa,
                "frag_b": fb,
                "f_end": f_end,
                "f_start": f_start,
                "box_a": [round(float(v) * scale, 1) for v in last.iloc[0][["x1", "y1", "x2", "y2"]]]
                if len(last)
                else None,
            }
        )

args.out.parent.mkdir(parents=True, exist_ok=True)
data = {
    "source": str(args.folder),
    "team": args.team,
    "start_s": args.start_s,
    "fps": fps,
    "video": {"file": "video.mp4", "width": VIDEO_W, "height": video_h},
    "boxes": {str(k): v for k, v in track_boxes.items()},
    "players": players,
    "doubts": doubts,
    "images": images,
}
args.out.write_text(json.dumps(data))
n = sum(d["doubt"] for d in doubts)
print(f"players {len(players)}, joins {len(doubts)}, doubts {n}, images {len(images)}, {args.out.stat().st_size // 1024} KB")
