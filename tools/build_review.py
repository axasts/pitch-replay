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
            pick_a = a.iloc[np.unique(np.linspace(max(0, len(a) - 25), len(a) - 1, 2).astype(int))]
            pick_b = b.iloc[np.unique(np.linspace(0, min(len(b) - 1, 24), 2).astype(int))]
            item["before"] = [ask(r, f"d{did}_a{i}") for i, r in enumerate(pick_a.itertuples())]
            item["after"] = [ask(r, f"d{did}_b{i}") for i, r in enumerate(pick_b.itertuples())]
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

args.out.parent.mkdir(parents=True, exist_ok=True)
data = {
    "source": str(args.folder),
    "team": args.team,
    "start_s": args.start_s,
    "players": players,
    "doubts": doubts,
    "images": images,
}
args.out.write_text(json.dumps(data))
n = sum(d["doubt"] for d in doubts)
print(f"players {len(players)}, joins {len(doubts)}, doubts {n}, images {len(images)}, {args.out.stat().st_size // 1024} KB")
