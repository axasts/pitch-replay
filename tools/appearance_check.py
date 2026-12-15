"""Can appearance tell team-mates apart? Same player early vs late in a
track against other players of the same team.

Usage: python tools/appearance_check.py build/iter-v21 0
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from pitch_replay.extract.appearance import track_embeddings
from pitch_replay.extract.fixed_camera import load_fixed_calibration, fit_fixed_camera

folder, start_s = Path(sys.argv[1]), float(sys.argv[2])
video = sys.argv[3] if len(sys.argv) > 3 else r"..\videos\Prova 2 hq.mp4"
frames = pd.read_parquet(folder / "frames.parquet")
boxes = pd.read_parquet(folder / "boxes.parquet")
role = frames.drop_duplicates("track_id").set_index("track_id").role
cam = fit_fixed_camera(load_fixed_calibration(folder / "fixed_camera.json"))
src = cam.boxes_to_source(boxes.assign(cls="person"))
src = src[src.track_id.map(role).isin(["home", "away"])]
# Split each long track into an early and a late half with new ids.
parts = []
for tid, g in src.groupby("track_id"):
    g = g.sort_values("frame")
    if len(g) < 200:
        continue
    h = len(g) // 2
    parts += [g.iloc[: h - 25].assign(track_id=tid * 10), g.iloc[h + 25 :].assign(track_id=tid * 10 + 1)]
src = pd.concat(parts)
cap = cv2.VideoCapture(video)
first = int(round(start_s * cap.get(cv2.CAP_PROP_FPS)))


def read(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, first + f)
    return cap.read()[1]


emb = track_embeddings(src, read)
ids = sorted({t // 10 for t in emb})
same, other = [], []
for a in ids:
    if a * 10 not in emb or a * 10 + 1 not in emb:
        continue
    same.append(emb[a * 10] @ emb[a * 10 + 1])
    for b in ids:
        if b != a and role[b] == role[a] and b * 10 + 1 in emb:
            other.append(emb[a * 10] @ emb[b * 10 + 1])
same, other = np.array(same), np.array(other)
print(f"same player: n={len(same)} median {np.median(same):.3f} p10 {np.quantile(same, .1):.3f}")
print(f"team-mates:  n={len(other)} median {np.median(other):.3f} p90 {np.quantile(other, .9):.3f}")
# Rank-1: is the true late half the most similar among team-mates' late halves?
hits = 0
for a in ids:
    cands = [b for b in ids if role[b] == role[a] and b * 10 + 1 in emb]
    if a * 10 in emb and a in cands:
        hits += max(cands, key=lambda b: emb[a * 10] @ emb[b * 10 + 1]) == a
print(f"rank-1 re-identification among team-mates: {hits}/{len(same)}")
