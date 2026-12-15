"""Experiment: team by SigLIP appearance embeddings instead of torso colour.

For each track in an extracted folder, embed a few upright source-frame crops
with SigLIP, average them, then label unknown tracks by the nearest team
centroid of the tracks colour already labelled with confidence. Prints how
many unknowns would be resolved and a leave-one-out agreement on the known
tracks, and writes a contact sheet of crops per predicted team.

Usage: python tools/team_embed_experiment.py build/val-65 65
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoProcessor

from pitch_replay.extract.fixed_camera import load_fixed_calibration, fit_fixed_camera

folder, start_s = Path(sys.argv[1]), float(sys.argv[2])
video = sys.argv[3] if len(sys.argv) > 3 else r"..\videos\Prova 2 hq.mp4"
MODEL = "google/siglip-base-patch16-224"
SAMPLES = 8

frames = pd.read_parquet(folder / "frames.parquet")
boxes = pd.read_parquet(folder / "boxes.parquet")
role = frames.drop_duplicates("track_id").set_index("track_id").role
model_cam = fit_fixed_camera(load_fixed_calibration(folder / "fixed_camera.json"))
src = model_cam.boxes_to_source(boxes.assign(cls="person"))

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)
first = int(round(start_s * fps))
want = {}
for tid, g in src.groupby("track_id"):
    if role.get(tid) == "ball":
        continue
    idx = np.unique(np.linspace(0, len(g) - 1, min(SAMPLES, len(g))).astype(int))
    for r in g.iloc[idx].itertuples():
        want.setdefault(int(r.frame), []).append((tid, r.x1, r.y1, r.x2, r.y2))
crops = {}
for f in sorted(want):
    cap.set(cv2.CAP_PROP_POS_FRAMES, first + f)
    ok, im = cap.read()
    if not ok:
        continue
    h, w = im.shape[:2]
    for tid, x1, y1, x2, y2 in want[f]:
        bh = y2 - y1
        # Upper body: shirt carries the team; legs and grass do not.
        c = im[max(0, int(y1)) : min(h, int(y1 + 0.6 * bh)), max(0, int(x1)) : min(w, int(x2))]
        if c.size:
            crops.setdefault(tid, []).append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))

device = "cuda" if torch.cuda.is_available() else "cpu"
proc = AutoProcessor.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL).to(device).eval()
ids, emb = [], []
with torch.no_grad():
    for tid, cs in crops.items():
        inputs = proc(images=cs, return_tensors="pt").to(device)
        e = model.get_image_features(**inputs)
        e = getattr(e, "pooler_output", e)
        e = torch.nn.functional.normalize(e, dim=-1).mean(0)
        ids.append(tid)
        emb.append(torch.nn.functional.normalize(e, dim=0).cpu().numpy())
ids, emb = np.array(ids), np.array(emb)
labels = np.array([role.get(t, "unknown") for t in ids], dtype=object)

teams = ("home", "away")
known = np.isin(labels, teams)
# Leave-one-out agreement on tracks the colour step already labelled.
agree = 0
for i in np.flatnonzero(known):
    others = known.copy()
    others[i] = False
    cent = {t: emb[others & (labels == t)].mean(0) for t in teams}
    pred = max(teams, key=lambda t: emb[i] @ cent[t])
    agree += pred == labels[i]
print(f"leave-one-out agreement with colour labels: {agree}/{known.sum()}")
cent = {t: emb[known & (labels == t)].mean(0) for t in teams}
ref = emb[np.isin(labels, ("referee",))]
for i in np.flatnonzero(labels == "unknown"):
    sims = {t: float(emb[i] @ cent[t]) for t in teams}
    print(int(ids[i]), {k: round(v, 3) for k, v in sims.items()}, "->", max(sims, key=sims.get))

# Contact sheet: one row per unknown track, first crops.
rows = []
for i in np.flatnonzero(labels == "unknown"):
    cs = [cv2.resize(c, (48, 72)) for c in crops[ids[i]][:6]]
    cs += [np.zeros((72, 48, 3), np.uint8)] * (6 - len(cs))
    rows.append(np.hstack(cs))
if rows:
    cv2.imwrite(str(folder) + "-unknown-crops.png", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
