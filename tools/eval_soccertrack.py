r"""Measure detection and identity against SoccerTrack v2 ground truth.

Runs our detector (RF-DETR on tiles) and tracker (ByteTrack) on a SoccerTrack
MOT clip and compares with the annotated boxes of the 22 players (no ball,
no referees: our referee/linesman boxes count as false positives only if they
match nobody, so precision is a lower bound).

Reports MOTA, IDF1, identity switches, recall by distance (box height), and
caches detections so the tracker can be re-evaluated quickly.

Usage: python tools/eval_soccertrack.py D:\st2\mot\clips\128057.mp4 D:\st2\mot\128057.txt --seconds 60
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

if not hasattr(np, "asfarray"):  # motmetrics still uses it
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)
import motmetrics as mm
import pandas as pd

from pitch_replay.extract.detect import RFDetrDetector, TiledDetector
from pitch_replay.extract.track import track_people
from pitch_replay.tracking import Segment

ap = argparse.ArgumentParser()
ap.add_argument("video", type=Path)
ap.add_argument("gt", type=Path)
ap.add_argument("--seconds", type=float, default=60.0)
ap.add_argument("--tile", type=int, default=960)
ap.add_argument("--out", type=Path, default=Path("build/st2"))
args = ap.parse_args()

cap = cv2.VideoCapture(str(args.video))
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
n = int(min(args.seconds * fps, cap.get(cv2.CAP_PROP_FRAME_COUNT)))
args.out.mkdir(parents=True, exist_ok=True)
cache = args.out / f"{args.video.stem}-{n}-t{args.tile}-dets.parquet"
if cache.exists():
    dets = pd.read_parquet(cache)
else:
    det = TiledDetector(RFDetrDetector("nano", 768, "cuda"), tile=args.tile)

    def frames():
        for f in range(n):
            ok, im = cap.read()
            if not ok:
                return
            yield f, im

    dets = det.detect(frames())
    dets.to_parquet(cache)
print(f"frames {n}, detections {len(dets)}")

tracks = track_people(dets, fps, [Segment(0, n - 1, True)])
gt = pd.read_csv(args.gt, header=None, names=["frame", "id", "x", "y", "w", "h", "a", "b", "c", "d"])
gt = gt[gt.frame < n]


def evaluate(tracks):
    acc = mm.MOTAccumulator(auto_id=False)
    hits = []
    for f in range(n):
        g = gt[gt.frame == f]
        t = tracks[tracks.frame == f]
        gb = g[["x", "y", "w", "h"]].to_numpy()
        tb = np.column_stack([t.x1, t.y1, t.x2 - t.x1, t.y2 - t.y1]) if len(t) else np.empty((0, 4))
        dist = mm.distances.iou_matrix(gb, tb, max_iou=0.5)
        acc.update(g.id.to_numpy(), t.track_id.to_numpy(), dist, frameid=f)
        ok = np.isfinite(dist).any(axis=1) if len(tb) else np.zeros(len(gb), bool)
        hits += list(zip(g.h.to_numpy(), ok))
    return acc, hits


acc, hits = evaluate(tracks)
# Our pipeline drops people off the pitch (referees, bench, crowd) using the
# calibration; this clip has none, so keep only tracks that are mostly a player.
ev = acc.mot_events
match = ev[ev.Type.isin(["MATCH", "SWITCH"])]
share = match.groupby("HId").size() / tracks.groupby("track_id").size()
players = share[share >= 0.5].index
acc_p, _ = evaluate(tracks[tracks.track_id.isin(players)])
print(f"Traces de jugadors (>=50% sobre un jugador anotat): {len(players)}")
mh = mm.metrics.create()
summary = mh.compute_many(
    [acc, acc_p],
    metrics=["mota", "idf1", "idp", "idr", "recall", "precision", "num_switches", "num_fragmentations",
             "num_unique_objects", "num_false_positives", "num_misses", "mostly_tracked", "mostly_lost"],
    names=["tot", "nomes jugadors"],
)
print(mm.io.render_summary(summary, namemap=mm.io.motchallenge_metric_names))

h = pd.DataFrame(hits, columns=["h", "hit"])
h["dist"] = pd.cut(h.h, [0, 35, 55, 80, 1000], labels=["<35 px (fons)", "35-55", "55-80", ">80 px (a prop)"])
print("\nRecall per mida del jugador:")
print(h.groupby("dist", observed=True).hit.agg(["mean", "size"]).round(3))
ids_per_player = summary["num_switches"].iloc[1] / max(1, summary["num_unique_objects"].iloc[0])
print(f"\nCanvis d'identitat per jugador en {n / fps:.0f} s: {ids_per_player:.2f}")
print(f"Traces creades: {tracks.track_id.nunique()} per a 22 jugadors")

# Two kinds of identity change: a track that ends and a new one starts (the
# stitcher can join these) versus a track that jumps onto another player
# (a swap: nothing downstream notices, only a human can fix it).
ev = acc_p.mot_events
m = ev[ev.Type.isin(["MATCH", "SWITCH"])].reset_index()
swaps = 0
for hid, g in m.sort_values("FrameId").groupby("HId"):
    runs = (g.OId != g.OId.shift()).cumsum()
    lengths = g.groupby(runs).OId.agg(["first", "size"])
    lengths = lengths[lengths["size"] >= fps * 0.5]  # ignore flickers under half a second
    swaps += int((lengths["first"] != lengths["first"].shift()).sum() - 1) if len(lengths) else 0
print(f"Salts de traça a un altre jugador (intercanvis): {swaps}")
print(f"Talls (la traça s'acaba i en comença una de nova): {len(players) - 22}")
