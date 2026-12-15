"""Apply the answers from the player-validation page to an extracted clip.

Reads the review data (tools/build_review.py) and the answers saved by the
page (a JSON {"doubts": {id: same|other|unsure}, "players": {track: name}}),
then writes a CSV of positions where:
  - a join answered "other" splits the track there into a new player id;
  - each piece carries the name given on its card, when there is one.

Usage: python tools/apply_review.py build/iter-rev1 review/data.json answers.json out.csv
"""

import json
import sys
from pathlib import Path
import pandas as pd

folder, data_path, answers_path, out = map(Path, sys.argv[1:5])
data = json.loads(data_path.read_text())
answers = json.loads(answers_path.read_text())
frames = pd.read_parquet(folder / "frames.parquet")
boxes = pd.read_parquet(folder / "boxes.parquet")
fps = 25.0
start_s = data["start_s"]

frames = frames.copy()
frames["player"] = frames.track_id.astype("int64")
next_id = int(frames.track_id.max()) + 1
splits = 0
for d in sorted(data["doubts"], key=lambda d: d["t_s"]):
    if answers.get("doubts", {}).get(d["id"]) != "other":
        continue
    tid, _, frag_b = (int(v) for v in d["id"].split("_"))
    b = boxes[(boxes.track_id == tid) & (boxes.fragment == frag_b)]
    if b.empty:
        continue
    cut = int(b.frame.min())
    # Everything of this track from the second fragment on is someone else.
    cur = frames.loc[(frames.track_id == tid) & (frames.frame == cut), "player"]
    if cur.empty:
        continue
    piece = int(cur.iloc[0])
    sel = (frames.player == piece) & (frames.frame >= cut)
    frames.loc[sel, "player"] = next_id
    next_id += 1
    splits += 1

names = {int(k): v for k, v in answers.get("players", {}).items() if v}
first_track = frames.groupby("player").track_id.first()
frames["name"] = frames.player.map(lambda p: names.get(int(first_track[p]), "") if p in first_track else "")
# A piece split off a named card no longer carries that card's name.
split_off = frames.player != frames.track_id
frames.loc[split_off, "name"] = ""

out_df = pd.DataFrame(
    {
        "fotograma": frames.frame,
        "temps_s": (frames.frame / fps + start_s).round(2),
        "jugador": frames.player,
        "nom": frames["name"],
        "equip": frames.role,
        "x_m": frames.x.round(2),
        "y_m": frames.y.round(2),
        "vist": frames.observed,
    }
)
out_df.to_csv(out, index=False)
print(f"splits {splits}, named players {len(names)}, rows {len(out_df)} -> {out}")
