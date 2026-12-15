"""Review data for one extracted clip: who is who in our team.

Rival identities do not matter, so only our team is reviewed:
  players: one card per track with a few crops, to name who is who;
  doubts:  each join of two tracker fragments into one player made while a
           team-mate was close by: the review stops there and asks.
  boxes:   every box of our team per frame, in original-video pixels, so the
           page draws them over the original footage at full quality.
"""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

NEAR_M = 4.0  # a team-mate this close at a join makes it a real doubt
CARD_CROPS = 4


def build_review(folder: Path, video: Path, start_s: float, team_role: str = "home") -> dict:
    import cv2
    from ..extract.fixed_camera import fit_fixed_camera, load_fixed_calibration

    folder = Path(folder)
    frames = pd.read_parquet(folder / "frames.parquet")
    boxes = pd.read_parquet(folder / "boxes.parquet")
    meta = json.loads((folder / "match.json").read_text())
    fps = float(meta.get("fps", 25))
    role = frames.drop_duplicates("track_id").set_index("track_id").role
    team = frames[frames.role.eq(team_role) & frames.observed]
    cam = fit_fixed_camera(load_fixed_calibration(folder / "fixed_camera.json"))
    src = cam.boxes_to_source(boxes.assign(cls="person"))
    src = src[src.track_id.map(role).eq(team_role)].sort_values("frame")
    pos = team.set_index(["frame", "track_id"])[["x", "y"]]

    want: dict[int, list] = {}
    players, doubts = [], []

    def ask(row, key):
        want.setdefault(int(row.frame), []).append((key, row.x1, row.y1, row.x2, row.y2))
        return key

    for tid, g in src.groupby("track_id"):
        if len(g) / fps < 2.0:
            continue
        idx = np.unique(np.linspace(0, len(g) - 1, CARD_CROPS).astype(int))
        players.append(
            {
                "id": int(tid),
                "from_s": round(float(g.frame.min()) / fps + start_s, 1),
                "to_s": round(float(g.frame.max()) / fps + start_s, 1),
                "crops": [ask(r, f"p{tid}_{i}") for i, r in enumerate(g.iloc[idx].itertuples())],
            }
        )
        frag = g.fragment.to_numpy()
        for j in np.flatnonzero(frag[1:] != frag[:-1]):
            a = g.iloc[: j + 1]
            b = g.iloc[j + 1 :]
            a = a[a.fragment.eq(frag[j])]
            b = b[b.fragment.eq(frag[j + 1])]
            end, start = a.iloc[-1], b.iloc[0]
            try:
                ex, ey = pos.loc[(int(end.frame), int(tid))]
            except KeyError:
                continue
            at = team[team.frame.between(end.frame, start.frame) & team.track_id.ne(tid)]
            near = np.hypot(at.x - ex, at.y - ey).min() if len(at) else np.inf
            doubts.append(
                {
                    "id": f"{tid}_{int(frag[j])}_{int(frag[j + 1])}",
                    "track": int(tid),
                    "frag_a": int(frag[j]),
                    "frag_b": int(frag[j + 1]),
                    "f_end": int(end.frame),
                    "f_start": int(start.frame),
                    "t_s": round(float(end.frame) / fps + start_s, 1),
                    "gap_s": round(float(start.frame - end.frame) / fps, 1),
                    "nearest_m": None if not np.isfinite(near) else round(float(near), 1),
                    "doubt": bool(near < NEAR_M),
                    "box_a": [round(float(v), 1) for v in (end.x1, end.y1, end.x2, end.y2)],
                }
            )

    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first = int(round(start_s * vfps))
    images = {}
    for f in sorted(want):
        cap.set(cv2.CAP_PROP_POS_FRAMES, first + f)
        ok, im = cap.read()
        if not ok:
            continue
        h, w = im.shape[:2]
        for key, x1, y1, x2, y2 in want[f]:
            bw, bh = x2 - x1, y2 - y1
            X1, X2 = int(max(0, x1 - 0.6 * bw)), int(min(w, x2 + 0.6 * bw))
            Y1, Y2 = int(max(0, y1 - 0.15 * bh)), int(min(h, y2 + 0.15 * bh))
            crop = im[Y1:Y2, X1:X2]
            if crop.size == 0:
                continue
            s = 160 / crop.shape[0]
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            images[key] = base64.b64encode(jpg.tobytes()).decode()
    cap.release()

    per_frame: dict[str, list] = {}
    for r in src.itertuples():
        per_frame.setdefault(str(int(r.frame)), []).append(
            [int(r.track_id), int(r.fragment)] + [round(float(v), 1) for v in (r.x1, r.y1, r.x2, r.y2)]
        )
    return {
        "team": team_role,
        "fps": fps,
        "start_s": start_s,
        "n_frames": int(frames.frame.max()) + 1,
        "video": {"file": "video", "width": width, "height": height},
        "pitch": {"length": float(meta.get("pitch_length", 105)), "width": float(meta.get("pitch_width", 68))},
        "boxes": per_frame,
        "players": players,
        "doubts": doubts,
        "images": images,
    }
