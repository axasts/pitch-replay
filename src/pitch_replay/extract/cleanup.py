"""Pitch-space fragment stitching and segment-local measurement cleanup."""

import numpy as np
import pandas as pd
from ..tracking import Segment


def _endpoint(g: pd.DataFrame, fps: float, head: bool) -> np.ndarray:
    """Median position over the first/last 0.2 s: one noisy box must not decide."""
    n = max(1, round(0.2 * fps))
    part = g.iloc[:n] if head else g.iloc[-n:]
    return part[["x", "y"]].median().to_numpy(dtype=float)


def stitch_tracks(
    pos: pd.DataFrame,
    roles: pd.DataFrame,
    fps: float,
    max_gap_s: float = 10.0,
    max_speed: float = 7.0,
    slack_m: float = 2.0,
    appearance: dict | None = None,
    appearance_weight: float = 10.0,
    min_similarity: float = 0.5,
) -> pd.DataFrame:
    """Join track fragments of one person across detector gaps.

    ``appearance`` maps track ids to unit embedding vectors (see
    :mod:`.appearance`). When both ends have one, unlike-looking fragments
    cost more, and pairs below ``min_similarity`` are never joined.

    A fragment ending and a later fragment of the same role and segment are
    candidates when the gap is at most ``max_gap_s`` and the distance could
    be covered at ``max_speed`` plus ``slack_m`` of measurement error. All
    ends and starts are matched at once (minimum total cost), so an early
    greedy choice cannot steal a later fragment's true continuation.
    """
    from scipy.optimize import linear_sum_assignment

    result = pos.copy()
    if pos.empty:
        return result
    role = roles.set_index("track_id").role.to_dict()
    info = {}
    for tid, g in pos.groupby("track_id"):
        g = g.sort_values("frame")
        info[int(tid)] = (
            int(g.frame.iloc[0]),
            int(g.frame.iloc[-1]),
            _endpoint(g, fps, True),
            _endpoint(g, fps, False),
            g.segment_id.iloc[0] if "segment_id" in g else 0,
            role.get(tid, "unknown"),
        )
    ids = sorted(info)
    index = {t: i for i, t in enumerate(ids)}
    big = 1e9
    cost = np.full((len(ids), len(ids)), big)
    for a in ids:
        a_start, a_end, _, a_tail, a_seg, a_role = info[a]
        for b in ids:
            b_start, _, b_head, _, b_seg, b_role = info[b]
            gap = (b_start - a_end) / fps
            if not 0 < gap <= max_gap_s or a_role != b_role or a_seg != b_seg:
                continue
            distance = float(np.linalg.norm(b_head - a_tail))
            if distance > slack_m + max_speed * gap:
                continue
            # Prefer near, then soon: a metre costs as much as half a second.
            c = distance + 2.0 * gap
            if appearance and a in appearance and b in appearance:
                sim = float(np.dot(appearance[a], appearance[b]))
                if sim < min_similarity:
                    continue
                c += appearance_weight * (1.0 - sim)
            cost[index[a], index[b]] = c
    if not (cost < big).any():
        return result
    rows, cols = linear_sum_assignment(cost)
    successor = {
        ids[r]: ids[c] for r, c in zip(rows, cols) if cost[r, c] < big
    }
    predecessor = {b: a for a, b in successor.items()}
    remap = {}
    for t in ids:
        if t in predecessor:
            continue
        chain, cur = [t], t
        while cur in successor:
            cur = successor[cur]
            chain.append(cur)
        for c in chain:
            remap[c] = t
    result["track_id"] = result.track_id.map(remap).astype("int64")
    return result


def clean_tracks(
    pos: pd.DataFrame,
    fps: float,
    segments: list[Segment],
    smooth_s: float = 0.4,
    max_speed: float = 12.0,
    carry_s: float = 2.0,
) -> pd.DataFrame:
    result = pos.iloc[:0].copy()
    if "observed" not in result:
        result["observed"] = pd.Series(dtype=bool)
    if "confidence" not in result:
        result["confidence"] = pd.Series(dtype=float)
    pieces = []
    window = max(1, round(smooth_s * fps))
    # An odd centred window avoids a systematic half-frame displacement.
    if window % 2 == 0:
        window += 1
    for sid, s in enumerate(segments):
        if not s.usable:
            continue
        subset = pos.loc[pos.frame.between(s.start_frame, s.end_frame)]
        for _, g in subset.groupby("track_id"):
            g = g.sort_values("frame").copy()
            xy = g[["x", "y"]].to_numpy(dtype=float)
            frames = g.frame.to_numpy()
            keep = np.ones(len(g), bool)
            # Test the two immediate neighbours independently. A bad first
            # measurement must not become the reference for the whole track.
            for i in range(len(g)):
                neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(g)]
                keep[i] = not neighbours or not all(
                    np.linalg.norm(xy[i] - xy[j]) * fps / abs(frames[i] - frames[j])
                    > max_speed
                    for j in neighbours
                )
            g = g.loc[keep].copy()
            if len(g) < 3:
                continue
            g["observed"] = True
            if "confidence" not in g:
                g["confidence"] = 1.0
            # Never smooth across missing frames, cuts or rejected jumps.
            runs = g.frame.diff().ne(1).cumsum()
            for axis in ["x", "y"]:
                g[axis] = g.groupby(runs)[axis].transform(
                    lambda v: v.rolling(window, center=True, min_periods=1).mean()
                )
            pieces.append(g)
            last = g.iloc[-1]
            count = min(round(carry_s * fps), s.end_frame - int(last.frame))
            if count > 0 and len(g) / fps >= 0.4:
                carried = pd.DataFrame([last.to_dict() for _ in range(count)])
                carried["frame"] = np.arange(
                    int(last.frame) + 1, int(last.frame) + count + 1
                )
                carried["observed"] = False
                carried["confidence"] = 0.0
                pieces.append(carried)
    if pieces:
        result = (
            pd.concat(pieces, ignore_index=True)
            .sort_values(["frame", "track_id"])
            .reset_index(drop=True)
        )
        result["frame"] = result.frame.astype("int64")
        result["track_id"] = result.track_id.astype("int64")
        result["observed"] = result.observed.astype(bool)
    return result
