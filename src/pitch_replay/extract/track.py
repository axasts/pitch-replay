"""MIT supervision ByteTrack, reset on every shot segment."""

import pandas as pd
import supervision as sv
from .detect import DET_COLUMNS
from ..tracking import Segment


def track_people(
    dets: pd.DataFrame, fps: float, segments: list[Segment]
) -> pd.DataFrame:
    people = dets.loc[dets.cls.ne("ball")]
    groups = {int(f): g for f, g in people.groupby("frame")}
    empty = people.iloc[:0]
    rows, next_id = [], 1
    classes = {"person": 0, "referee": 1, "goalkeeper": 2}
    for segment in segments:
        if not segment.usable:
            continue
        tracker = sv.ByteTrack(
            frame_rate=round(fps),
            # Weak boxes (down to 0.1) were tried in ByteTrack's second pass:
            # fewer cuts in the tuning minute but duplicates and identity
            # swaps on held-out clips (validation 19.9 -> 25.6).
            track_activation_threshold=0.25,
            # A longer buffer was tried (3 s) and audited worse: stale
            # predictions grab the wrong player. Gaps are bridged in pitch
            # space by stitch_tracks instead.
            lost_track_buffer=round(fps),
            minimum_matching_threshold=0.8,
        )
        identities = {}
        for frame in range(segment.start_frame, segment.end_frame + 1):
            group = groups.get(frame, empty)
            detected = sv.Detections(
                xyxy=group[["x1", "y1", "x2", "y2"]]
                .to_numpy(dtype=float)
                .reshape(-1, 4),
                confidence=group.confidence.to_numpy(dtype=float),
                class_id=group.cls.map(classes).to_numpy(dtype=int),
            )
            tracked = tracker.update_with_detections(detected)
            for i in range(len(tracked)):
                old = int(tracked.tracker_id[i])
                if old not in identities:
                    identities[old] = next_id
                    next_id += 1
                rows.append(
                    (
                        frame,
                        *tracked.xyxy[i],
                        float(tracked.confidence[i]),
                        ("person", "referee", "goalkeeper")[tracked.class_id[i]],
                        identities[old],
                    )
                )
    result = pd.DataFrame(rows, columns=DET_COLUMNS + ["track_id"])
    result["track_id"] = result.track_id.astype("int64")
    return result
