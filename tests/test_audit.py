from pitch_replay.audit import audit, format_report
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip


def _finding(result, rule):
    return next(f for f in result["findings"] if f["rule"] == rule)


def test_audit_runs_and_reports():
    result = audit(synthetic_clip())
    assert result["score"] >= 0
    assert "Auditoria" in format_report(result)


def test_audit_catches_teleport():
    clip = synthetic_clip()
    frames = clip.frames.copy()
    track = frames.loc[frames.role.eq("home") & frames.observed]
    tid = track.track_id.iloc[0]
    mid = int(track.loc[track.track_id.eq(tid), "frame"].median())
    rows = frames.track_id.eq(tid) & frames.frame.eq(mid)
    frames.loc[rows, "x"] = frames.loc[rows, "x"].clip(upper=20) + 10
    broken = Clip(clip.meta, frames, clip.view)
    assert _finding(audit(clip), "no_teleport")["count"] == 0
    assert _finding(audit(broken), "no_teleport")["count"] > 0
