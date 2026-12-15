"""Audit extracted tracking against football rules and human physics.

Every check states what should be true at each moment of a match, counts the
moments where the data disagrees, and attributes each disagreement to its
most likely cause, so an extraction change can be judged by whether it
lowers the errors rather than by eye. The score is comparable only between
runs over the same clip.
"""

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from .tracking import Clip

PLAYERS_PER_TEAM = 11
MAX_SPEED = 10.5  # m/s; elite sprint peaks are about 10-10.5 m/s
MAX_ACCEL = 8.0  # m/s^2 sustained over 0.4 s
JUMP_M = 1.0  # one frame at 25 fps is 25 m/s: a jump, not a run
DUPLICATE_M = 0.6
EDGE_M = 3.0  # births or deaths this close to a pitch line may be real
CROWD_M = 2.5
FAR_Y = -20.0  # far touchline side, smallest people in a panorama
TEAMS = ("home", "away")
LINESMAN_BAND_M = 8.0
WARMUP_S = 1.0


@dataclass
class Finding:
    rule: str
    kind: str  # "football" | "physics" | "identity"
    description: str
    count: float
    unit: str
    causes: dict = field(default_factory=dict)


def _people(frames: pd.DataFrame) -> pd.DataFrame:
    return frames.loc[frames.role.ne("ball")].copy()


def _speeds(p: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Frame-to-frame speed along observed, consecutive samples of each track."""
    p = p.loc[p.observed].sort_values(["track_id", "frame"])
    d = p.groupby("track_id")[["frame", "x", "y"]].diff()
    ok = d.frame.eq(1)
    step = np.hypot(d.x, d.y)
    out = p.assign(step=step, speed=step * fps).loc[ok]
    return out


def _births_deaths(p: pd.DataFrame, meta, first: int, last: int) -> pd.DataFrame:
    """Where each track starts and stops being observed, if not at clip ends."""
    obs = p.loc[p.observed & p.role.isin(TEAMS + ("referee",))]
    warmup = round(WARMUP_S * meta.fps)
    rows = []
    half_l, half_w = meta.pitch_length / 2, meta.pitch_width / 2
    for tid, g in obs.groupby("track_id"):
        g = g.sort_values("frame")
        for event, r in (("birth", g.iloc[0]), ("death", g.iloc[-1])):
            # The tracker needs a moment to confirm everyone at the start of a
            # clip; that happens once per match, so it is not an identity cut.
            if event == "birth" and r.frame <= first + warmup:
                continue
            if event == "death" and r.frame >= last - warmup:
                continue
            inside = abs(r.x) < half_l - EDGE_M and abs(r.y) < half_w - EDGE_M
            rows.append((int(tid), event, int(r.frame), r.x, r.y, r.role, inside))
    return pd.DataFrame(
        rows, columns=["track_id", "event", "frame", "x", "y", "role", "inside"]
    )


def _crowded(p: pd.DataFrame, events: pd.DataFrame) -> np.ndarray:
    by_frame = {f: g for f, g in p.loc[p.observed].groupby("frame")}
    out = []
    for e in events.itertuples():
        g = by_frame.get(e.frame)
        if g is None:
            out.append(False)
            continue
        others = g.loc[g.track_id.ne(e.track_id)]
        d = np.hypot(others.x - e.x, others.y - e.y)
        out.append(bool((d < CROWD_M).any()))
    return np.array(out, bool)


def _linkable(events: pd.DataFrame, fps: float, max_gap_s: float = 10.0) -> set:
    """Deaths that a same-role birth could continue at a human speed."""
    deaths = events.loc[events.event.eq("death") & events.inside]
    births = events.loc[events.event.eq("birth") & events.inside]
    linked = set()
    for d in deaths.itertuples():
        b = births.loc[
            births.role.eq(d.role)
            & births.frame.gt(d.frame)
            & births.frame.le(d.frame + max_gap_s * fps)
        ]
        if b.empty:
            continue
        gap = (b.frame - d.frame) / fps
        reach = np.hypot(b.x - d.x, b.y - d.y)
        if (reach <= 2.0 + 7.0 * gap).any():
            linked.add(d.track_id)
    return linked


def audit(clip: Clip) -> dict:
    meta = clip.meta
    fps = meta.fps
    frames = clip.frames
    p = _people(frames)
    n_frames = int(frames.frame.nunique()) or 1
    first, last = int(frames.frame.min()), int(frames.frame.max())
    minutes = n_frames / fps / 60
    half_l, half_w = meta.pitch_length / 2, meta.pitch_width / 2
    findings: list[Finding] = []

    # Football: headcounts per frame.
    present = p.loc[p.role.isin(TEAMS + ("referee",))]
    counts = present.groupby(["frame", "role"]).track_id.nunique().unstack(fill_value=0)
    counts = counts.reindex(columns=list(TEAMS) + ["referee"], fill_value=0)
    counts = counts.reindex(range(first, last + 1), fill_value=0)
    over = sum(int((counts[t] > PLAYERS_PER_TEAM).sum()) for t in TEAMS)
    findings.append(
        Finding(
            "max_11_per_team",
            "football",
            "Cap equip pot tenir més d'11 jugadors al camp alhora",
            over / n_frames * 100,
            "% fotogrames-equip",
        )
    )
    observed = p.loc[p.observed & p.role.isin(TEAMS)]
    seen = observed.groupby(["frame", "role"]).track_id.nunique().unstack(fill_value=0)
    seen = seen.reindex(columns=list(TEAMS), fill_value=0).reindex(
        range(first, last + 1), fill_value=0
    )
    missing = (PLAYERS_PER_TEAM - seen).clip(lower=0).mean().mean()
    findings.append(
        Finding(
            "all_players_seen",
            "football",
            "Amb càmera fixa que veu tot el camp, s'haurien de veure els 11 de cada equip",
            float(missing),
            "jugadors perduts de mitjana per equip",
        )
    )
    refs = int((counts["referee"] > 1).sum())
    findings.append(
        Finding(
            "one_referee",
            "football",
            "Només hi ha un àrbitre principal al camp",
            refs / n_frames * 100,
            "% fotogrames",
        )
    )
    off = p.loc[p.observed & ((p.x.abs() > half_l + EDGE_M) | (p.y.abs() > half_w + EDGE_M))]
    findings.append(
        Finding(
            "inside_pitch",
            "football",
            "Els jugadors en joc són dins del camp (marge de 3 m)",
            len(off) / max(1, int(p.observed.sum())) * 100,
            "% posicions",
        )
    )
    unknown = p.loc[p.observed & p.role.eq("unknown")]
    # Assistant referees are untracked by design: an unknown track that keeps
    # to a touchline is a linesman, not an error.
    line_y = unknown.groupby("track_id").y.median().abs()
    linesmen = set(line_y.index[line_y >= half_w - LINESMAN_BAND_M])
    on_line = unknown.track_id.isin(linesmen)
    findings.append(
        Finding(
            "known_role",
            "football",
            "Tota persona al camp és d'un equip, l'àrbitre o un linier a la banda",
            (~on_line).sum() / max(1, int(p.observed.sum())) * 100,
            "% posicions sense equip",
            {"posicions de liniers (correctes)": int(on_line.sum())},
        )
    )
    per_frame = unknown.loc[on_line].groupby("frame").track_id.nunique()
    findings.append(
        Finding(
            "max_2_linesmen",
            "football",
            "Hi ha com a molt 2 liniers, un a cada banda",
            float((per_frame > 2).sum() / n_frames * 100),
            "% fotogrames",
        )
    )
    findings.append(
        Finding(
            "referee_present",
            "football",
            "L'àrbitre principal és al camp en tot moment",
            float((counts["referee"] == 0).sum() / n_frames * 100),
            "% fotogrames sense àrbitre",
        )
    )

    # Physics.
    s = _speeds(p.loc[p.role.isin(TEAMS + ("referee",))], fps)
    jumps = s.loc[s.step > JUMP_M]
    findings.append(
        Finding(
            "no_teleport",
            "physics",
            "Ningú es desplaça més d'1 m entre dos fotogrames seguits (25 m/s)",
            len(jumps) / minutes,
            "salts per minut",
            {
                "lluny (banda del fons)": int((jumps.y < FAR_Y).sum()),
                "a prop": int((jumps.y >= FAR_Y).sum()),
            },
        )
    )
    moving = p.loc[p.observed & p.role.isin(TEAMS + ("referee",))].sort_values(
        ["track_id", "frame"]
    )
    smooth = pd.concat(
        [_track_kinematics(g, fps) for _, g in moving.groupby("track_id")]
        or [_track_kinematics(moving.iloc[:0], fps)]
    )
    fast = smooth.loc[smooth.speed > MAX_SPEED]
    findings.append(
        Finding(
            "max_speed",
            "physics",
            f"Ningú corre a més de {MAX_SPEED * 3.6:.0f} km/h",
            fast.track_id.nunique(),
            "traces que el superen",
            {
                "lluny (banda del fons)": int((fast.y < FAR_Y).sum()),
                "a prop": int((fast.y >= FAR_Y).sum()),
            },
        )
    )
    accel = smooth.loc[smooth.accel.abs() > MAX_ACCEL]
    findings.append(
        Finding(
            "max_accel",
            "physics",
            f"Ningú accelera o frena més de {MAX_ACCEL:g} m/s²",
            len(accel) / max(1, len(smooth)) * 100,
            "% mostres",
        )
    )
    dup = _duplicates(p.loc[p.observed & p.role.isin(TEAMS + ("referee",))])
    findings.append(
        Finding(
            "no_duplicates",
            "physics",
            "Dues traces no poden ocupar el mateix lloc durant més de mig segon",
            dup / minutes,
            "parelles duplicades per minut",
        )
    )

    # Identity: a player cannot appear or vanish in the middle of the pitch.
    events = _births_deaths(p, meta, first, last)
    inner = events.loc[events.inside].copy()
    if len(inner):
        inner["crowded"] = _crowded(p, inner)
    else:
        inner["crowded"] = pd.Series(dtype=bool)
    link = _linkable(events, fps)
    deaths = inner.loc[inner.event.eq("death")]
    causes = {
        "oclusió / jugadors junts": int(inner.crowded.sum()),
        "lluny (banda del fons)": int((~inner.crowded & (inner.y < FAR_Y)).sum()),
        "pèrdua del detector": int((~inner.crowded & (inner.y >= FAR_Y)).sum()),
        "unible amb una altra traça (stitching)": int(deaths.track_id.isin(link).sum()),
    }
    findings.append(
        Finding(
            "continuous_identity",
            "identity",
            "Un jugador no apareix ni desapareix al mig del camp",
            len(inner) / minutes,
            "talls per minut",
            causes,
        )
    )
    team_tracks = p.loc[p.role.isin(TEAMS)].groupby("role").track_id.nunique()
    findings.append(
        Finding(
            "one_track_per_player",
            "identity",
            "Cada jugador hauria de ser una sola traça (ideal 11 per equip)",
            float(team_tracks.sum() / (2 * PLAYERS_PER_TEAM)),
            "traces per jugador",
            {t: int(team_tracks.get(t, 0)) for t in TEAMS},
        )
    )
    carried = 1 - p.observed.mean() if len(p) else 0.0
    findings.append(
        Finding(
            "observed_share",
            "identity",
            "Les posicions haurien de ser vistes, no estimades",
            float(carried * 100),
            "% posicions estimades",
        )
    )
    result = {
        "minutes": minutes,
        "findings": [f.__dict__ for f in findings],
        "score": _score(findings),
        "advice": _advice(findings),
    }
    return result


def _track_kinematics(g: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Speed and acceleration over 0.4 s windows of consecutive samples."""
    w = max(1, round(0.4 * fps))
    runs = g.frame.diff().ne(1).cumsum()
    out = []
    for _, r in g.groupby(runs):
        if len(r) <= 2 * w:
            continue
        xy = r[["x", "y"]].to_numpy(float)
        v = np.hypot(*(xy[w:] - xy[:-w]).T) * fps / w
        a = (v[w:] - v[:-w]) * fps / w
        k = r.iloc[w:].assign(speed=v, accel=np.r_[np.full(w, 0.0), a])
        out.append(k)
    if not out:
        return g.iloc[:0].assign(speed=pd.Series(dtype=float), accel=pd.Series(dtype=float))
    return pd.concat(out)


def _duplicates(obs: pd.DataFrame) -> int:
    pairs = {}
    for f, g in obs.groupby("frame"):
        if len(g) < 2:
            continue
        xy = g[["x", "y"]].to_numpy(float)
        d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
        i, j = np.nonzero(np.triu(d < DUPLICATE_M, 1))
        ids = g.track_id.to_numpy()
        for a, b in zip(ids[i], ids[j]):
            pairs[(a, b)] = pairs.get((a, b), 0) + 1
    fps_half = 12
    return sum(1 for n in pairs.values() if n >= fps_half)


WEIGHTS = {
    "max_11_per_team": 1.0,
    "all_players_seen": 3.0,
    "one_referee": 0.5,
    "referee_present": 0.1,
    "max_2_linesmen": 0.5,
    "inside_pitch": 1.0,
    "known_role": 1.0,
    "no_teleport": 0.2,
    "max_speed": 1.0,
    "max_accel": 0.5,
    "no_duplicates": 1.0,
    "continuous_identity": 1.0,
    "one_track_per_player": 10.0,
    "observed_share": 0.3,
}


def _score(findings: list[Finding]) -> float:
    """Weighted error total; lower is better, 0 would be perfect data."""
    total = 0.0
    for f in findings:
        value = f.count - 1 if f.rule == "one_track_per_player" else f.count
        total += WEIGHTS.get(f.rule, 1.0) * max(0.0, value)
    return round(total, 2)


def _advice(findings: list[Finding]) -> list[str]:
    by = {f.rule: f for f in findings}
    tips = []
    cuts = by["continuous_identity"]
    c = cuts.causes
    if cuts.count > 0:
        main = max(
            (k for k in c if k != "unible amb una altra traça (stitching)"),
            key=c.get,
        )
        if c.get("unible amb una altra traça (stitching)", 0):
            tips.append(
                "Hi ha talls que es podrien unir amb una traça posterior del mateix "
                "equip a velocitat humana: allargar la finestra d'unió de traces "
                "(stitching) i fer-la global en lloc de voraç."
            )
        if main == "oclusió / jugadors junts":
            tips.append(
                "La majoria de talls passen quan hi ha jugadors junts: donar més "
                "memòria al tracker (lost_track_buffer) i associar per posició al "
                "camp i no només per caixa a la imatge."
            )
        elif main == "lluny (banda del fons)":
            tips.append(
                "La majoria de talls són a la banda del fons: tiles més petites o més "
                "resolució del detector per als jugadors llunyans."
            )
        else:
            tips.append(
                "El detector perd jugadors sense motiu aparent: baixar el llindar de "
                "confiança o provar un model més gran."
            )
    if by["max_11_per_team"].count > 0.5:
        tips.append(
            "Massa jugadors d'un equip alhora: hi ha traces duplicades o colors mal "
            "assignats; aplicar el límit d'11 fotograma a fotograma."
        )
    if by["no_duplicates"].count > 0:
        tips.append("Traces duplicades al mateix lloc: fusionar-les.")
    if by["max_speed"].count > 0 or by["no_teleport"].count > 1:
        tips.append(
            "Velocitats impossibles: probablement canvis d'identitat entre dos "
            "jugadors o errors de calibració lluny de la càmera."
        )
    if by["known_role"].count > 2:
        tips.append("Massa persones sense equip: revisar els colors d'exemple.")
    return tips


def format_report(result: dict) -> str:
    lines = [
        f"# Auditoria ({result['minutes']:.1f} min)",
        "",
        f"Puntuació d'error: **{result['score']}** (com més baixa, millor)",
        "",
        "| Norma | Tipus | Valor | Unitat | Causes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for f in result["findings"]:
        causes = ", ".join(f"{k}: {v}" for k, v in f["causes"].items())
        lines.append(
            f"| {f['description']} | {f['kind']} | {f['count']:.2f} | {f['unit']} | {causes} |"
        )
    lines += ["", "## Propostes", ""] + [f"- {t}" for t in result["advice"]]
    return "\n".join(lines) + "\n"
