"""Kit colours labelled by hand: one or more clicked examples per role.

Automatic two-kit clustering breaks down when lighting changes across a wide
panorama, when goalkeepers, referees, benches and spectators are in shot, or
when one team's kit is pale. Clicking an example torso of each role once per
match is quick and makes classification explicit: every track takes the role
of the nearest example colour, or stays unknown when nothing is close.
"""

from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# Labelled role -> role in the tracking contract. Linesmen are not tracked.
ROLE_MAP = {
    "home": "home",
    "home_goalkeeper": "home",
    "away": "away",
    "away_goalkeeper": "away",
    "referee": "referee",
    "linesman": "unknown",
}
ROLE_KEYS = tuple(ROLE_MAP)
# Assistants stay near a touchline; the far one projects a few metres inside
# because the panorama's far edge has the largest calibration error.
LINESMAN_BAND_M = 8.0
LINESMAN_Y_SPREAD_M = 3.0
TEAM_RELAX = 1.6
STILL_M = 2.0
OUT_OF_PLAY_M = 3.0
FORMAT_VERSION = 1


@dataclass
class RoleExample:
    role: str
    lab: tuple[float, float, float]
    frame: int = 0
    pixel: tuple[float, float] = (0.0, 0.0)


@dataclass
class RoleExamples:
    examples: list[RoleExample] = field(default_factory=list)
    max_distance: float = 22.0  # CIELAB delta E beyond which a track is unknown

    def colours(self) -> tuple[np.ndarray, list[str]]:
        return (
            np.array([e.lab for e in self.examples], float).reshape(-1, 3),
            [e.role for e in self.examples],
        )


def save_role_examples(r: RoleExamples, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"format_version": FORMAT_VERSION, "kind": "role_examples", **asdict(r)}
    path.write_text(json.dumps(data, indent=2) + "\n")


def load_role_examples(path: Path) -> RoleExamples:
    data = json.loads(Path(path).read_text())
    if data.pop("format_version", None) != FORMAT_VERSION or data.pop("kind", None) != "role_examples":
        raise ValueError(f"{path} is not a role examples file (format 1)")
    examples = [
        RoleExample(e["role"], tuple(e["lab"]), int(e.get("frame", 0)), tuple(e.get("pixel", (0, 0))))
        for e in data.pop("examples")
    ]
    for e in examples:
        if e.role not in ROLE_MAP:
            raise ValueError(f"unknown role {e.role!r}; expected one of {ROLE_KEYS}")
    return RoleExamples(examples, **data)


def sample_torso(image: np.ndarray, x: float, y: float, radius: int = 4) -> tuple[float, float, float] | None:
    """Median CIELAB colour of non-grass pixels around a clicked torso point."""
    h, w = image.shape[:2]
    x0, x1 = max(0, int(x) - radius), min(w, int(x) + radius + 1)
    y0, y1 = max(0, int(y) - radius), min(h, int(y) + radius + 1)
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    # No HSV grass mask: it also removes cyan and teal kits. The CIELAB
    # green test is the grass filter, as in the per-track samples.
    lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3)
    green = (pixels[:, 1] < -5) & (pixels[:, 2] > 5) & (pixels[:, 2] < 50)
    if (~green).sum() >= 3:
        pixels = pixels[~green]
    # Same statistic as the per-track samples: the most colourful 30%,
    # except for dark achromatic kits whose most colourful pixels are skin.
    if len(pixels) >= 4:
        from .teams import ACHROMATIC_CHROMA, DARK_KIT_L

        chroma = np.hypot(pixels[:, 1], pixels[:, 2])
        dark = np.median(pixels[:, 0]) < DARK_KIT_L
        if not (dark and np.median(chroma) < ACHROMATIC_CHROMA):
            pixels = pixels[chroma >= np.quantile(chroma, 0.7)]
    return tuple(float(v) for v in np.median(pixels, axis=0))


# Lightness swings with sun and shade across a panorama far more than hue
# does, so it counts half in colour distances.
LAB_WEIGHTS = np.array([0.5, 1.0, 1.0])


def _distances(features: np.ndarray, refs: np.ndarray) -> np.ndarray:
    return np.linalg.norm((features[:, None] - refs[None]) * LAB_WEIGHTS, axis=2)


def _outside_play(positions, track_ids, official, role, share=0.7, margin_m=1.0):
    """Officials that are beyond every player towards their touchline in most frames."""
    players = set(track_ids[np.isin(role, ("home", "away")) & ~official])
    p = positions.loc[positions.track_id.isin(players)]
    far = p.groupby("frame").y.min()  # most negative = far side
    near = p.groupby("frame").y.max()
    out = np.zeros(len(track_ids), bool)
    for i in np.flatnonzero(official):
        g = positions.loc[positions.track_id.eq(track_ids[i]), ["frame", "y"]]
        side = np.sign(g.y.median()) or 1.0
        bound = (near if side > 0 else far).reindex(g.frame).to_numpy()
        ok = np.isfinite(bound)
        if not ok.any():
            continue
        beyond = side * (g.y.to_numpy()[ok] - bound[ok]) > -margin_m
        out[i] = beyond.mean() >= share
    return out


def assign_roles_by_examples(
    colours: pd.DataFrame,
    positions: pd.DataFrame,
    examples: RoleExamples,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    caps: dict[str, int] | None = None,
    keeper_ends: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Nearest labelled colour per track, with on-pitch and headcount limits.

    Tracks off the pitch (benches, spectators) are dropped as in
    ``assign_roles``. A track further than ``max_distance`` from every
    example stays unknown. A clicked pixel and a whole track are sampled
    differently, so once tracks are matched each role's reference moves to
    the median of its confident tracks. At any frame no role may have more
    simultaneous tracks than its cap (11 per team, 1 referee by default);
    the worst colour matches beyond the cap become unknown.

    ``keeper_ends`` maps ``home_goalkeeper``/``away_goalkeeper`` to the
    pitch x where that keeper was clicked. A keeper is a single small track
    whose kit is often washed out, so when colour alone does not find one,
    the deepest unclaimed track at that end, near the goal, becomes him.
    """
    caps = {"home": 11, "away": 11, "referee": 1, **(caps or {})}
    med = positions.groupby("track_id")[["x", "y"]].median()
    outside = (positions.x.abs() > pitch_length / 2) | (positions.y.abs() > pitch_width / 2)
    fraction = outside.groupby(positions.track_id).mean()
    # Someone standing still on a line may be a ball boy, but may as well be
    # a player waiting to take a throw-in or a corner. Keep them; they are
    # only the first to give way when a team would otherwise have twelve.
    spread = positions.groupby("track_id")[["x", "y"]].agg(lambda v: v.quantile(0.9) - v.quantile(0.1))
    on_edge = (med.x.abs() >= pitch_length / 2 - 1.0) | (med.y.abs() >= pitch_width / 2 - 1.0)
    idle_on_line = on_edge & (np.hypot(spread.x, spread.y) < STILL_M)
    # A player chasing the ball out of play stays a player: allow a few
    # metres beyond the lines, and only drop tracks that live outside.
    allowed = med.index[
        (med.x.abs() <= pitch_length / 2 + OUT_OF_PLAY_M)
        & (med.y.abs() <= pitch_width / 2 + OUT_OF_PLAY_M)
        & (fraction <= 0.5)
    ]
    result = pd.DataFrame({"track_id": allowed, "role": "unknown"})
    refs, labels = examples.colours()
    c = colours.loc[colours.track_id.isin(allowed)].dropna(subset=["L", "a", "b"])
    c = c.drop_duplicates("track_id")
    if not len(refs) or c.empty:
        from .teams import DEFAULT_TEAM_COLOURS

        return result, {
            "home_colour": DEFAULT_TEAM_COLOURS["home"],
            "away_colour": DEFAULT_TEAM_COLOURS["away"],
        }
    features = c[["L", "a", "b"]].to_numpy(float)
    labels = np.array(labels, dtype=object)
    for _ in range(2):
        d = _distances(features, refs)
        best = d.argmin(axis=1)
        distance = d[np.arange(len(c)), best]
        confident = distance <= examples.max_distance
        # Add each role's typical track colour as an extra reference.
        extra, extra_labels = [], []
        for name in dict.fromkeys(e.role for e in examples.examples):
            members = confident & (labels[best] == name)
            if members.sum() >= 3:
                extra.append(np.median(features[members], axis=0))
                extra_labels.append(name)
        if not extra:
            break
        base, base_labels = examples.colours()
        refs = np.vstack([base, extra])
        labels = np.array(list(base_labels) + extra_labels, dtype=object)
    d = _distances(features, refs)
    best = d.argmin(axis=1)
    distance = d[np.arange(len(c)), best]
    role = np.array([ROLE_MAP[labels[i]] for i in best], dtype=object)
    keeper = np.array([labels[i].endswith("_goalkeeper") for i in best])
    track_ids = c.track_id.to_numpy()
    # Referee and assistant referees usually wear the same kit; position
    # tells them apart. Assistants patrol a touchline, the referee the field.
    official = np.array([labels[i] in ("referee", "linesman") for i in best])
    ys = med.loc[track_ids, "y"].to_numpy()
    # An assistant runs along the line, outside play; the referee near a
    # touchline is still among the players. (Far-side calibration error makes
    # absolute y alone unreliable.)
    outside = _outside_play(positions, track_ids, official, role)
    on_line = official & outside & (np.abs(ys) >= pitch_width / 2 - LINESMAN_BAND_M)
    # One assistant per touchline: when two officials near the same line are
    # on the pitch at once, the one nearer the line is the assistant and the
    # other is the referee following play out wide.
    span = positions.groupby("track_id").frame.agg(["min", "max"])
    lo, hi = span.loc[track_ids, "min"].to_numpy(), span.loc[track_ids, "max"].to_numpy()
    for i in np.flatnonzero(on_line):
        for j in np.flatnonzero(on_line):
            if (
                i != j
                and np.sign(ys[i]) == np.sign(ys[j])
                and lo[i] <= hi[j]
                and lo[j] <= hi[i]
                and abs(ys[j]) > abs(ys[i])
            ):
                on_line[i] = False
    role[on_line] = ROLE_MAP["linesman"]
    role[official & ~on_line] = ROLE_MAP["referee"]
    # A dark kit is sampled noisily (skin and shadow pull it), so an in-field
    # official keeps the referee role at a looser colour match.
    referee_like = official & ~on_line & (distance <= 2 * examples.max_distance)
    # Distant players are small and washed out; a team kit somewhat beyond
    # the strict threshold is still that team (the headcount cap below
    # removes any excess).
    team_like = np.isin(role, ("home", "away")) & (
        distance <= TEAM_RELAX * examples.max_distance
    )
    referee_like |= team_like
    if keeper.any() and not keeper_ends:
        # Both keepers often wear similar kits: a keeper joins the team whose
        # outfield players are, on average, on his side of the pitch.
        team_x = {
            t: med.loc[track_ids[(role == t) & ~keeper], "x"].mean() for t in ("home", "away")
        }
        if all(np.isfinite(v) for v in team_x.values()):
            for k in np.flatnonzero(keeper):
                x = med.loc[track_ids[k], "x"]
                role[k] = min(team_x, key=lambda t: abs(team_x[t] - x))
    role[(distance > examples.max_distance) & ~referee_like] = "unknown"
    if keeper_ends:
        # Keepers by the end they guard: colour match there, else the
        # deepest unclaimed track near that goal.
        for name, end_x in keeper_ends.items():
            team = ROLE_MAP[name]
            side = np.sign(end_x) or 1.0
            depth = med.loc[track_ids, "x"].to_numpy() * side
            near_goal = np.abs(med.loc[track_ids, "y"].to_numpy()) < 20
            # Keeper kits are often alike, so any keeper colour counts here.
            pick = keeper & (distance <= 2 * examples.max_distance)
            pick &= depth > 0
            if pick.any():
                k = np.flatnonzero(pick)[np.argmax(depth[pick])]
            else:
                # Tracks kept only by the loose referee/team match are still
                # weak evidence; a washed-out keeper often lands there.
                loose = (distance > examples.max_distance) & referee_like
                outfield = (role != "unknown") & ~keeper & ~loose
                deepest = depth[outfield].max() if outfield.any() else -np.inf
                candidates = (
                    ((role == "unknown") | loose) & near_goal & (depth > deepest) & (depth > 0)
                )
                if not candidates.any():
                    continue
                k = np.flatnonzero(candidates)[np.argmax(depth[candidates])]
            role[k] = team
            keeper[k] = True
            distance[k] = 0.0  # keepers never lose their place to the headcount cap
        # With both keepers placed, other keeper-kit matches are not keepers.
        if len(keeper_ends) == 2:
            role[keeper & (distance > 0)] = "unknown"
    # Idle people on a line lose a headcount contest before anyone in play.
    idle = idle_on_line.reindex(track_ids).fillna(False).to_numpy(bool)
    cap_rank = distance + np.where(idle & (distance > 0), 3 * examples.max_distance, 0.0)
    assigned = pd.DataFrame({"track_id": track_ids, "role": role, "distance": cap_rank})
    # Headcount limits: per frame, keep the best colour matches of each role.
    active = positions.loc[positions.track_id.isin(assigned.track_id), ["frame", "track_id"]]
    active = active.merge(assigned, on="track_id")
    life = active.groupby("track_id").frame.transform("size")
    active = active.assign(life=life)
    demote = set()
    for r, cap in caps.items():
        # The one referee is whoever is there all along: a dark-kitted
        # fragment that briefly overlaps him is the one to lose the role.
        rows = active.loc[active.role.eq(r)]
        if r == "referee" and len(rows):
            short = rows.life < 0.5 * rows.life.max()
            rows = rows.assign(distance=rows.distance + short * 1e6)
        rows = rows.sort_values("distance")
        over = rows.groupby("frame").cumcount() >= cap
        # A track demoted in most of its frames loses the role entirely.
        share = over.groupby(rows.track_id).mean()
        demote |= set(share.index[share > 0.5])
        # Someone idle on a line who makes a twelfth even briefly is a ball
        # boy or a bench member, not a player waiting for a throw-in.
        idle_ids = set(np.asarray(track_ids)[idle])
        demote |= {t for t in share.index[share > 0.05] if t in idle_ids}
    assigned.loc[assigned.track_id.isin(demote), "role"] = "unknown"
    result["role"] = result.track_id.map(assigned.set_index("track_id").role).fillna("unknown")

    def hexcolour(name):
        labs = [e.lab for e in examples.examples if e.role == name]
        if not labs:
            return None
        rgb = cv2.cvtColor(np.array([[np.mean(labs, axis=0)]], np.float32), cv2.COLOR_LAB2RGB)[0, 0]
        return "#" + "".join(f"{v:02X}" for v in np.clip(np.rint(rgb * 255), 0, 255).astype(int))

    from .teams import DEFAULT_TEAM_COLOURS

    return result, {
        "home_colour": hexcolour("home") or DEFAULT_TEAM_COLOURS["home"],
        "away_colour": hexcolour("away") or DEFAULT_TEAM_COLOURS["away"],
    }
