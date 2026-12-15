"""Torso CIELAB colours and conservative per-track team/role assignment."""

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from ..tracking import DEFAULT_TEAM_COLOURS
from .calibration import grass_mask
from .video import VideoReader


ACHROMATIC_CHROMA = 12.0
DARK_KIT_L = 35.0


def track_colours(
    tracks: pd.DataFrame,
    reader: VideoReader,
    samples_per_track: int = 12,
    saturated: float | None = None,
    grass=None,
) -> pd.DataFrame:
    """Median torso colour per track in CIELAB.

    ``grass`` (a :class:`~.grass.GrassModel` of this video) replaces the
    generic green tests with the learned colour of this pitch.

    ``saturated`` (a fraction, e.g. 0.3) keeps only the most colourful
    non-grass pixels of each crop: on small, blurry distant players the kit
    is the most saturated thing in the box, while skin, shorts and blended
    grass edges pull a plain median towards brown.
    """
    requests = {}
    for tid, g in tracks.groupby("track_id"):
        for i in np.unique(
            np.linspace(0, len(g) - 1, min(samples_per_track, len(g))).astype(int)
        ):
            row = g.iloc[i]
            requests.setdefault(int(row.frame), []).append((int(tid), row))
    samples = {int(t): [] for t in tracks.track_id.unique()}
    for f, image in reader:
        rows = requests.get(f)
        if rows is None:
            continue
        h, w = image.shape[:2]
        for tid, r in rows:
            bw, bh = r.x2 - r.x1, r.y2 - r.y1
            x1, x2 = max(0, int(r.x1 + 0.2 * bw)), min(w, int(np.ceil(r.x2 - 0.2 * bw)))
            y1, y2 = (
                max(0, int(r.y1 + 0.18 * bh)),
                min(h, int(np.ceil(r.y1 + 0.55 * bh))),
            )
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
            if grass is not None:
                # This video's own turf, learned per zone: no kit colour is
                # mistaken for grass unless it really looks like the pitch.
                model = grass.at(f) if hasattr(grass, "at") else grass
                keep = ~model.is_grass(lab, (x1 + x2) / 2, (y1 + y2) / 2).reshape(
                    crop.shape[:2]
                )
                if keep.sum() < 2:
                    continue
            elif saturated is not None:
                # The HSV grass mask also swallows cyan and teal kits (it
                # removed over 90% of a light-blue shirt); the CIELAB green
                # test below is the grass filter in this mode.
                keep = np.ones(crop.shape[:2], bool)
            else:
                keep = grass_mask(crop) == 0
                if keep.sum() < 2:
                    # Fluorescent keeper kits share the grass hue range.
                    keep = np.ones(crop.shape[:2], bool)
            pixels = lab[keep]
            if saturated is not None and grass is None:
                # Grass that slips through the HSV mask (shadow, blur) is
                # still green in CIELAB; fluorescent keeper kits are far
                # yellower (b > 50) and survive.
                pixels = pixels[~((pixels[:, 1] < -5) & (pixels[:, 2] > 5) & (pixels[:, 2] < 50))]
                if len(pixels) == 0:
                    continue
            if saturated is not None and len(pixels) >= 4:
                chroma = np.hypot(pixels[:, 1], pixels[:, 2])
                # A black or white kit (referees) is achromatic: its most
                # colourful pixels are skin, so keep the plain median there.
                # Pale, washed-out distant players are not: only dark crops.
                dark = np.median(pixels[:, 0]) < DARK_KIT_L
                if not (dark and np.median(chroma) < ACHROMATIC_CHROMA):
                    pixels = pixels[chroma >= np.quantile(chroma, 1 - saturated)]
            samples[tid].append(np.median(pixels, axis=0))
    return pd.DataFrame(
        [(t, *np.median(s, axis=0)) for t, s in samples.items() if s],
        columns=["track_id", "L", "a", "b"],
    )


def _hex(lab):
    rgb = cv2.cvtColor(np.array([[lab]], np.float32), cv2.COLOR_LAB2RGB)[0, 0]
    return "#" + "".join(
        f"{v:02X}" for v in np.clip(np.rint(rgb * 255), 0, 255).astype(int)
    )


def assign_roles(
    colours: pd.DataFrame,
    positions: pd.DataFrame,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> tuple[pd.DataFrame, dict]:
    defaults = {
        "home_colour": DEFAULT_TEAM_COLOURS["home"],
        "away_colour": DEFAULT_TEAM_COLOURS["away"],
    }
    med = positions.groupby("track_id")[["x", "y"]].median()
    outside = (positions.x.abs() > pitch_length / 2) | (
        positions.y.abs() > pitch_width / 2
    )
    fraction = outside.groupby(positions.track_id).mean()
    allowed = med.index[
        (med.x.abs() <= pitch_length / 2 + 0.5)
        & (med.y.abs() <= pitch_width / 2 + 0.5)
        & (fraction <= 0.5)
    ]
    c = (
        colours.loc[colours.track_id.isin(allowed)]
        .dropna(subset=["L", "a", "b"])
        .drop_duplicates("track_id")
    )
    result = pd.DataFrame({"track_id": allowed, "role": "unknown"})
    if len(allowed) < 6 or len(c) < 6:
        return result, defaults
    features = c[["L", "a", "b"]].to_numpy()
    # Avoid a convergence warning when both kits have the same colour.
    if len(np.unique(features, axis=0)) < 2:
        return result, defaults
    km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(features)
    centres = km.cluster_centers_
    # A referee/keeper kit is not evidence of a second player kit. Require
    # both clusters to be supported by several tracks and a substantial share.
    support = np.bincount(km.labels_, minlength=2)
    if (
        support.min() < max(3, 0.2 * len(c))
        or np.linalg.norm(centres[0] - centres[1]) < 10
    ):
        return result, defaults
    labels = pd.Series(km.labels_, index=c.track_id)
    dist = np.linalg.norm(features - centres[km.labels_], axis=1)
    # Robust spread per kit; no fixed quota of players becomes referees.
    spread = np.array([np.median(dist[km.labels_ == i]) for i in range(2)])
    threshold = np.maximum(15.0, 4 * spread)
    distances = np.linalg.norm(features[:, None, :] - centres[None, :, :], axis=2)
    outlier = pd.Series((distances > threshold[None, :]).all(axis=1), index=c.track_id)
    # Prefer explicit timestamps; the pipeline supplies t. Otherwise fps may be in attrs.
    if "t" in positions:
        early = positions.loc[positions.t < positions.t.min() + 1]
    elif "fps" in positions.attrs:
        early = positions.loc[
            positions.frame < positions.frame.min() + positions.attrs["fps"]
        ]
    else:
        early = positions.loc[positions.frame.eq(positions.frame.min())]
    early = early.loc[early.track_id.isin(labels.index)]
    team_x = (
        early.assign(cluster=early.track_id.map(labels)).groupby("cluster").x.mean()
    )
    if len(team_x) < 2:
        team_x = (
            positions.loc[positions.track_id.isin(labels.index)]
            .assign(cluster=lambda d: d.track_id.map(labels))
            .groupby("cluster")
            .x.mean()
        )
    home = int(team_x.idxmin())
    side_x = (
        positions.loc[
            positions.track_id.isin(labels.index)
            & ~positions.track_id.map(outlier).fillna(False).astype(bool)
        ]
        .assign(cluster=lambda d: d.track_id.map(labels))
        .groupby("cluster")
        .x.mean()
    )
    assigned = {
        int(t): "home" if label == home else "away" for t, label in labels.items()
    }
    classes = (
        positions.groupby("track_id").cls.agg(lambda v: v.mode().iloc[0])
        if "cls" in positions
        else pd.Series(dtype=str)
    )
    for tid in labels.index:
        cls = classes.get(tid, "person")
        if cls == "referee":
            assigned[tid] = "referee"
            continue
        if cls == "goalkeeper" or outlier[tid]:
            x = med.loc[tid, "x"]
            if cls != "goalkeeper" and pitch_length / 2 - abs(x) > 25:
                assigned[tid] = "referee"
            else:
                # Same side as the team's mean formation, regardless of kit colour.
                cluster = (
                    min(side_x.index, key=lambda k: abs(side_x[k] - x))
                    if len(side_x)
                    else labels[tid]
                )
                assigned[tid] = "home" if cluster == home else "away"
    result["role"] = result.track_id.map(assigned).fillna("unknown")
    return result, {
        "home_colour": _hex(centres[home]),
        "away_colour": _hex(centres[1 - home]),
    }
