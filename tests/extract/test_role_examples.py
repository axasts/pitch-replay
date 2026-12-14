import numpy as np
import pandas as pd

from pitch_replay.extract.role_examples import (
    RoleExample,
    RoleExamples,
    assign_roles_by_examples,
    load_role_examples,
    sample_torso,
    save_role_examples,
)

RED, CYAN, YELLOW, BLACK = (40, 40, 10), (55, -15, -25), (95, -20, 70), (10, 0, 0)


def _setup(n_home=11, n_away=11, extra=()):
    rows, colours = [], []
    tid = 1
    for team, n, x0, lab in (("home", n_home, -20, RED), ("away", n_away, 20, CYAN)):
        for i in range(n):
            for f in range(5):
                rows.append((f, tid, x0 + i % 5, -20 + 4 * i))
            colours.append((tid, *np.add(lab, (i % 3, -(i % 2), 0))))
            tid += 1
    for x, lab in extra:
        for f in range(5):
            rows.append((f, tid, x, 0.0))
        colours.append((tid, *lab))
        tid += 1
    pos = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y"])
    return pos, pd.DataFrame(colours, columns=["track_id", "L", "a", "b"])


EXAMPLES = RoleExamples(
    [
        RoleExample("home", RED),
        RoleExample("away", CYAN),
        RoleExample("home_goalkeeper", YELLOW),
        RoleExample("away_goalkeeper", YELLOW),
        RoleExample("referee", BLACK),
    ]
)


def test_nearest_example_colour_assigns_roles():
    pos, colours = _setup(10, 10, extra=[(-50, YELLOW), (50, YELLOW), (0, BLACK)])
    roles, meta = assign_roles_by_examples(colours, pos, EXAMPLES)
    r = roles.set_index("track_id").role
    assert (r.iloc[:10] == "home").all() and (r.iloc[10:20] == "away").all()
    # Keepers in the same kit join the team on their side.
    assert r.iloc[20] == "home" and r.iloc[21] == "away"
    assert r.iloc[22] == "referee"
    assert meta["home_colour"].startswith("#")


def test_far_colours_and_off_pitch_tracks_are_not_players():
    pos, colours = _setup(5, 5, extra=[(0, (60, 60, 60))])
    pos = pd.concat([pos, pd.DataFrame({"frame": range(5), "track_id": 99, "x": 0.0, "y": 45.0})])
    colours = pd.concat([colours, pd.DataFrame([(99, *RED)], columns=colours.columns)])
    roles, _ = assign_roles_by_examples(colours, pos, EXAMPLES)
    r = roles.set_index("track_id").role
    assert r.iloc[10] == "unknown"
    assert 99 not in r.index


def test_headcount_cap_demotes_worst_matches():
    pos, colours = _setup(13, 11)
    colours.loc[colours.track_id.isin([12, 13]), ["a"]] += 12  # worst red matches
    roles, _ = assign_roles_by_examples(colours, pos, EXAMPLES)
    r = roles.set_index("track_id").role
    assert (r == "home").sum() == 11
    assert r.loc[12] == "unknown" and r.loc[13] == "unknown"


def test_tracks_sampled_differently_from_clicks_still_match():
    # Whole-track samples come out brighter and yellower than a clicked
    # shirt pixel; the team reference follows its confident tracks.
    pos, colours = _setup(11, 11)
    shift = np.array([8, 12, 14])
    home = colours.track_id <= 11
    colours.loc[home, ["L", "a", "b"]] += shift
    colours.loc[home & (colours.track_id > 7), ["L", "a", "b"]] += shift
    roles, _ = assign_roles_by_examples(colours, pos, EXAMPLES)
    r = roles.set_index("track_id").role
    assert (r.iloc[:11] == "home").all() and (r.iloc[11:22] == "away").all()


def test_keeper_found_at_the_goal_he_was_clicked_at():
    washed = (85, -2, 14)  # a neon kit sampled as near-white
    pos, colours = _setup(10, 10, extra=[(-50, washed), (40, YELLOW), (0, (80, 0, 0))])
    roles, _ = assign_roles_by_examples(
        colours, pos, EXAMPLES, keeper_ends={"home_goalkeeper": -48.0, "away_goalkeeper": 47.0}
    )
    r = roles.set_index("track_id").role
    assert r.iloc[20] == "home" and r.iloc[21] == "away"
    assert r.iloc[22] == "unknown"


def test_save_load_and_sampling(tmp_path):
    save_role_examples(EXAMPLES, tmp_path / "roles.json")
    loaded = load_role_examples(tmp_path / "roles.json")
    assert [e.role for e in loaded.examples] == [e.role for e in EXAMPLES.examples]
    image = np.full((50, 50, 3), (40, 120, 40), np.uint8)
    image[20:30, 20:30] = (30, 30, 200)  # red shirt (BGR)
    lab = sample_torso(image, 25, 25)
    assert lab is not None and lab[1] > 30


def test_label_session_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from pitch_replay.extract.label_roles_ui import RoleLabelSession, run_label_roles

    s = RoleLabelSession(RoleExamples())
    image = np.full((50, 50, 3), (30, 30, 200), np.uint8)
    s.choose(2)
    assert s.add(image, 0, 25, 25) and s.examples.examples[0].role == "away"
    assert "home player" in s.missing()

    class Info:
        path, fps, n_frames, width, height = tmp_path / "v.mp4", 25.0, 3, 64, 36

    class Reader:
        info = Info

        def read(self, frame):
            return np.zeros((36, 64, 3), np.uint8)

    run_label_roles(Reader(), tmp_path / "roles.json", max_frames=2)
