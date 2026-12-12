"""The elite-manager study: squad rebuilds, cohort membership, flows, scoring and the signal test.

All synthetic. The rebuild is the piece most likely to be quietly wrong — a Free Hit that never
reverts, or a transfer list truncated by the endpoint, shifts every squad after it — and the
``deadline`` cohort is the piece most likely to leak, by reading a rank from after the deadline
it is supposed to describe.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from fplass.study import cohorts, crawl, missed, signal, store

SQUAD = list(range(1, 16))


def _picks(entry: int, gw: int, elements) -> pd.DataFrame:
    return pd.DataFrame({"entry": entry, "gw": gw, "element": list(elements)})


def _transfers(entry: int, rows) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"entry": entry, "gw": gw, "element_out": o, "element_in": i,
             "time": pd.Timestamp("2026-08-01") + pd.Timedelta(hours=n)}
            for n, (gw, o, i) in enumerate(rows)
        ]
    )


def test_chains_within_a_week_net_out():
    assert cohorts.collapse_chains([(1, 2), (2, 3)]) == [(1, 3)]
    assert cohorts.collapse_chains([(1, 2), (2, 1)]) == []
    assert cohorts.collapse_chains([(1, 2), (4, 5)]) == [(1, 2), (4, 5)]


def test_a_free_hit_squad_reverts_the_week_after():
    transfers = _transfers(
        1,
        [
            (2, 1, 16),  # a normal transfer
            (3, 2, 17), (3, 3, 18),  # Free Hit
            (4, 4, 19),  # applied to the pre-Free-Hit squad
        ],
    )
    chips = pd.DataFrame({"entry": [1], "gw": [3], "chip": ["freehit"]})
    squads = cohorts.rebuild_squads(_picks(1, 1, SQUAD), transfers, chips, last_gw=4)
    played = {g: set(f["element"]) for g, f in squads.squads.groupby("gw")}
    kept = {g: set(f["element"]) for g, f in squads.kept.groupby("gw")}
    assert played[3] == (set(SQUAD) - {1, 2, 3}) | {16, 17, 18}
    assert kept[3] == kept[2] == (set(SQUAD) - {1}) | {16}
    assert played[4] == (set(SQUAD) - {1, 4}) | {16, 19}
    assert all(len(s) == 15 for s in played.values())
    moves = squads.moves.set_index("gw")
    assert moves.loc[3, "chip"].tolist() == ["freehit", "freehit"]


def test_stored_picks_override_a_truncated_transfer_list():
    """The endpoint returns 500 transfers at most; the earliest fall off."""
    # GW2's transfer (1 -> 16) is missing from the list, but GW2's picks are stored.
    picks = pd.concat([_picks(1, 1, SQUAD), _picks(1, 2, [16, *SQUAD[1:]])])
    transfers = _transfers(1, [(3, 2, 17)])
    positions = {e: "1" for e in range(1, 30)}
    squads = cohorts.rebuild_squads(picks, transfers, pd.DataFrame(columns=["entry", "gw", "chip"]),
                                    last_gw=3, positions=positions)
    assert squads.mismatched == 1
    played = {g: set(f["element"]) for g, f in squads.squads.groupby("gw")}
    assert played[3] == (set(SQUAD) - {1, 2}) | {16, 17}
    moves = squads.moves
    assert set(zip(moves["gw"], moves["element_out"], moves["element_in"], strict=True)) == {
        (2, 1, 16), (3, 2, 17)
    }


@pytest.fixture
def managers(tmp_path):
    path = tmp_path / "managers.duckdb"
    con = store.connect_managers(path)
    con.execute(
        """
        INSERT INTO manager_entries (season, entry, source, weight, standing_rank, standing_gw,
                                     started_gw, past_rank_last)
        VALUES ('2026-27', 1, 'top', 1, 50, 3, 1, 8000),
               ('2026-27', 2, 'band', 4, 90000, 3, 1, 40000),
               ('2026-27', 3, 'top', 1, 900, 3, 1, NULL)
        """
    )
    # Entry 3 is top 10k only after GW2: it must not be in the GW2 deadline cohort.
    con.execute(
        """
        INSERT INTO manager_gw (season, entry, gw, overall_rank) VALUES
            ('2026-27', 1, 1, 5000), ('2026-27', 1, 2, 4000),
            ('2026-27', 2, 1, 8000), ('2026-27', 2, 2, 60000),
            ('2026-27', 3, 1, 400000), ('2026-27', 3, 2, 3000)
        """
    )
    for entry in (1, 2, 3):
        con.execute(
            "INSERT INTO manager_picks (season, entry, gw, element) "
            f"SELECT '2026-27', {entry}, 1, unnest(range(1, 16))"
        )
    con.close()
    return path


def test_the_deadline_cohort_reads_only_the_rank_before_the_deadline(managers):
    con = duckdb.connect()
    store.attach_managers(con, managers)
    members = cohorts.memberships(con, "2026-27", [2, 3])
    deadline = members[members["cohort"] == "deadline"]
    assert set(deadline.loc[deadline["gw"] == 2, "entry"]) == {1, 2}
    assert set(deadline.loc[deadline["gw"] == 3, "entry"]) == {1, 3}
    # Weights come from the crawl: a band manager stands for four.
    assert deadline.set_index(["gw", "entry"]).loc[(2, 2), "weight"] == 4
    prior = members[(members["cohort"] == "prior10k") & (members["gw"] == 2)]
    assert set(prior["entry"]) == {1}
    prior50 = members[(members["cohort"] == "prior50k") & (members["gw"] == 2)]
    assert set(prior50["entry"]) == {1, 2}


def test_flows_weight_managers_and_leave_chip_weeks_out_of_transfers():
    picks = pd.concat([_picks(e, 1, SQUAD) for e in (1, 2, 3)])
    transfers = pd.concat([_transfers(1, [(2, 1, 16)]), _transfers(2, [(2, 1, 16)]),
                           _transfers(3, [(2, 1, 17), (2, 2, 18)])])
    chips = pd.DataFrame({"entry": [3], "gw": [2], "chip": ["wildcard"]})
    squads = cohorts.rebuild_squads(picks, transfers, chips, last_gw=2)
    members = pd.DataFrame({"cohort": "x", "gw": 2, "entry": [1, 2, 3], "weight": [1.0, 3.0, 1.0]})
    flows = cohorts.cohort_flows(members, squads, chips).set_index("element")
    assert flows.loc[16, "bought"] == pytest.approx(1.0)  # both non-chip managers, weight 4 of 4
    assert flows.loc[17, "bought"] == 0.0  # the Wildcard's move is not a transfer here
    assert flows.loc[1, "own_before"] == pytest.approx(1.0)
    assert flows.loc[1, "own_after"] == pytest.approx(0.0)
    assert flows.loc[16, "own_after"] == pytest.approx(4 / 5)
    assert flows.loc[1, "size"] == 5.0 and flows.loc[1, "size_moving"] == 4.0


def test_moves_are_scored_like_for_like():
    values = pd.DataFrame(
        {"gw": [5, 5], "element": [1, 2], "ep_h": [20.0, 26.0], "ep_w": [10.0, 12.0],
         "real_w": [4.0, 15.0], "weeks": [4, 4], "p_full": [0.9, 0.9], "minutes": [90, 90]}
    ).set_index(["gw", "element"])
    moves = pd.DataFrame({"gw": [5], "element_out": [1], "element_in": [2]})
    scored = missed.score_moves(moves, values).iloc[0]
    assert scored["model_h"] == pytest.approx(6.0)
    assert scored["model_w"] == pytest.approx(2.0)
    assert scored["real_w"] == pytest.approx(11.0)


def test_history_parsing_reads_last_season_and_chips():
    payload = {
        "past": [{"season_name": "2024/25", "rank": 120_000}, {"season_name": "2025/26", "rank": 8_000}],
        "chips": [{"event": 3, "name": "wildcard"}],
        "current": [{"event": 1, "overall_rank": 10}, {"event": 3, "overall_rank": 5}],
    }
    summary, rows = crawl.parse_history(7, payload, "2026-27")
    assert crawl.previous_season_name("2026-27") == "2025/26"
    assert summary["past_rank_last"] == 8_000
    assert summary["past_top10k"] == 1 and summary["past_top100k"] == 1
    assert summary["started_gw"] == 1
    assert rows.set_index("gw").loc[3, "chip"] == "wildcard"


def test_transfer_times_parse_with_and_without_fractional_seconds():
    payload = [
        {"event": 2, "element_in": 16, "element_out": 1, "time": "2026-08-20T10:00:00Z"},
        {"event": 3, "element_in": 17, "element_out": 2, "time": "2026-08-27T10:00:00.123456Z"},
    ]
    frame = crawl.parse_transfers(7, payload, "2026-27")
    assert frame["time"].notna().all() and len(frame) == 2


def test_the_signal_test_holds_out_whole_gameweeks_and_finds_a_planted_signal():
    rng = np.random.default_rng(3)
    frames = []
    for gw in range(2, 10):
        n = 300
        ep = rng.uniform(0, 8, n)
        net = rng.normal(0, 0.2, n)
        frames.append(
            pd.DataFrame(
                {
                    "gw": gw, "element": np.arange(n), "ep": ep, "p_full": rng.uniform(0.2, 0.95, n),
                    "elite_net": net, "elite_own": rng.uniform(0, 0.5, n),
                    "crowd_in": rng.uniform(0, 2, n), "crowd_out": rng.uniform(0, 2, n),
                    "crowd_own": rng.uniform(0, 8, n),
                    # Points the projection misses, carried by the cohort's buying.
                    "points": ep + 8 * net + rng.normal(0, 2, n),
                    "hour": rng.integers(0, 2, n),
                }
            )
        )
    rows = pd.concat(frames, ignore_index=True)
    folds = signal.held_out(rows)
    summary = signal.summarise(folds)
    assert summary.loc["calibrated", "folds"] == 8
    assert signal.verdict(summary, "elite", "rmse").startswith("signal")
    assert not signal.verdict(summary, "crowd", "rmse").startswith("signal")


# ------------------------------------------------------------------ the gap to real managers


def test_past_seasons_are_parsed_one_row_each():
    payload = {
        "past": [
            {"season_name": "2023/24", "total_points": 2301, "rank": 250_000},
            {"season_name": "2024/25", "total_points": 2455, "rank": 9_000},
        ]
    }
    frame = crawl.parse_past(7, payload)
    assert list(frame["season_name"]) == ["2023/24", "2024/25"]
    assert frame.set_index("season_name").loc["2024/25", "rank"] == 9_000
    assert crawl.parse_past(7, {"past": []}).empty


def test_the_rank_curve_never_ranks_more_points_worse():
    from fplass.study import gap

    rng = np.random.default_rng(0)
    points = rng.uniform(1800, 2600, 3000)
    ranks = np.exp(20 - (points - 1800) / 60 + rng.normal(0, 0.3, 3000))
    curve = gap.rank_curve(points, ranks)
    assert np.all(np.diff(curve[1]) <= 0)
    rank = gap.implied_rank(curve, 2300)
    assert gap.points_at_rank(curve, rank) == pytest.approx(2300, abs=2)
    assert np.isnan(gap.implied_rank(curve, 5000))
    shares = gap.weighted_percentile_of(np.array([1.0, 2, 3, 4]), np.ones(4), 3)
    assert shares == pytest.approx(0.625)


def test_a_managers_components_add_up_and_a_blank_captain_passes_the_armband(tmp_path):
    from fplass.study import gap

    path = tmp_path / "managers.duckdb"
    managers = store.connect_managers(path)
    managers.register("_gw", pd.DataFrame({
        "season": "2026-27", "entry": 1, "gw": [1, 2], "points": [60, 70],
        "total_points": [56, 126], "overall_rank": [500, 400],
        "event_transfers_cost": [4, 0], "points_on_bench": [5, 8], "chip": [None, "bboost"],
    }))
    managers.execute(
        "INSERT INTO manager_gw (season, entry, gw, points, total_points, overall_rank, "
        "event_transfers_cost, points_on_bench, chip) SELECT * FROM _gw"
    )
    managers.register("_picks", pd.DataFrame({
        "season": "2026-27", "entry": 1, "gw": [1, 1, 2, 2], "element": [10, 11, 10, 11],
        "slot": [1, 2, 1, 2], "multiplier": [2, 1, 2, 1],
        "is_captain": [True, False, True, False], "is_vice_captain": [False, True, False, True],
    }))
    managers.execute("INSERT INTO manager_picks SELECT * FROM _picks")
    managers.close()

    con = duckdb.connect()
    con.register("_scores", pd.DataFrame({
        "season": "2026-27", "element": [10, 11, 10, 11], "gw": [1, 1, 2, 2],
        "total_points": [8, 3, 0, 6], "minutes": [90, 90, 0, 90],
    }))
    con.execute("CREATE TABLE player_gw AS SELECT * FROM _scores")
    store.attach_managers(con, path)
    row = gap.manager_components(con, "2026-27", 2).iloc[0]
    assert row["captain"] == 8 + 6  # the vice's six once the captain did not play
    assert row["bench"] == 5  # nothing was left on the bench under the Bench Boost
    assert row["total"] == row["squad"] + row["captain"] - row["hits"] == 126


def test_the_season_table_weighs_cohorts_and_places_the_model_in_them():
    from fplass.study import gap

    managers = pd.DataFrame({
        "entry": [1, 2, 3], "total": [500.0, 520.0, 560.0], "rank": [9000, 6000, 2000],
        "gross": [508.0, 520.0, 568.0], "hits": [8.0, 0.0, 8.0], "captain": [60.0, 70.0, 80.0],
        "bench": [30.0, 25.0, 20.0],
    })
    managers["squad"] = managers["gross"] - managers["captain"]
    members = pd.DataFrame({"cohort": "prior10k", "entry": [1, 2, 3], "weight": [1.0, 1.0, 2.0]})
    paper = {"total": 530.0, "gross": 534.0, "hits": 4.0, "captain": 64.0, "bench": 22.0,
             "squad": 470.0}
    curve = gap.rank_curve(managers["total"].to_numpy(float), managers["rank"].to_numpy(float))
    table = gap.season_table(paper, managers, members, curve).set_index("who")
    cohort = table.loc["last season top 10k"]
    assert cohort["total"] == pytest.approx((500 + 520 + 2 * 560) / 4)
    assert cohort["paper_percentile"] == pytest.approx(0.5)  # beats weights 1 + 1 of 4
    assert cohort["total"] == pytest.approx(cohort["squad"] + cohort["captain"] - cohort["hits"])


def test_a_cohort_captain_split_needs_half_its_managers_picks():
    from fplass.study import gap

    managers = pd.DataFrame({
        "entry": [1, 2, 3], "total": [500.0, 520.0, 560.0], "rank": [9000, 6000, 2000],
        "gross": [500.0, 520.0, 560.0], "hits": 0.0, "captain": [60.0, None, None],
        "bench": 20.0,
    })
    managers["squad"] = managers["gross"] - managers["captain"]
    members = pd.DataFrame({"cohort": "prior10k", "entry": [1, 2, 3], "weight": 1.0})
    paper = {"total": 530.0, "gross": 530.0, "hits": 0.0, "captain": 64.0, "bench": 22.0,
             "squad": 466.0}
    curve = gap.rank_curve(managers["total"].to_numpy(float), managers["rank"].to_numpy(float))
    cohort = gap.season_table(paper, managers, members, curve).set_index("who").loc[
        "last season top 10k"
    ]
    assert cohort["with_captain"] == 1
    assert np.isnan(cohort["captain"]) and np.isnan(cohort["squad"])
    assert cohort["total"] == pytest.approx((500 + 520 + 560) / 3)


def test_ownership_calibration_splits_by_band_and_flag():
    from fplass.study import signal

    rows = pd.DataFrame({
        "gw": [2, 2, 2, 3, 3, 3],
        "element": [1, 2, 3, 1, 2, 3],
        "ep": [4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
        "p_full": [0.9, 0.9, 0.9, 0.9, 0.9, 0.3],
        "elite_after": [0.6, 0.0, 0.03, 0.6, 0.0, 0.03],
        "points": [8.0, 2.0, 4.0, 6.0, 4.0, 9.0],
        "hour": [1, 1, 1, 1, 0, 0],
    })
    flags = pd.DataFrame({"gw": [2, 2, 2, 3, 3], "element": [1, 2, 3, 1, 2],
                          "flagged": [False, False, True, False, False]})
    table, weekly = signal.ownership_calibration(rows, flags)
    by = table.set_index(["status", "band"])
    assert by.loc[("fit", "20% or more"), "ratio"] == pytest.approx(14 / 8)
    assert by.loc[("fit", "none"), "ratio"] == pytest.approx(6 / 8)
    assert by.loc[("flagged", "under 5%"), "rows"] == 1  # element 3 in GW3 is not a likely starter
    assert list(weekly.index) == [2, 3]
    assert weekly.loc[2, "20% or more"] == pytest.approx(2.0)
    assert any("weekly ratio" in line for line in signal.ownership_text(table, weekly))


# ------------------------------------------------------------------------------ personas

from fplass.study import persona  # noqa: E402


def test_past_season_names_are_the_six_before():
    assert persona.past_season_names("2026-27") == [
        "2020/21", "2021/22", "2022/23", "2023/24", "2024/25", "2025/26"
    ]


def test_the_elite_pool_is_chosen_on_past_seasons_only(tmp_path):
    path = tmp_path / "managers.duckdb"
    con = store.connect_managers(path)
    con.execute(
        "INSERT INTO manager_entries (season, entry, source, weight) VALUES "
        "('2026-27', 1, 'top', 1), ('2026-27', 2, 'band', 4), ('2026-27', 3, 'top', 1), "
        "('2026-27', 4, 'league', 1)"
    )
    names = persona.past_season_names("2026-27")
    rows = []
    for entry, ranks in {
        1: [5_000, 20_000, 40_000, 9_000, 300_000, 900_000],  # four inside 50k
        2: [60_000] * 2 + [30_000] * 4,  # four inside 50k, none inside 10k
        3: [5_000] * 3 + [80_000] * 3,  # three: out, however good
        4: [1_000] * 6,  # not ranked by the crawl: a league member
    }.items():
        rows += [(entry, n, 2_300, r) for n, r in zip(names, ranks, strict=True)]
    # An older season does not count toward the six.
    rows.append((3, "2019/20", 2_500, 100))
    con.executemany("INSERT INTO manager_past VALUES (?, ?, ?, ?)", rows)
    con.close()
    reader = duckdb.connect()
    store.attach_managers(reader, path)
    pool = persona.elite_pool(reader, "2026-27")
    assert set(pool["entry"]) == {1, 2}
    assert pool.set_index("entry").loc[2, "weight"] == 4
    assert pool.set_index("entry").loc[1, "top10k"] == 2


def _planted_sets(beta, n_sets=600, size=30, seed=3, entries=None, gws=None):
    rng = np.random.default_rng(seed)
    rows, frames = [], []
    for i in range(n_sets):
        gw = int(gws[i]) if gws is not None else 1 + i % 10
        elements = list(range(i * size, (i + 1) * size))
        X = rng.normal(size=(size, len(beta)))
        u = X @ np.asarray(beta)
        p = np.exp(u - u.max())
        p /= p.sum()
        chosen = elements[int(rng.choice(size, p=p))]
        entry = int(entries[i]) if entries is not None else i % 40
        rows.append((entry, gw, elements, chosen))
        frames.append(pd.DataFrame(X, columns=[f"f{j}" for j in range(len(beta))],
                                   index=pd.MultiIndex.from_product([[gw], elements])))
    features = pd.concat(frames)
    return persona.ChoiceSets.build(rows, features, tuple(features.columns))


def test_the_logit_recovers_planted_weights_and_its_probabilities_sum_to_one():
    sets = _planted_sets([1.5, -0.8, 0.0])
    logit = persona.fit_logit(sets, mu=np.zeros(3), sd=np.ones(3), lam=0.01)
    assert logit.beta == pytest.approx([1.5, -0.8, 0.0], abs=0.2)
    p = logit.probabilities(sets)
    assert np.add.reduceat(p, sets.starts) == pytest.approx(np.ones(len(sets)))
    scores = persona.score_sets(p, sets)
    assert scores["rank"].between(0, 29).all()
    # Better than a uniform guess, by a margin a planted signal this strong must clear.
    assert scores["nats"].mean() > 0.3


def test_a_subset_keeps_each_set_whole():
    sets = _planted_sets([1.0, 0.5], n_sets=50, size=7)
    half = sets.subset(sets.gw <= 5)
    assert len(half) == int((sets.gw <= 5).sum())
    assert half.sizes.sum() == len(half.elements) == len(half.X)
    # The chosen row still points at the chosen element (a set is known by its first element).
    original = dict(zip(sets.elements[sets.starts], sets.elements[sets.chosen], strict=True))
    for first, chosen in zip(half.elements[half.starts], half.elements[half.chosen], strict=True):
        assert original[first] == chosen


def test_a_strong_shrink_makes_the_personal_fit_the_pools():
    sets = _planted_sets([1.0, -0.5], n_sets=400, size=10, gws=np.arange(400) // 40 + 1)
    table = persona.individual_style(sets, lams=(1e6,), min_moves=5, min_weeks=3, max_managers=10)
    assert table.loc[0, "difference"] == pytest.approx(0.0, abs=1e-3)


def test_two_planted_styles_beat_one_and_one_style_does_not_split():
    entries = np.repeat(np.arange(60), 20)
    gws = np.tile(np.arange(1, 21), 60)
    styles = np.where(entries < 30, 0, 1)
    a = _planted_sets([2.0, 0.0], n_sets=1200, size=12, seed=5, entries=entries, gws=gws)
    b = _planted_sets([0.0, 2.0], n_sets=1200, size=12, seed=6, entries=entries, gws=gws)
    mixed = persona.ChoiceSets.concat([a.subset(styles == 0), b.subset(styles == 1)])
    table = persona.several_styles(mixed, (1, 2)).set_index("styles")
    assert table.loc[2, "vs_one"] > 2 * table.loc[2, "se"] > 0
    same = persona.ChoiceSets.concat([a.subset(styles == 0), a.subset(styles == 1)])
    table = persona.several_styles(same, (1, 2)).set_index("styles")
    assert table.loc[2, "vs_one"] < 2 * table.loc[2, "se"] + 1e-6


def test_predictions_keep_the_last_before_each_deadline_and_score_once_it_passes(tmp_path):
    path = tmp_path / "log.csv"
    first = pd.DataFrame([
        {"entry": 7, "gw": 5, "sell": 1, "p_sell": 0.5, "buy": 20, "p_buy": 0.6, "buy_rank": 0, "model_pick": 20},
        {"entry": 7, "gw": 5, "sell": 1, "p_sell": 0.5, "buy": 21, "p_buy": 0.2, "buy_rank": 1, "model_pick": 20},
        {"entry": 7, "gw": 5, "sell": 2, "p_sell": 0.3, "buy": 22, "p_buy": 0.7, "buy_rank": 0, "model_pick": 23},
    ])
    persona.log_predictions(first, path, pd.Timestamp("2026-09-01T10:00Z"))
    later = first.assign(p_sell=first["p_sell"] / 2)
    logged = persona.log_predictions(later, path, pd.Timestamp("2026-09-01T12:00Z"))
    assert len(logged) == 3 and logged["made_at"].nunique() == 1

    moves = pd.DataFrame({"entry": [7, 7], "gw": [5, 6], "element_out": [2, 3], "element_in": [22, 30]})
    chips = pd.DataFrame({"entry": [7], "gw": [6], "chip": ["wildcard"]})
    habits = pd.DataFrame({"entry": [7, 7], "gw": [5, 6]})
    sixth = first.assign(gw=6)
    record = persona.score_predictions(pd.concat([logged, sixth]), moves, chips, habits).set_index("gw")
    # GW5: sold the second-listed player, bought the one named first for him.
    assert record.loc[5, "sale_first"] == 0 and record.loc[5, "sale_listed"] == 1
    assert record.loc[5, "buy_first"] == 1
    # GW6 was a Wildcard: not scored.
    assert pd.isna(record.loc[6, "sale_first"])


def test_named_managers_are_studied_whatever_their_source(tmp_path):
    path = tmp_path / "managers.duckdb"
    con = store.connect_managers(path)
    con.execute(
        "INSERT INTO manager_entries (season, entry, source, weight, past_rank_last) VALUES "
        "('2026-27', 1, 'band', 4, 900000), ('2026-27', 2, 'band', 4, 900000)"
    )
    con.execute("INSERT INTO manager_named (entry, label) VALUES (2, 'someone')")
    members = crawl.decision_members(con, crawl.CrawlConfig())
    assert members == [2]
    assert crawl.named_entries(con) == {2}
    con.close()
