"""Tests for the paper manager: the game's rules, applied the way the game applies them.

A replay that scores a squad wrongly is worse than none, because it would attribute the error
to the policy. So the substitution, captaincy and free-transfer rules are pinned on hand-worked
cases before any season is played.
"""

from __future__ import annotations

import pytest

from fplass.backtest import manager
from fplass.optimise import milp

# A squad: goalkeepers 1-2, defenders 3-7, midfielders 8-12, forwards 13-15.
POSITIONS = {
    **{e: "GKP" for e in (1, 2)},
    **{e: "DEF" for e in (3, 4, 5, 6, 7)},
    **{e: "MID" for e in (8, 9, 10, 11, 12)},
    **{e: "FWD" for e in (13, 14, 15)},
}
LINEUP = [1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15]  # 3-4-3
BENCH = [2, 6, 12, 7]  # keeper, then a defender, a midfielder, a defender


def _played(*absent: int) -> dict[int, bool]:
    return {e: e not in absent for e in POSITIONS}


def test_a_missing_defender_is_replaced_by_the_first_substitute():
    eleven, made = manager.auto_substitute(LINEUP, BENCH, POSITIONS, _played(4))
    assert made == 1
    assert 4 not in eleven and 6 in eleven


def test_a_substitute_who_would_break_the_formation_is_skipped():
    """3-4-3 losing a defender cannot take a midfielder: two defenders is illegal."""
    bench = [2, 12, 6, 7]  # midfielder first
    eleven, made = manager.auto_substitute(LINEUP, bench, POSITIONS, _played(4))
    assert made == 1
    assert 12 not in eleven and 6 in eleven


def test_a_forward_can_be_replaced_by_a_defender_when_the_formation_allows():
    """Losing a forward from 3-4-3, the first bench defender comes on for a legal 4-4-2."""
    eleven, made = manager.auto_substitute(LINEUP, BENCH, POSITIONS, _played(13))
    assert made == 1 and 6 in eleven and 13 not in eleven


def test_goalkeepers_only_swap_with_goalkeepers():
    eleven, made = manager.auto_substitute(LINEUP, BENCH, POSITIONS, _played(1))
    assert made == 1 and 2 in eleven and 1 not in eleven
    # Bench keeper absent too: no outfielder may replace a goalkeeper.
    eleven, made = manager.auto_substitute(LINEUP, BENCH, POSITIONS, _played(1, 2))
    assert made == 0 and 1 in eleven


def test_substitutes_who_did_not_play_are_passed_over():
    eleven, made = manager.auto_substitute(LINEUP, BENCH, POSITIONS, _played(4, 6))
    assert made == 1 and 7 in eleven and 6 not in eleven


def test_captaincy_passes_to_the_vice_when_the_captain_does_not_play():
    points = {e: 2 for e in POSITIONS}
    points[13] = 10
    points[8] = 6
    minutes = {e: 90 for e in POSITIONS}
    total, extra, benched, subs, came_on = manager.score_gameweek(
        LINEUP, BENCH, 13, 8, None, POSITIONS, points, minutes
    )
    assert extra == 10 and total == sum(points[e] for e in LINEUP) + 10 and subs == 0
    assert benched == sum(points[e] for e in BENCH) and came_on == 0

    minutes[13] = 0
    points[13] = 0
    total, extra, benched, subs, came_on = manager.score_gameweek(
        LINEUP, BENCH, 13, 8, None, POSITIONS, points, minutes
    )
    assert extra == 6, "the vice-captain is doubled instead"
    assert subs == 1, "and the absent captain is substituted"
    assert came_on == 2, "the substitute's points are counted"

    minutes[8] = 0
    points[8] = 0
    _, extra, _, _, _ = manager.score_gameweek(LINEUP, BENCH, 13, 8, None, POSITIONS, points, minutes)
    assert extra == 0, "nobody is doubled when both are absent"


def test_triple_captain_and_bench_boost():
    points = {e: 1 for e in POSITIONS}
    points[13] = 8
    minutes = {e: 90 for e in POSITIONS}
    total, extra, _, _, _ = manager.score_gameweek(
        LINEUP, BENCH, 13, 8, "3xc", POSITIONS, points, minutes
    )
    assert extra == 16
    minutes[4] = 0
    total, _, benched, subs, _ = manager.score_gameweek(
        LINEUP, BENCH, 13, 8, "bboost", POSITIONS, points, minutes
    )
    assert subs == 0 and benched == 0 and total == sum(points.values()) + 8


def test_free_transfer_arithmetic():
    assert manager.next_free_transfers(1, 0, None) == (2, 0)
    assert manager.next_free_transfers(5, 0, None) == (5, 0), "five is the cap"
    assert manager.next_free_transfers(2, 3, None) == (1, 1)
    assert manager.next_free_transfers(1, 4, None) == (1, 3)
    # A Wildcard or Free Hit keeps the balance but does not grow it (FPL's account agrees; see
    # advise._free_transfers).
    assert manager.next_free_transfers(2, 8, "wildcard") == (2, 0)
    assert manager.next_free_transfers(1, 0, "freehit") == (1, 0)
    assert manager.next_free_transfers(15, 15, None) == (1, 0), "the opening build"


def test_past_seasons_have_their_own_transfer_economy():
    from fplass.backtest import rules

    old = rules.season_transfers("2018-19")
    assert manager.next_free_transfers(2, 0, None, old) == (2, 0), "two was the cap"
    assert manager.next_free_transfers(2, 9, "wildcard", old) == (1, 0), "saved ones were lost"
    world_cup = rules.season_transfers("2022-23")
    assert manager.next_free_transfers(1, 6, None, world_cup, 17) == (1, 0), "free, no hits"
    assert manager.next_free_transfers(1, 6, None, world_cup, 18) == (1, 5)
    afcon = rules.season_transfers("2025-26")
    assert afcon.available(16, 2) == 5 and afcon.available(17, 2) == 2


def test_past_seasons_have_their_own_chips():
    from fplass.backtest import rules

    one_set = rules.season_windows("2023-24", 38)
    assert one_set.windows["3xc"] == [(1, 38)]
    assert one_set.windows["wildcard"] == [(2, 20), (21, 38)]
    covid = rules.season_windows("2019-20", 47)
    assert covid.legal("bboost", 45) == [0], "the restart is numbered 39-47"
    assert rules.season_windows("2022-23", 38).legal("wildcard", 17) == []
    assert len(rules.season_windows("2021-22", 38).legal("freehit", 25)) == 2
    two_sets = rules.season_windows("2025-26", 38)
    assert two_sets.legal("3xc", 19) == [0] and two_sets.legal("3xc", 20) == [1]
    stretched = rules.stretch(milp.ChipWindows(windows={"bboost": [(1, 19), (20, 38)]}), 47)
    assert stretched.windows["bboost"] == [(1, 19), (20, 47)]


def test_a_free_hit_week_leaves_the_permanent_squad_alone():
    """The solver once churned the real squad for free while the free-hit squad played."""
    import numpy as np
    import pandas as pd

    from fplass.optimise.milp import ChipWindows, SquadState, solve

    rows = []
    element = 1
    rng = np.random.default_rng(3)
    for club in range(1, 9):
        for position, count in (("GKP", 2), ("DEF", 3), ("MID", 3), ("FWD", 2)):
            for _ in range(count):
                rows.append(
                    {"element": element, "position": position, "team_id": club,
                     "price": int(rng.integers(40, 90)), "web_name": f"p{element}"}
                )
                element += 1
    universe = pd.DataFrame(rows)
    gameweeks = [2, 3, 4]
    base = universe.set_index("element")["price"] / 20.0
    points = pd.DataFrame({gw: base for gw in gameweeks}, index=base.index)
    windows = ChipWindows(
        windows={"wildcard": [(2, 19)], "freehit": [(2, 19)], "bboost": [(1, 19)], "3xc": [(1, 19)]}
    )
    opening = solve(points, universe, SquadState(players={}, bank=1000, free_transfers=15),
                    windows, gameweeks=gameweeks, allow_chips=False, time_limit=30)
    squad = opening.squads[2]
    price = universe.set_index("element")["price"]
    held = SquadState(players={e: int(price.loc[e]) for e in squad},
                      bank=1000 - int(price.loc[squad].sum()), free_transfers=1)
    # Outsiders are worth a fortune in the free-hit week only, and a little afterwards — the
    # temptation is to keep them for free.
    boosted = points.copy()
    outsiders = universe[~universe["element"].isin(squad)]["element"].tolist()
    boosted.loc[outsiders, 2] += 30.0
    boosted.loc[outsiders, [3, 4]] += 2.0
    plan = solve(boosted, universe, held, windows, gameweeks=gameweeks,
                 chip_schedule={2: "freehit"}, time_limit=30)
    assert plan.chips.get(2) == "freehit"
    assert plan.transfers_in.get(2, []) == [] and plan.transfers_out.get(2, []) == []
    assert plan.hits.get(2, 0) == 0


def test_bench_order_puts_the_keeper_first_then_by_expectation():
    import pandas as pd

    squad = list(POSITIONS)
    expected = pd.Series({e: float(e) for e in POSITIONS})
    order = manager.bench_order(squad, LINEUP, expected, POSITIONS)
    assert order[0] == 2
    assert order[1:] == [12, 7, 6]


@pytest.mark.slow
def test_two_gameweeks_of_a_real_season_replay(con):
    """An end-to-end pass over the opening two deadlines of a panelled season."""
    seasons = [r[0] for r in con.execute(
        "SELECT DISTINCT season FROM projection_panel ORDER BY season DESC").fetchall()]
    source = None
    if not seasons:
        candidates = sorted(manager.PANEL.glob("*.parquet"))
        if not candidates:
            pytest.skip("no panel rows or parquet files to replay")
        source = candidates[-1]
        seasons = [source.stem]
    replay = manager.replay_season(
        con,
        seasons[0],
        policy="hold",
        config=manager.PolicyConfig(solver_time_limit=10),
        max_gameweek=2,
        source=source,
    )
    assert len(replay.records) == 2
    first = replay.records[0]
    assert len(first.transfers_in) == milp.SQUAD_SIZE and first.hits == 0
    assert first.free_transfers == milp.SQUAD_SIZE and replay.records[1].free_transfers == 1
    assert replay.records[1].transfers_in == []
    assert first.bank >= 0 and first.squad_value <= manager.STARTING_BANK + 50
    assert replay.total == sum(r.points for r in replay.records)


def test_policy_config_parses_and_splits_the_horizon():
    import pandas as pd

    config = manager.PolicyConfig.parse("bench_weight=0.3,terminal_beta=0.5,floor:3xc=8,horizon=2")
    assert config.bench_weight == 0.3 and config.terminal_beta == 0.5 and config.horizon == 2
    assert config.chip_floors["3xc"] == 8.0 and config.chip_floors["bboost"] == 12.0
    assert "terminal_beta=0.5" in config.tag() and "3xc8" in config.tag()
    # The chip rule is always named when it is the continuation rule, default or not, so a
    # run's files never get confused with the flat-floor baseline's.
    assert manager.PolicyConfig.parse(None).tag() == "chips=continuation"
    assert manager.PolicyConfig.parse("chip_rule=floors").tag() == "default"

    expected = pd.DataFrame({gw: [float(gw)] * 2 for gw in range(5, 12)}, index=[1, 2])
    inside, terminal = manager.split_horizon(expected, config)
    assert list(inside.columns) == [5, 6]
    assert terminal.loc[1] == 0.5 * (7 + 8 + 9 + 10), "four weeks beyond the horizon, halved"
    inside, terminal = manager.split_horizon(expected, manager.PolicyConfig())
    assert list(inside.columns) == [5, 6, 7, 8, 9, 10, 11] and terminal is None


def test_a_banked_transfer_decay_prices_each_held_transfer_in_turn():
    config = manager.PolicyConfig.parse("banked_transfer_decay=0.5")
    assert config.banked_transfer_schedule() == pytest.approx((3.0, 1.5, 0.75, 0.375, 0.1875))
    assert config.solve_options()["banked_transfer_values"] == config.banked_transfer_schedule()
    assert "banked_transfer_decay=0.5" in config.tag()
    # The default prices each further transfer at 0.75 of the one before.
    assert manager.PolicyConfig().banked_transfer_schedule() == pytest.approx(
        (3.0, 2.25, 1.6875, 1.265625, 0.94921875)
    )
    # 1.0 is the flat price: no schedule, and its run files say so in their name.
    flat = manager.PolicyConfig.parse("banked_transfer_decay=1.0")
    assert flat.banked_transfer_schedule() is None
    assert flat.solve_options()["banked_transfer_values"] is None
    assert "banked_transfer_decay=1.0" in flat.tag()


def test_the_plan_prices_a_hit_at_eight_by_default():
    assert manager.PolicyConfig().solve_options()["hit_cost"] == 8.0
    game = manager.PolicyConfig.parse("hit_price=4")
    assert game.solve_options()["hit_cost"] == 4.0
    assert "hit_price=4.0" in game.tag() and "hit_price" not in manager.PolicyConfig().tag()


def test_two_plays_of_a_chip_with_overlapping_windows_use_both_instances():
    """2021-22 gave a second Free Hit from GW20 on top of the season's first (GW2-38)."""
    import pandas as pd

    from fplass.backtest import rules

    windows = rules.season_windows("2021-22", 38)
    players = pd.DataFrame({
        "element": range(1, 21),
        "position": ["GKP"] * 2 + ["DEF"] * 6 + ["MID"] * 7 + ["FWD"] * 5,
        "team_id": [i % 10 + 1 for i in range(20)],
        "price": [45] * 20,
    })
    expected = pd.DataFrame(
        {gw: [float(e % 7) for e in players["element"]] for gw in (30, 31)},
        index=players["element"],
    )
    squad = {e: 45 for e in [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 16, 17, 18]}
    state = milp.SquadState(players=squad, bank=0, free_transfers=1)
    plan = milp.solve(
        expected, players, state, windows, chip_schedule={30: "freehit", 31: "freehit"},
        time_limit=30,
    )
    assert plan.status in {"Optimal", "Not Solved"}
    assert plan.chips == {30: "freehit", 31: "freehit"}
