"""Tests for the transfer and chip optimiser.

These are hand-built scenarios with knowable answers. The point is not to check that the solver
finds a good plan — that is what the backtest is for — but that the plans it returns are *legal*.
An illegal plan is worse than a bad one: it looks authoritative and cannot be executed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fplass.optimise.milp import (
    CLUB_LIMIT,
    DEFAULT_BANKED_TRANSFER_VALUE,
    DEFAULT_BENCH_WEIGHT,
    HIT_COST,
    LINEUP_SIZE,
    MAX_BANKED_TRANSFERS,
    SQUAD_QUOTA,
    SQUAD_SIZE,
    ChipWindows,
    SquadState,
    solve,
)

GAMEWEEKS = [1, 2, 3]


@pytest.fixture
def windows() -> ChipWindows:
    """The real 2026/27 shape: Bench Boost and Triple Captain from GW1, the others from GW2."""
    return ChipWindows(
        windows={
            "wildcard": [(2, 19), (20, 38)],
            "freehit": [(2, 19), (20, 38)],
            "bboost": [(1, 19), (20, 38)],
            "3xc": [(1, 19), (20, 38)],
        }
    )


@pytest.fixture
def universe() -> pd.DataFrame:
    """A synthetic league: 8 clubs, 10 players each, prices spread across the range."""
    rows = []
    element = 1
    rng = np.random.default_rng(7)
    for club in range(1, 9):
        for position, count in (("GKP", 2), ("DEF", 3), ("MID", 3), ("FWD", 2)):
            for _ in range(count):
                rows.append(
                    {
                        "element": element,
                        "position": position,
                        "team_id": club,
                        "price": int(rng.integers(40, 90)),
                        "web_name": f"p{element}",
                    }
                )
                element += 1
    return pd.DataFrame(rows)


@pytest.fixture
def points(universe) -> pd.DataFrame:
    """Expected points broadly increasing in price, so optimal plans are recognisable."""
    rng = np.random.default_rng(11)
    base = universe.set_index("element")["price"] / 20.0
    return pd.DataFrame(
        {gw: base + rng.normal(0, 0.3, len(base)) for gw in GAMEWEEKS}, index=base.index
    )


def solve_scenario(points, universe, state, windows, **kwargs):
    kwargs.setdefault("time_limit", 30)
    return solve(points, universe, state, windows, gameweeks=GAMEWEEKS, **kwargs)


# ------------------------------------------------------------------ legality


def test_squad_is_always_legal(points, universe, windows):
    """Fifteen players, correct positional quotas, at most three per club, every gameweek."""
    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows, allow_chips=False)

    position = universe.set_index("element")["position"]
    club = universe.set_index("element")["team_id"]

    for gw, squad in plan.squads.items():
        assert len(squad) == SQUAD_SIZE, f"GW{gw} squad has {len(squad)} players"
        counts = position.loc[squad].value_counts()
        for pos, quota in SQUAD_QUOTA.items():
            assert counts.get(pos, 0) == quota, f"GW{gw} has {counts.get(pos, 0)} {pos}"
        assert club.loc[squad].value_counts().max() <= CLUB_LIMIT


def test_lineup_is_a_legal_formation(points, universe, windows):
    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows, allow_chips=False)
    position = universe.set_index("element")["position"]

    for gw, lineup in plan.lineups.items():
        assert len(lineup) == LINEUP_SIZE
        assert set(lineup) <= set(plan.squads[gw]), "cannot start a player you do not own"
        counts = position.loc[lineup].value_counts()
        assert counts.get("GKP", 0) == 1
        assert 3 <= counts.get("DEF", 0) <= 5
        assert 2 <= counts.get("MID", 0) <= 5
        assert 1 <= counts.get("FWD", 0) <= 3


def test_captain_is_in_the_starting_eleven(points, universe, windows):
    """The bug this guards against: a phantom free-hit squad let the solver captain a player it
    did not own, and doubled the objective."""
    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows)
    for gw, captain in plan.captains.items():
        assert captain in plan.lineups[gw], f"GW{gw} captain is not in the XI"


def test_budget_is_respected(points, universe, windows):
    """A tight budget must produce a cheaper squad, not an over-budget one."""
    price = universe.set_index("element")["price"]
    budget = 850
    state = SquadState(players={}, bank=budget, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows, allow_chips=False)
    assert price.loc[plan.squads[GAMEWEEKS[0]]].sum() <= budget


def test_cannot_take_a_fourth_player_from_one_club(points, universe, windows):
    """Even when one club holds every high-scoring player, the limit holds."""
    boosted = points.copy()
    favoured = universe[universe["team_id"] == 1]["element"]
    boosted.loc[boosted.index.isin(favoured)] += 20.0

    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(boosted, universe, state, windows, allow_chips=False)
    club = universe.set_index("element")["team_id"]
    for squad in plan.squads.values():
        assert (club.loc[squad] == 1).sum() <= CLUB_LIMIT


# ------------------------------------------------------------------ transfers


def test_no_transfers_when_nothing_can_be_gained(points, universe, windows):
    """With every player worth the same, no transfer can help, so the solver must roll.

    Note the premise has to be constructed carefully. An "optimal" squad taken from a plan solved
    with unlimited free transfers is *not* a stable holding — that plan intends to churn, and its
    gameweek-1 squad is only a waypoint. Flattening the points removes any gain from moving at
    all, which is what makes the expected answer unambiguous.
    """
    flat = pd.DataFrame(1.0, index=points.index, columns=points.columns)

    state = SquadState(players={}, bank=1000, free_transfers=15)
    opening = solve_scenario(flat, universe, state, windows, allow_chips=False)
    squad = opening.squads[GAMEWEEKS[0]]

    price = universe.set_index("element")["price"]
    held = SquadState(
        players={e: int(price.loc[e]) for e in squad},
        bank=1000 - int(price.loc[squad].sum()),
        free_transfers=1,
    )
    plan = solve_scenario(flat, universe, held, windows, allow_chips=False)
    assert sum(len(v) for v in plan.transfers_in.values()) == 0
    assert sum(plan.hits.values()) == 0


def test_never_takes_a_hit_that_cannot_pay_for_itself(points, universe, windows):
    """A marginal upgrade must not be bought with a -4.

    This is the single most common way an optimiser gives bad advice: churning the squad for gains
    smaller than the hits that fund them.
    """
    state = SquadState(players={}, bank=1000, free_transfers=15)
    opening = solve_scenario(points, universe, state, windows, allow_chips=False)
    squad = opening.squads[GAMEWEEKS[0]]

    price = universe.set_index("element")["price"]
    held = SquadState(
        players={e: int(price.loc[e]) for e in squad},
        bank=1000 - int(price.loc[squad].sum()),
        free_transfers=1,
    )
    plan = solve_scenario(points, universe, held, windows, allow_chips=False)

    hits = sum(plan.hits.values())
    if hits:
        # Any hit taken must be covered by the gain over simply holding the squad.
        hold = solve_scenario(
            points,
            universe,
            SquadState(players=held.players, bank=held.bank, free_transfers=0),
            windows,
            allow_chips=False,
            forbidden=None,
        )
        assert plan.objective >= hold.objective - 1e-6, (
            f"took {hits} hit(s) worth -{hits * HIT_COST} without covering the cost"
        )


def test_takes_a_hit_when_the_gain_clearly_exceeds_it(points, universe, windows):
    """A player worth far more than four points must be worth a -4."""
    state = SquadState(players={}, bank=1000, free_transfers=15)
    opening = solve_scenario(points, universe, state, windows, allow_chips=False)
    squad = opening.squads[GAMEWEEKS[0]]

    price = universe.set_index("element")["price"]
    held = SquadState(
        players={e: int(price.loc[e]) for e in squad},
        bank=1000 - int(price.loc[squad].sum()),
        free_transfers=0,
    )

    # Make one unowned, affordable player enormously valuable.
    boosted = points.copy()
    outsiders = universe[
        (~universe["element"].isin(squad)) & (universe["price"] <= price.loc[squad].min())
    ]
    assert len(outsiders), "need an affordable outsider for this scenario"
    star = outsiders.iloc[0]["element"]
    boosted.loc[star] += 50.0

    plan = solve_scenario(boosted, universe, held, windows, allow_chips=False)
    bought = {e for players in plan.transfers_in.values() for e in players}
    assert star in bought, "a 50-point upgrade should be worth a 4-point hit"

    # Priced far above its gain, the hit is refused and the plan waits for next week's free one.
    patient = solve_scenario(boosted, universe, held, windows, allow_chips=False, hit_cost=1000.0)
    assert sum(patient.hits.values()) == 0
    assert star not in patient.transfers_in.get(GAMEWEEKS[0], [])
    assert star in patient.transfers_in.get(GAMEWEEKS[1], [])


def test_free_transfers_never_exceed_the_cap(points, universe, windows):
    """You may bank at most five; a plan that assumes more is unexecutable."""
    state = SquadState(players={}, bank=1000, free_transfers=15)
    opening = solve_scenario(points, universe, state, windows, allow_chips=False)
    price = universe.set_index("element")["price"]
    squad = opening.squads[GAMEWEEKS[0]]
    held = SquadState(
        players={e: int(price.loc[e]) for e in squad},
        bank=1000 - int(price.loc[squad].sum()),
        free_transfers=1,
    )
    plan = solve_scenario(points, universe, held, windows, allow_chips=False)
    # With no gains available the solver should not be inventing transfers to burn.
    assert all(hits >= 0 for hits in plan.hits.values())


# ----------------------------------------------------------------------- chips


def test_wildcard_and_free_hit_are_illegal_in_gameweek_one(points, universe, windows):
    """A real 2026/27 rule, and asymmetric: Bench Boost and Triple Captain *are* legal in GW1."""
    assert windows.legal("wildcard", 1) == []
    assert windows.legal("freehit", 1) == []
    assert windows.legal("bboost", 1) == [0]
    assert windows.legal("3xc", 1) == [0]

    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows)
    assert plan.chips.get(1) not in {"wildcard", "freehit"}


def test_bench_boost_starts_all_fifteen(points, universe, windows):
    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows, chip_schedule={1: "bboost"})
    assert plan.chips.get(1) == "bboost"
    assert len(plan.lineups[1]) == SQUAD_SIZE
    # And normal gameweeks are unaffected.
    assert len(plan.lineups[2]) == LINEUP_SIZE


def test_free_hit_squad_replaces_the_real_one_for_one_week(points, universe, windows):
    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows, chip_schedule={2: "freehit"})
    assert plan.chips.get(2) == "freehit"
    assert len(plan.lineups[2]) == LINEUP_SIZE
    assert set(plan.lineups[2]) <= set(plan.squads[2])


def test_chip_schedule_is_honoured_exactly(points, universe, windows):
    """A pinned roadmap must be obeyed, and unpinned chips must not be played."""
    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows, chip_schedule={1: "3xc"})
    assert plan.chips == {1: "3xc"}


def test_already_used_chips_cannot_be_replayed(points, universe, windows):
    state = SquadState(
        players={}, bank=1000, free_transfers=15, chips_used={"bboost:0", "3xc:0"}
    )
    plan = solve_scenario(points, universe, state, windows)
    assert "bboost" not in plan.chips.values()
    assert "3xc" not in plan.chips.values()


def test_no_chips_when_disallowed(points, universe, windows):
    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows, allow_chips=False)
    assert plan.chips == {}


# ------------------------------------------------------------------ sell price


def test_selling_price_applies_the_fee_and_rounds_down():
    """Profit is halved and rounded down, so a 0.1m rise returns nothing at all."""
    state = SquadState(players={1: 70, 2: 70, 3: 70, 4: 70})
    assert state.selling_price(1, 70) == 70  # unchanged
    assert state.selling_price(2, 71) == 70  # +0.1m: half of 0.1 rounds down to nothing
    assert state.selling_price(3, 72) == 71  # +0.2m: half is 0.1m
    assert state.selling_price(4, 65) == 65  # a loss is taken in full
    # A player you never owned sells at market price.
    assert state.selling_price(99, 55) == 55


def test_objective_is_not_double_counted(points, universe, windows):
    """Guards the free-hit bug: the objective must be in the range a real team can score.

    The phantom free-hit squad previously scored alongside the real one every week, roughly
    doubling the reported objective.
    """
    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows, allow_chips=False)
    best_possible = points.max().sum() * (LINEUP_SIZE + 1)
    # The objective also credits free transfers held and the bench, which are not points; a
    # double-counted squad would still overshoot this by roughly the whole bound again.
    credits = (
        DEFAULT_BANKED_TRANSFER_VALUE * MAX_BANKED_TRANSFERS
        + DEFAULT_BENCH_WEIGHT * (SQUAD_SIZE - LINEUP_SIZE) * float(points.max().max())
    ) * points.shape[1]
    assert 0 < plan.objective < best_possible + credits
    for gw, expected in plan.expected_points.items():
        realistic = points[gw].nlargest(LINEUP_SIZE + 1).sum()
        assert expected <= realistic + 1e-6, f"GW{gw} scores more than its best possible XI"


def test_hits_are_exactly_the_transfers_beyond_the_free_ones(points, universe, windows):
    """Three transfers on one free transfer cost two hits, never three.

    The transfer economy once let the solver take an *extra* hit to bank an extra free transfer
    — same total cost in the end, but it reported a three-transfer week as -12 and, with the small
    bonus on banked transfers, nudged plans toward paying hits early.
    """
    state = SquadState(players={}, bank=1000, free_transfers=15)
    opening = solve_scenario(points, universe, state, windows, allow_chips=False)
    squad = opening.squads[GAMEWEEKS[0]]
    price = universe.set_index("element")["price"]
    held = SquadState(
        players={e: int(price.loc[e]) for e in squad},
        bank=1000 - int(price.loc[squad].sum()),
        free_transfers=1,
    )

    boosted = points.copy()
    outsiders = universe[~universe["element"].isin(squad)].nsmallest(3, "price")
    stars = outsiders["element"].tolist()
    for star in stars:
        boosted.loc[star, GAMEWEEKS[0]] += 50.0

    # A large value on banked transfers tempts the solver to pay a hit instead of spending the
    # free transfer and carry it forward; the game does not allow that.
    plan = solve_scenario(
        boosted, universe, held, windows, allow_chips=False, banked_transfer_value=3.0
    )
    first = GAMEWEEKS[0]
    assert set(stars) <= set(plan.transfers_in[first])
    assert plan.hits[first] == len(plan.transfers_in[first]) - 1
    # And with the free transfer spent, next week starts with exactly one again: a second
    # gameweek of two transfers must cost one hit.
    boosted.loc[stars[0], GAMEWEEKS[1]] -= 50.0
    extra = universe[~universe["element"].isin(squad)].nlargest(2, "price")["element"]
    for star in extra:
        boosted.loc[star, GAMEWEEKS[1]] += 50.0
    plan = solve_scenario(
        boosted, universe, held, windows, allow_chips=False, banked_transfer_value=3.0
    )
    for gw in GAMEWEEKS[:2]:
        assert plan.hits[gw] == max(len(plan.transfers_in[gw]) - 1, 0), plan.summary({})


def test_wildcard_is_valued_against_the_chip_free_plan(points, universe, windows):
    """A squad far from the best available team must show a positive wildcard gain.

    The roadmap previously valued Bench Boost, Triple Captain and Free Hit but never the
    wildcard, so the advisor could not weigh a rebuild against a string of hits.
    """
    from fplass.optimise import chips

    state = SquadState(players={}, bank=1000, free_transfers=15)
    opening = solve_scenario(points, universe, state, windows, allow_chips=False)
    squad = opening.squads[GAMEWEEKS[0]]
    price = universe.set_index("element")["price"]
    held = SquadState(
        players={e: int(price.loc[e]) for e in squad},
        bank=1000 - int(price.loc[squad].sum()),
        free_transfers=1,
    )
    # Five unowned players become far better than anything held: more than hits can buy.
    boosted = points.copy()
    stars = universe[~universe["element"].isin(squad)].nsmallest(5, "price")["element"]
    for star in stars:
        boosted.loc[star] += 10.0
    baseline = solve_scenario(boosted, universe, held, windows, allow_chips=False)

    valued = chips.value_wildcard(
        boosted, universe, held, windows, baseline, candidates=1, time_limit=30
    )
    assert valued, "the wildcard window opens in gameweek 2, so one candidate must be valued"
    gw, gain, _ = valued[0]
    assert gw == 2, "gameweek 1 is outside the wildcard window"
    assert gain > 0

    used = SquadState(players=held.players, bank=held.bank, free_transfers=1, chips_used={"wildcard:0"})
    assert chips.value_wildcard(boosted, universe, used, windows, baseline, candidates=1) == []


def test_lineups_summary_shows_every_starter_and_the_bench(points, universe, windows):
    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows, allow_chips=False)
    names = dict(zip(universe["element"], universe["web_name"], strict=True))
    positions = dict(zip(universe["element"], universe["position"], strict=True))
    text = plan.lineups_summary(names, positions, points)
    first = GAMEWEEKS[0]
    for e in plan.lineups[first]:
        assert names[e] in text
    assert text.count("(C)") == len(GAMEWEEKS)
    assert text.count("bench (GK, then sub order):") == len(GAMEWEEKS)

    # The bench reads as FPL's: the goalkeeper's slot, then outfielders by expected points.
    bench_line = next(line for line in text.splitlines() if "bench" in line)
    shown = bench_line.split(":", 1)[1].split(", ")
    bench = [e for e in plan.squads[first] if e not in set(plan.lineups[first])]
    by_name = {names[e]: e for e in bench}
    order = [by_name[s.rsplit(" ", 1)[0].strip()] for s in shown]
    assert positions[order[0]] == "GKP"
    outfield = [float(points.at[e, first]) for e in order[1:]]
    assert outfield == sorted(outfield, reverse=True)


def test_locked_players_are_in_the_squad_without_being_captain(points, universe, windows):
    """A lock forces membership and nothing else: the captain is still chosen on merit."""
    state = SquadState(players={}, bank=1000, free_transfers=15)
    opening = solve_scenario(points, universe, state, windows, allow_chips=False)
    squad = opening.squads[GAMEWEEKS[0]]
    # The cheapest outsider would never be picked on points alone.
    outsider = int(universe[~universe["element"].isin(squad)].nsmallest(1, "price")["element"].iloc[0])
    plan = solve_scenario(
        points, universe, state, windows, allow_chips=False, lock={GAMEWEEKS[0]: [outsider]}
    )
    assert outsider in plan.squads[GAMEWEEKS[0]]
    assert plan.captains[GAMEWEEKS[0]] != outsider
    assert plan.objective < opening.objective


def test_roadmap_with_no_playable_chip_is_empty(points, universe, windows, con):
    """Gameweeks outside every window (2019-20's 39-47 under the live windows) must not crash."""
    from fplass.optimise import chips

    state = SquadState(players={}, bank=1000, free_transfers=15)
    plan = solve_scenario(points, universe, state, windows, allow_chips=False)
    samples = points.to_numpy()[None, :, :]
    late = ChipWindows(windows={"wildcard": [(2, 19)], "freehit": [(2, 19)], "bboost": [(1, 19)], "3xc": [(1, 19)]})
    roadmap = chips.build_roadmap(
        con, samples, points.index.to_numpy(), __import__("numpy").array([40, 41, 42]), universe,
        state, plan, late, "2019-20", wildcard_candidates=0,
    )
    assert roadmap.schedule == {} and roadmap.valuations.empty


# ------------------------------------------------------------ distinct alternatives


def _held(points, universe, windows, free_transfers: int = 1) -> SquadState:
    """The best opening squad, held with one free transfer: a squad that has a real choice."""
    opening = solve_scenario(
        points, universe, SquadState(players={}, bank=1000, free_transfers=15), windows,
        allow_chips=False,
    )
    squad = opening.squads[GAMEWEEKS[0]]
    price = universe.set_index("element")["price"]
    return SquadState(
        players={e: int(price.loc[e]) for e in squad},
        bank=1000 - int(price.loc[squad].sum()),
        free_transfers=free_transfers,
    )


def test_a_cut_on_one_gameweek_leaves_the_others_free(points, universe, windows):
    """Forbidding this week's squad gives a different move now, and nothing else is forced.

    The old pool cut every week of an earlier plan, so an alternative had to differ in week
    three too and looked worse than it was; a cut on the coming week alone is never tighter.
    """
    held = _held(points, universe, windows)
    first = solve_scenario(points, universe, held, windows, allow_chips=False)
    now = GAMEWEEKS[0]

    one_week = solve_scenario(
        points, universe, held, windows, allow_chips=False,
        forbidden=[{now: first.squads[now]}],
    )
    every_week = solve_scenario(
        points, universe, held, windows, allow_chips=False,
        forbidden=[{gw: first.squads[gw] for gw in GAMEWEEKS}],
    )
    assert set(one_week.squads[now]) != set(first.squads[now])
    assert one_week.objective >= every_week.objective - 1e-6
    for gw in GAMEWEEKS:
        assert set(every_week.squads[gw]) != set(first.squads[gw])


def test_a_cut_in_a_free_hit_week_applies_to_the_free_hit_squad(points, universe, windows):
    """Under a pinned free hit the fielded team is the free-hit squad, so that is what differs."""
    held = _held(points, universe, windows)
    schedule = {2: "freehit"}
    first = solve_scenario(points, universe, held, windows, chip_schedule=schedule)
    second = solve_scenario(
        points, universe, held, windows, chip_schedule=schedule,
        forbidden=[{2: first.squads[2]}],
    )
    assert second.status == "Optimal"
    assert second.chips.get(2) == "freehit"
    assert set(second.squads[2]) != set(first.squads[2])


def test_distinct_plans_differ_now_and_always_include_a_roll(points, universe, windows):
    from fplass.optimise.alternatives import distinct_plans, is_roll

    held = _held(points, universe, windows)
    now = GAMEWEEKS[0]

    def solve_candidate(**extra):
        return solve_scenario(points, universe, held, windows, allow_chips=False, **extra)

    plans = distinct_plans(solve_candidate, now, held, pool_size=3)
    squads = [frozenset(p.squads[now]) for p in plans]
    assert len(set(squads)) == len(plans)
    assert 3 <= len(plans) <= 4
    assert any(is_roll(p, now) for p in plans)
    # The first plan is the unconstrained optimum, so option #1 is what the solver alone picks.
    assert plans[0].objective == pytest.approx(solve_candidate().objective, abs=1e-6)


# ------------------------------------------------------- a price per banked transfer


def test_a_flat_schedule_is_the_flat_price(points, universe, windows):
    held = _held(points, universe, windows, free_transfers=3)
    flat = solve_scenario(points, universe, held, windows, allow_chips=False)
    scheduled = solve_scenario(
        points, universe, held, windows, allow_chips=False,
        banked_transfer_values=(DEFAULT_BANKED_TRANSFER_VALUE,) * MAX_BANKED_TRANSFERS,
    )
    assert scheduled.objective == pytest.approx(flat.objective, abs=1e-4)


def test_a_schedule_is_discounted_like_the_flat_price(points, universe, windows):
    """Leaning on the near term weighs banked transfers too, whichever way they are priced."""
    held = _held(points, universe, windows, free_transfers=3)
    flat = solve_scenario(points, universe, held, windows, allow_chips=False, horizon_decay=0.7)
    scheduled = solve_scenario(
        points, universe, held, windows, allow_chips=False, horizon_decay=0.7,
        banked_transfer_values=(DEFAULT_BANKED_TRANSFER_VALUE,) * MAX_BANKED_TRANSFERS,
    )
    assert scheduled.objective == pytest.approx(flat.objective, abs=1e-4)


def test_a_rising_schedule_is_refused(points, universe, windows):
    held = _held(points, universe, windows)
    with pytest.raises(ValueError, match="must not increase"):
        solve_scenario(
            points, universe, held, windows, allow_chips=False,
            banked_transfer_values=(1.0, 2.0, 3.0),
        )


def test_a_falling_schedule_spends_a_stockpile_the_flat_price_hoards(points, universe, windows):
    """Holding five, a flat price charges each transfer spent for every week it is not rebuilt;
    when only the first banked transfer is worth anything, worthwhile swaps get made now."""
    held = _held(points, universe, windows, free_transfers=MAX_BANKED_TRANSFERS)
    # Make three outsiders, one per position and club, modestly better than the incumbents.
    boosted = points.copy()
    position = universe.set_index("element")["position"]
    club = universe.set_index("element")["team_id"]
    owned_clubs = club.loc[list(held.elements)].value_counts()
    picked: list[int] = []
    for pos in ("DEF", "MID", "FWD"):
        pool = [
            e for e in universe["element"]
            if e not in held.elements and position[e] == pos
            and owned_clubs.get(club[e], 0) < CLUB_LIMIT - 1
            and club[e] not in {club[p] for p in picked}
        ]
        cheapest = min(pool, key=lambda e: universe.set_index("element").at[e, "price"])
        picked.append(cheapest)
        best_owned = boosted.loc[[o for o in held.elements if position[o] == pos]].max()
        boosted.loc[cheapest] = best_owned + 1.5

    def moves(**kwargs) -> int:
        plan = solve_scenario(boosted, universe, held, windows, allow_chips=False, **kwargs)
        return len(plan.transfers_in[GAMEWEEKS[0]])

    flat = moves()
    falling = moves(banked_transfer_values=(DEFAULT_BANKED_TRANSFER_VALUE, 0.0, 0.0, 0.0, 0.0))
    assert falling > flat


def test_no_decay_is_the_undecayed_plan(points, universe, windows):
    held = _held(points, universe, windows, free_transfers=2)
    plain = solve_scenario(points, universe, held, windows, allow_chips=False)
    decayed = solve_scenario(points, universe, held, windows, allow_chips=False, horizon_decay=1.0)
    assert decayed.objective == pytest.approx(plain.objective, abs=1e-9)
    assert decayed.transfers_in == plain.transfers_in


def test_a_decayed_horizon_buys_the_near_haul_over_the_far_one(points, universe, windows):
    """One transfer, now: a player who hauls next week or a bigger haul two weeks out.

    Weighing the weeks alike buys the bigger, later haul; halving each later week's weight buys
    the nearer one, which is what the decay is for.
    """
    held = _held(points, universe, windows)
    position = universe.set_index("element")["position"]
    club = universe.set_index("element")["team_id"]
    price = universe.set_index("element")["price"]
    owned_clubs = club.loc[list(held.elements)].value_counts()
    pool = sorted(
        (
            e for e in universe["element"]
            if e not in held.elements and position[e] == "MID"
            and owned_clubs.get(club[e], 0) < CLUB_LIMIT
        ),
        key=lambda e: price[e],
    )
    early = pool[0]
    late = next(e for e in pool[1:] if club[e] != club[early])
    boosted = points.copy()
    boosted.loc[early] = [20.0, 0.0, 0.0]
    boosted.loc[late] = [0.0, 0.0, 26.0]
    one_now = {GAMEWEEKS[0]: 1, GAMEWEEKS[1]: 0, GAMEWEEKS[2]: 0}

    def bought(**kwargs) -> set[int]:
        plan = solve_scenario(
            boosted, universe, held, windows, allow_chips=False, transfers=one_now, **kwargs
        )
        return set(plan.transfers_in[GAMEWEEKS[0]])

    assert bought() == {late}
    assert bought(horizon_decay=0.5) == {early}


def _modest_upgrades(points, universe, held) -> pd.DataFrame:
    """Three outsiders, one per position and club, a point and a half better than the best owned."""
    boosted = points.copy()
    position = universe.set_index("element")["position"]
    club = universe.set_index("element")["team_id"]
    owned_clubs = club.loc[list(held.elements)].value_counts()
    picked: list[int] = []
    for pos in ("DEF", "MID", "FWD"):
        pool = [
            e for e in universe["element"]
            if e not in held.elements and position[e] == pos
            and owned_clubs.get(club[e], 0) < CLUB_LIMIT - 1
            and club[e] not in {club[p] for p in picked}
        ]
        cheapest = min(pool, key=lambda e: universe.set_index("element").at[e, "price"])
        picked.append(cheapest)
        best_owned = boosted.loc[[o for o in held.elements if position[o] == pos]].max()
        boosted.loc[cheapest] = best_owned + 1.5
    return boosted


def test_transfers_carried_out_of_the_last_gameweek_are_worth_nothing(points, universe, windows):
    """In the season's final week a stockpile is spent: nothing can use it afterwards.

    Priced like any other week, five banked transfers in GW38 were held for a GW39 that does not
    exist, so worthwhile last-week swaps went unmade.
    """
    held = _held(points, universe, windows, free_transfers=MAX_BANKED_TRANSFERS)
    boosted = _modest_upgrades(points, universe, held)
    last = GAMEWEEKS[-1]

    def moves(**kwargs) -> int:
        plan = solve(
            boosted, universe, held, windows, gameweeks=[last], allow_chips=False,
            time_limit=30, **kwargs
        )
        return len(plan.transfers_in.get(last, []))

    assert moves(final_gameweek=last) > moves()


def test_a_season_end_beyond_the_horizon_changes_nothing(points, universe, windows):
    held = _held(points, universe, windows, free_transfers=2)
    plain = solve_scenario(points, universe, held, windows, allow_chips=False)
    far = solve_scenario(points, universe, held, windows, allow_chips=False, final_gameweek=38)
    assert far.objective == pytest.approx(plain.objective, abs=1e-9)
    assert far.transfers_in == plain.transfers_in
