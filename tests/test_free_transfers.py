"""Tests for reconstructing banked free transfers.

FPL does not expose this number, so it is replayed from transfer counts — and getting it wrong is
expensive in a way that is invisible until execution. A plan built on a free transfer that does not
exist is a plan that costs an unplanned -4 to carry out.
"""

from __future__ import annotations

from fplass.advise import _free_transfers
from fplass.optimise.milp import MAX_BANKED_TRANSFERS


def history(transfers_by_gw: dict[int, int], chips: dict[int, str] | None = None) -> dict:
    return {
        "current": [
            {"event": gw, "event_transfers": n} for gw, n in sorted(transfers_by_gw.items())
        ],
        "chips": [{"event": gw, "name": name} for gw, name in (chips or {}).items()],
    }


def test_gameweek_one_grants_no_free_transfer():
    """Everything before the first deadline is an unlimited squad build, not a transfer week.

    It neither spends a free transfer nor banks one, so you enter gameweek 2 with exactly one
    however you built the squad. Treating gameweek 1 as an ordinary week invented a second
    transfer, and the resulting plan recommended a triple move that would in fact have cost -4.
    """
    assert _free_transfers(history({1: 0}), 1) == 1
    # Even having played a chip in gameweek 1 changes nothing.
    assert _free_transfers(history({1: 0}, {1: "bboost"}), 1) == 1
    assert _free_transfers(history({1: 0}, {1: "3xc"}), 1) == 1


def test_rolling_banks_one():
    assert _free_transfers(history({1: 0, 2: 0}), 2) == 2
    assert _free_transfers(history({1: 0, 2: 0, 3: 0}), 3) == 3


def test_using_a_transfer_spends_it():
    assert _free_transfers(history({1: 0, 2: 1}), 2) == 1
    assert _free_transfers(history({1: 0, 2: 0, 3: 2}), 3) == 1


def test_banking_is_capped_at_five():
    rolled = {gw: 0 for gw in range(1, 13)}
    assert _free_transfers(history(rolled), 12) == MAX_BANKED_TRANSFERS


def test_never_drops_below_one():
    """Taking a big hit does not leave you with zero next week."""
    assert _free_transfers(history({1: 0, 2: 5}), 2) == 1


def test_wildcard_and_free_hit_keep_the_balance_without_adding_to_it():
    """Their transfers are free, so the balance is kept, but the chip week does not grow it."""
    assert _free_transfers(history({1: 0, 2: 0, 3: 8}, {3: "wildcard"}), 3) == 2
    assert _free_transfers(history({1: 0, 2: 0, 3: 11}, {3: "freehit"}), 3) == 2


def test_a_real_season_with_a_wildcard():
    """Esteciao, 2026-27: Bench Boost in GW1, Wildcard in GW3, then 1, 1, 0, 0. FPL showed 3."""
    season = history({1: 0, 2: 1, 3: 0, 4: 1, 5: 1, 6: 0, 7: 0}, {1: "bboost", 3: "wildcard"})
    assert _free_transfers(season, 7) == 3


def test_ignores_gameweeks_after_the_last_played():
    """A partially-populated history must not count weeks that have not happened."""
    assert _free_transfers(history({1: 0, 2: 0, 3: 0}), 2) == 2


# ------------------------------------------------------------------ purchase prices


class _Client:
    """The four endpoints the squad loader reads, with a striker bought twice."""

    def entry_history(self, entry_id):
        played = [{"event": gw, "event_transfers": 0} for gw in range(1, 11)]
        return {"current": played, "chips": []}

    def entry_picks(self, entry_id, event):
        return {"picks": [{"element": e} for e in (7, 8)]}

    def entry(self, entry_id):
        return {"last_deadline_bank": 5}

    def entry_transfers(self, entry_id):
        # Newest first, as the API lists them: bought in GW3, sold in GW6, bought again in GW9.
        return [
            {"event": 9, "time": "2026-10-31T03:21:54Z", "element_in": 7, "element_in_cost": 91,
             "element_out": 5, "element_out_cost": 77},
            {"event": 6, "time": "2026-10-03T10:00:00Z", "element_in": 5, "element_in_cost": 78,
             "element_out": 7, "element_out_cost": 92},
            {"event": 3, "time": "2026-08-29T10:00:00Z", "element_in": 7, "element_in_cost": 90,
             "element_out": 4, "element_out_cost": 85},
        ]


def test_a_player_bought_twice_keeps_his_latest_purchase_price():
    """The latest purchase sets the selling price. Read newest first, the oldest won: bought at
    9.0m and again at 9.1m, now 9.3m, he was priced to sell for 9.1m instead of 9.2m."""
    import pandas as pd

    from fplass.advise import load_squad_state

    players = pd.DataFrame({"element": [4, 5, 7, 8], "price": [85, 78, 93, 50]})
    state = load_squad_state(_Client(), 1, 11, players)
    assert state.players[7] == 91
    assert state.selling_price(7, 93) == 92
    assert state.players[8] == 50  # never transferred in: the current price stands
