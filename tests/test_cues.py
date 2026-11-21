"""The two outside cues tested against the projection: crowd ownership and betting odds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fplass.backtest import odds, ownership


def _ownership_rows(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for season in ("2020-21", "2021-22", "2022-23", "2023-24"):
        n = 4000
        share = rng.uniform(0.0, 0.5, n)
        ep = rng.uniform(1.0, 6.0, n)
        truth = ep * np.exp(0.08 * np.log(share + ownership.FLOOR_SHARE) + 0.3)
        frames.append(pd.DataFrame({
            "season": season, "as_of_gw": rng.integers(1, 39, n), "element": np.arange(n),
            "target_gw": 0, "h": 0, "ep": ep, "p_full": 0.9, "share": share,
            "points": rng.poisson(truth).astype(float),
        }))
    return pd.concat(frames, ignore_index=True)


def test_the_ownership_layer_recovers_a_planted_tilt_and_beats_the_baseline():
    rows = _ownership_rows()
    layer = ownership.fit(rows)
    assert layer.with_share[0][1] == pytest.approx(0.08, abs=0.02)
    results, _ = ownership.held_out(rows)
    rmse = ownership.paired(results).set_index("metric").loc["rmse"]
    assert rmse["gain"] > 0 and rmse["seasons_up"] == 4


def test_no_tilt_means_no_signal():
    rows = _ownership_rows()
    rows["points"] = np.random.default_rng(9).poisson(rows["ep"]).astype(float)
    results, _ = ownership.held_out(rows)
    rmse = ownership.paired(results).set_index("metric").loc["rmse"]
    assert ownership.verdict(rmse) != "signal"


def test_market_rates_round_trip_through_the_outcome_probabilities():
    p = odds._outcome_probabilities(1.9, 0.8)
    home, away = odds.implied_rates(*p)
    assert home == pytest.approx(1.9, abs=1e-3) and away == pytest.approx(0.8, abs=1e-3)


def test_load_odds_removes_the_margin_and_maps_the_clubs(tmp_path):
    folder = tmp_path / "2017-18"
    folder.mkdir()
    (folder / "E0.csv").write_text(
        "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,BbAvH,BbAvD,BbAvA,BbAv>2.5,BbAv<2.5\n"
        "E0,11/08/17,Arsenal,Leicester,4,3,1.5,4.2,7.0,1.6,2.4\n"
    )
    frame = odds.load_odds("2017-18", odds_dir=tmp_path)
    row = frame.iloc[0]
    assert (row.home_code, row.away_code) == (3, 13)
    assert row.p_home + row.p_draw + row.p_away == pytest.approx(1.0)
    assert 0.5 < row.p_over < 0.7


def test_the_better_rate_wins_the_held_out_test():
    rng = np.random.default_rng(5)
    frames = []
    for season in ("2020-21", "2021-22", "2022-23"):
        n = 3000
        truth = rng.uniform(0.6, 2.4, n)
        against = rng.uniform(0.6, 2.4, n)
        frames.append(pd.DataFrame({
            "season": season, "event": 1, "fixture_id": np.arange(n), "side": "home",
            "goals": rng.poisson(truth).astype(float),
            "conceded": rng.poisson(against).astype(float),
            "market": truth, "model": truth * np.exp(rng.normal(0, 0.3, n)),
            "market_against": against, "model_against": against * np.exp(rng.normal(0, 0.3, n)),
        }))
    results = odds.held_out(pd.concat(frames, ignore_index=True))
    assert (results["goals_market"] > results["goals_model"]).all()
    assert (results["blend_weight_market"] > 0.7).all()


def _warehouse_with_one_round():
    import duckdb

    con = duckdb.connect()
    con.execute("CREATE TABLE teams (season VARCHAR, team_id INTEGER, code INTEGER)")
    con.execute("INSERT INTO teams VALUES ('2026-27', 1, 3), ('2026-27', 2, 43), "
                "('2026-27', 3, 14), ('2026-27', 4, 1)")
    con.execute("CREATE TABLE fixtures (season VARCHAR, fixture_id INTEGER, event INTEGER, "
                "team_h INTEGER, team_a INTEGER)")
    con.execute("INSERT INTO fixtures VALUES ('2026-27', 101, 11, 1, 2), "
                "('2026-27', 102, 11, 3, 4), ('2026-27', 111, 12, 2, 1)")
    return con


def test_the_coming_round_takes_the_market_goals_for_the_fixtures_it_prices(tmp_path):
    from fplass.features import market

    upcoming = pd.DataFrame({
        "Div": ["E0", "E0", "SP1"], "HomeTeam": ["Arsenal", "Man City", "Barcelona"],
        "AwayTeam": ["Man City", "Arsenal", "Getafe"],
        "AvgH": [2.6, 1.6, 1.3], "AvgD": [3.5, 4.2, 5.0], "AvgA": [2.7, 5.0, 9.0],
        "Avg>2.5": [1.8, 1.6, 1.7], "Avg<2.5": [2.0, 2.3, 2.1],
    })
    con = _warehouse_with_one_round()
    rates = market.coming_round(con, "2026-27", 11, upcoming)
    assert list(rates["fixture_id"]) == [101], "Arsenal v Man City is GW11; the reverse is GW12"
    assert 0.8 < rates["xg_home"].iloc[0] < 2.2 and 0.8 < rates["xg_away"].iloc[0] < 2.2

    path = tmp_path / "fixtures.csv"
    upcoming.to_csv(path, index=False)
    found, note = market.live_fixture_xg(con, "2026-27", 11, path=path, download=False)
    assert len(found) == 1 and "1 of 2 fixtures" in note
    missing, note = market.live_fixture_xg(
        con, "2026-27", 11, path=tmp_path / "absent.csv", download=False
    )
    assert missing is None and "team model" in note

