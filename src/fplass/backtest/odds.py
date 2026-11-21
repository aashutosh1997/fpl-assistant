"""Do bookmakers know a match's goals better than the team model? Nine seasons, held out.

Every projection starts from each side's expected goals, which the Dixon-Coles team model fits
from results alone. A betting market prices the same quantity with everything the model cannot
see: team news, rotation, managers' press conferences, the weather. If the market's goals are
better, they are a cue worth feeding to the projection; if the model already matches them, the
gap to good managers lies elsewhere.

The odds are football-data.co.uk's Premier League files (``data/raw/odds/<season>/E0.csv``):
the bookmakers' average pre-match prices, collected on the Friday before a weekend round and the
Tuesday before a midweek one, so close to the FPL deadline. Each match's 1X2 and over/under 2.5
prices, with the margin removed, are turned into two expected-goals figures by fitting
independent Poisson scores to them. The model's figures are fitted as of each gameweek's first
kickoff, the same cut the panel uses.

The test: Poisson log-likelihood of the goals each side actually scored, per team-match, for the
model's rates, the market's, and a blend ``log rate = b0 + b1 log model + b2 log market`` fitted
on the other seasons. Clean sheets are scored the same way, since they drive defenders' points.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from ..features import market
from ..paths import RAW

log = logging.getLogger(__name__)

ODDS_DIR = RAW / "odds"
SOURCE_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"

MAX_GOALS = market.MAX_GOALS
CLUB_CODES = market.CLUB_CODES


def source_url(season: str) -> str:
    """'2024-25' -> the season's file on football-data.co.uk."""
    return SOURCE_URL.format(code=season[2:4] + season[5:7])


def load_odds(season: str, odds_dir: Path = ODDS_DIR) -> pd.DataFrame:
    """One row per match: the clubs, the score, and the margin-free market probabilities."""
    frame = pd.read_csv(odds_dir / season / "E0.csv", encoding="latin-1")
    frame = frame.dropna(subset=["HomeTeam", "AwayTeam"]).reset_index(drop=True)
    probabilities = market.market_probabilities(frame, strict=True)
    if len(probabilities) != len(frame):
        raise ValueError(f"{season}: {len(frame) - len(probabilities)} matches without prices")
    probabilities.insert(0, "season", season)
    probabilities.insert(3, "home_goals", pd.to_numeric(frame["FTHG"], errors="coerce"))
    probabilities.insert(4, "away_goals", pd.to_numeric(frame["FTAG"], errors="coerce"))
    return probabilities


_outcome_probabilities = market.outcome_probabilities
implied_rates = market.implied_rates


def market_rates(odds: pd.DataFrame) -> pd.DataFrame:
    return market.with_rates(odds)


def _season_model_rates(season: str) -> pd.DataFrame:
    """The team model's expected goals for each gameweek's fixtures, fitted before it."""
    from ..features import teams as teams_module
    from ..ingest.warehouse import connect
    from .panel import deadline_cutoff, season_gameweeks

    con = connect(read_only=True)
    con.execute("SET threads TO 1")
    try:
        states = teams_module.promotion_states(con, season)
        promoted = states["returning"] | states["debutant"]
        frames = []
        for gameweek in season_gameweeks(con, season):
            cutoff = deadline_cutoff(con, season, gameweek)
            results = teams_module.flag_promoted(teams_module.load_results(con, up_to=cutoff))
            strength = teams_module.fit(results, reference_time=cutoff)
            rates = teams_module.fixture_rates(con, strength, season, promoted=promoted)
            frames.append(rates[rates["event"] == gameweek])
        out = pd.concat(frames, ignore_index=True)
        out.insert(0, "season", season)
        keep = ["season", "event", "fixture_id", "home_code", "away_code", "xg_home", "xg_away"]
        return out[keep]
    finally:
        con.close()


def model_rates(seasons: list[str], workers: int = 1) -> pd.DataFrame:
    if workers <= 1:
        return pd.concat([_season_model_rates(s) for s in seasons], ignore_index=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.concat(list(pool.map(_season_model_rates, seasons)), ignore_index=True)


def team_matches(model: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """One row per side per match: its goals, and the model's and the market's rate for it."""
    joined = model.merge(market, on=["season", "home_code", "away_code"], how="inner")
    joined = joined.dropna(subset=["home_goals", "away_goals", "market_home", "market_away"])
    home = pd.DataFrame({
        "season": joined["season"], "event": joined["event"], "fixture_id": joined["fixture_id"],
        "side": "home", "goals": joined["home_goals"], "conceded": joined["away_goals"],
        "model": joined["xg_home"], "market": joined["market_home"],
        "model_against": joined["xg_away"], "market_against": joined["market_away"],
    })
    away = pd.DataFrame({
        "season": joined["season"], "event": joined["event"], "fixture_id": joined["fixture_id"],
        "side": "away", "goals": joined["away_goals"], "conceded": joined["home_goals"],
        "model": joined["xg_away"], "market": joined["market_away"],
        "model_against": joined["xg_home"], "market_against": joined["market_home"],
    })
    return pd.concat([home, away], ignore_index=True)


def _loglik(rate: np.ndarray, goals: np.ndarray) -> np.ndarray:
    return goals * np.log(rate) - rate - gammaln(goals + 1)


def _design(frame: pd.DataFrame, variant: str) -> np.ndarray:
    ones = np.ones(len(frame))
    model = np.log(frame["model"].to_numpy(float))
    market = np.log(frame["market"].to_numpy(float))
    columns = {"model": [ones, model], "market": [ones, market], "blend": [ones, model, market]}
    return np.column_stack(columns[variant])


def fit_rates(frame: pd.DataFrame, variant: str) -> np.ndarray:
    """Poisson regression of goals on the log rates (an intercept and a slope per source)."""
    x = _design(frame, variant)
    goals = frame["goals"].to_numpy(float)

    def negative(beta: np.ndarray) -> float:
        return -_loglik(np.exp(x @ beta), goals).sum()

    start = np.zeros(x.shape[1])
    start[1] = 1.0
    return minimize(negative, start, method="BFGS").x


def held_out(frame: pd.DataFrame) -> pd.DataFrame:
    """Per held-out season: mean log-likelihood of goals and clean sheets for each source."""
    rows = []
    for season in sorted(frame["season"].unique()):
        train, test = frame[frame["season"] != season], frame[frame["season"] == season]
        goals = test["goals"].to_numpy(float)
        clean = (test["conceded"].to_numpy(float) == 0)
        row = {"season": season, "team_matches": len(test)}
        for variant in ("model", "market", "blend"):
            beta = fit_rates(train, variant)
            rate = np.exp(_design(test, variant) @ beta)
            row[f"goals_{variant}"] = float(_loglik(rate, goals).mean())
            # The rate against the side, from the same fit applied to the opponent's columns.
            against = test.assign(model=test["model_against"], market=test["market_against"])
            conceded = np.exp(_design(against, variant) @ beta)
            p_clean = np.clip(np.exp(-conceded), 1e-6, 1 - 1e-6)
            row[f"clean_{variant}"] = float(
                np.mean(np.where(clean, np.log(p_clean), np.log(1 - p_clean)))
            )
            if variant == "blend":
                row["blend_weight_market"] = float(beta[2] / (beta[1] + beta[2]))
        rows.append(row)
    return pd.DataFrame(rows)


def report(results: pd.DataFrame, frame: pd.DataFrame) -> str:
    lines = [
        "=== The market's goals against the team model's, one season held out at a time",
        f"{len(frame):,} team-matches; mean log-likelihood per team-match (higher is better)",
        "",
        results.round(4).to_string(index=False),
        "",
    ]
    for kind in ("goals", "clean"):
        for variant in ("market", "blend"):
            gain = results[f"{kind}_{variant}"] - results[f"{kind}_model"]
            se = gain.std(ddof=1) / np.sqrt(len(gain))
            lines.append(
                f"{kind:<5} {variant:<6} over the model: {gain.mean():+.4f} a team-match "
                f"(SE {se:.4f}), better in {int((gain > 0).sum())} of {len(gain)} seasons"
            )
    correlation = np.corrcoef(np.log(frame["model"]), np.log(frame["market"]))[0, 1]
    lines.append(f"\ncorrelation of log rates, model and market: {correlation:.3f}")
    return "\n".join(lines)


# ------------------------------------------------------------------ the market panel

MARKET_SUFFIX = "mkt"


def market_overrides(frame: pd.DataFrame, season: str) -> pd.DataFrame:
    """The season's fixtures with the market's rates, recalibrated on the other seasons.

    ``frame`` is :func:`team_matches` over every season. The recalibration (an intercept and a
    slope on the log rate) is fitted without ``season``, so the panel built from it never sees
    its own results.
    """
    beta = fit_rates(frame[frame["season"] != season], "market")
    own = frame[frame["season"] == season]
    rate = np.exp(beta[0] + beta[1] * np.log(own["market"].to_numpy(float)))
    sides = own.assign(rate=rate).pivot_table(index="fixture_id", columns="side", values="rate")
    return pd.DataFrame({
        "fixture_id": sides.index.astype(int),
        "xg_home": sides["home"].to_numpy(float),
        "xg_away": sides["away"].to_numpy(float),
    })


def _market_season_task(args: tuple) -> str:
    season, overrides, n_draws, panel_dir, version = args
    from ..ingest.warehouse import connect
    from . import panel as panel_module

    con = connect(read_only=True)
    con.execute("SET threads TO 1")
    try:
        context = panel_module.season_context(con, season)
        weeks = []
        for gameweek in context.gameweeks:
            result, probabilities, player_matches = panel_module.simulate_deadline(
                con, context, gameweek, horizon=1, n_draws=n_draws, fixture_xg=overrides
            )
            weeks.append(panel_module.summarise(
                result, probabilities, player_matches, season=season, as_of_gw=gameweek
            ))
        fresh = pd.concat(weeks, ignore_index=True)
        source = Path(panel_dir) / f"{season}.{version}.parquet"
        panel = con.execute("SELECT * FROM read_parquet(?)", [str(source)]).fetchdf()
        later = panel[panel["target_gw"] != panel["as_of_gw"]]
        fresh = fresh[fresh["target_gw"] == fresh["as_of_gw"]][list(panel.columns)]
        fresh["model_version"] = fresh["model_version"].astype(str) + "+" + MARKET_SUFFIX
        out_frame = pd.concat([later, fresh], ignore_index=True).sort_values(
            ["as_of_gw", "target_gw", "element"], ignore_index=True
        )
        out = Path(panel_dir) / f"{season}.{version}{MARKET_SUFFIX}.parquet"
        con.register("_market_panel", out_frame)
        try:
            con.execute(f"COPY _market_panel TO '{out}' (FORMAT PARQUET)")
        finally:
            con.unregister("_market_panel")
        return str(out)
    finally:
        con.close()


def build_market_panels(
    frame: pd.DataFrame,
    seasons: list[str],
    *,
    n_draws: int = 2_000,
    workers: int = 1,
    panel_dir: Path | None = None,
    version: str | None = None,
) -> list[str]:
    """Each season's panel with the deadline week re-simulated on the market's goals.

    Only the deadline's own gameweek changes: odds are priced for the coming round, not eight
    weeks out, so the later weeks keep the model's rates (and the panel's rows for them).
    """
    from ..paths import PANEL
    from .manager import _single_threaded_environment
    from .panel import PANEL_VERSION

    panel_dir = panel_dir or PANEL
    version = version or PANEL_VERSION
    tasks = [
        (season, market_overrides(frame, season), n_draws, str(panel_dir), version)
        for season in seasons
    ]
    _single_threaded_environment()
    if workers <= 1:
        return [_market_season_task(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_market_season_task, tasks))
