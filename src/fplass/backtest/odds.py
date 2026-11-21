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
from scipy.optimize import least_squares, minimize
from scipy.special import gammaln
from scipy.stats import poisson

from ..paths import RAW

log = logging.getLogger(__name__)

ODDS_DIR = RAW / "odds"
SOURCE_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"

# football-data.co.uk's club names -> the stable Opta club code in the warehouse's ``teams``.
CLUB_CODES = {
    "Arsenal": 3, "Aston Villa": 7, "Bournemouth": 91, "Brentford": 94, "Brighton": 36,
    "Burnley": 90, "Cardiff": 97, "Chelsea": 8, "Coventry": 9, "Crystal Palace": 31,
    "Everton": 11, "Fulham": 54, "Huddersfield": 38, "Hull": 88, "Ipswich": 40, "Leeds": 2,
    "Leicester": 13, "Liverpool": 14, "Luton": 102, "Man City": 43, "Man United": 1,
    "Middlesbrough": 25, "Newcastle": 4, "Norwich": 45, "Nott'm Forest": 17,
    "Sheffield United": 49, "Southampton": 20, "Stoke": 110, "Sunderland": 56, "Swansea": 80,
    "Tottenham": 6, "Watford": 57, "West Brom": 35, "West Ham": 21, "Wolves": 39,
}
# The bookmakers' average pre-match prices: Betbrain's until 2018-19, the site's own since.
PRICE_COLUMNS = (
    ("AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"),
    ("BbAvH", "BbAvD", "BbAvA", "BbAv>2.5", "BbAv<2.5"),
)
MAX_GOALS = 12


def source_url(season: str) -> str:
    """'2024-25' -> the season's file on football-data.co.uk."""
    return SOURCE_URL.format(code=season[2:4] + season[5:7])


def load_odds(season: str, odds_dir: Path = ODDS_DIR) -> pd.DataFrame:
    """One row per match: the clubs, the score, and the margin-free market probabilities."""
    frame = pd.read_csv(odds_dir / season / "E0.csv", encoding="latin-1")
    frame = frame.dropna(subset=["HomeTeam", "AwayTeam"])
    for columns in PRICE_COLUMNS:
        if all(c in frame.columns for c in columns):
            home, draw, away, over, under = columns
            break
    else:
        raise ValueError(f"{season}: no average pre-match prices in the odds file")
    unknown = sorted(set(frame["HomeTeam"]) - set(CLUB_CODES))
    if unknown:
        raise ValueError(f"{season}: clubs without a code: {unknown}")
    one_x_two = 1.0 / frame[[home, draw, away]].to_numpy(float)
    one_x_two = one_x_two / one_x_two.sum(axis=1, keepdims=True)
    totals = 1.0 / frame[[over, under]].to_numpy(float)
    totals = totals / totals.sum(axis=1, keepdims=True)
    return pd.DataFrame({
        "season": season,
        "home_code": frame["HomeTeam"].map(CLUB_CODES).astype(int),
        "away_code": frame["AwayTeam"].map(CLUB_CODES).astype(int),
        "home_goals": pd.to_numeric(frame["FTHG"], errors="coerce"),
        "away_goals": pd.to_numeric(frame["FTAG"], errors="coerce"),
        "p_home": one_x_two[:, 0],
        "p_draw": one_x_two[:, 1],
        "p_away": one_x_two[:, 2],
        "p_over": totals[:, 0],
    })


def _outcome_probabilities(home_rate: float, away_rate: float) -> np.ndarray:
    goals = np.arange(MAX_GOALS + 1)
    grid = np.outer(poisson.pmf(goals, home_rate), poisson.pmf(goals, away_rate))
    home = np.tril(grid, -1).sum()
    draw = np.trace(grid)
    away = np.triu(grid, 1).sum()
    totals = goals[:, None] + goals[None, :]
    over = grid[totals >= 3].sum()
    return np.array([home, draw, away, over])


def implied_rates(
    p_home: float, p_draw: float, p_away: float, p_over: float
) -> tuple[float, float]:
    """The two Poisson scoring rates whose outcomes best match the market's probabilities."""
    target = np.array([p_home, p_draw, p_away, p_over])
    if not np.all(np.isfinite(target)):
        return float("nan"), float("nan")

    def residuals(log_rates: np.ndarray) -> np.ndarray:
        return _outcome_probabilities(*np.exp(log_rates)) - target

    fit = least_squares(residuals, np.log([1.4, 1.1]), method="lm")
    home, away = np.exp(fit.x)
    return float(home), float(away)


def market_rates(odds: pd.DataFrame) -> pd.DataFrame:
    rates = [
        implied_rates(r.p_home, r.p_draw, r.p_away, r.p_over) for r in odds.itertuples()
    ]
    return odds.assign(
        market_home=[r[0] for r in rates], market_away=[r[1] for r in rates]
    )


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
