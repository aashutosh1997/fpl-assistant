"""Expected goals from the betting market, for the coming round.

Nine seasons held out (README, "Outside cues"): the bookmakers' prices predicted the goals each
side scored better than the team model in every season, and clean sheets in eight of nine.
Fitted together, the blend put 92% of its weight on the market. Re-simulating each deadline's
week on the market's goals improved players' next-week projections in every season, and the
replayed planner scored 47 points a season more (SE 39). So the coming round's expected goals
come from the market whenever its prices are out; the later weeks, which no one prices yet,
keep the team model's.

The live source is football-data.co.uk's ``fixtures.csv``: the coming matches of many leagues
with the bookmakers' average 1X2 and over/under 2.5 prices, refreshed before each round. Each
match's prices, with the margin removed, become two Poisson scoring rates, recalibrated by the
fit the backtest measured.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import poisson

from ..paths import RAW

log = logging.getLogger(__name__)

UPCOMING_URL = "https://www.football-data.co.uk/fixtures.csv"
UPCOMING_PATH = RAW / "odds" / "upcoming" / "fixtures.csv"
LEAGUE = "E0"
MAX_GOALS = 12
# goals = exp(b0 + b1 * log(market rate)), fitted on 6,838 team-matches of nine seasons by
# `fpl backtest odds` (the market alone; the slope just under one trims its longest prices).
CALIBRATION = (0.008, 0.963)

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


def market_probabilities(frame: pd.DataFrame, *, strict: bool = False) -> pd.DataFrame:
    """Club codes and margin-free probabilities from a football-data.co.uk table of matches.

    A club without a code is an error when ``strict`` (a backtest must not drop matches
    silently) and is skipped with a warning otherwise.
    """
    frame = frame.dropna(subset=["HomeTeam", "AwayTeam"])
    for columns in PRICE_COLUMNS:
        if all(c in frame.columns for c in columns):
            home, draw, away, over, under = columns
            break
    else:
        raise ValueError("no average pre-match prices in the odds table")
    frame = frame.dropna(subset=[home, draw, away, over, under])
    unknown = sorted((set(frame["HomeTeam"]) | set(frame["AwayTeam"])) - set(CLUB_CODES))
    if unknown:
        if strict:
            raise ValueError(f"clubs without a code: {unknown}")
        log.warning("odds for clubs without a code, skipped: %s", unknown)
        frame = frame[frame["HomeTeam"].isin(CLUB_CODES) & frame["AwayTeam"].isin(CLUB_CODES)]
    one_x_two = 1.0 / frame[[home, draw, away]].to_numpy(float)
    one_x_two = one_x_two / one_x_two.sum(axis=1, keepdims=True)
    totals = 1.0 / frame[[over, under]].to_numpy(float)
    totals = totals / totals.sum(axis=1, keepdims=True)
    return pd.DataFrame({
        "home_code": frame["HomeTeam"].map(CLUB_CODES).astype(int).to_numpy(),
        "away_code": frame["AwayTeam"].map(CLUB_CODES).astype(int).to_numpy(),
        "p_home": one_x_two[:, 0],
        "p_draw": one_x_two[:, 1],
        "p_away": one_x_two[:, 2],
        "p_over": totals[:, 0],
    })


def outcome_probabilities(home_rate: float, away_rate: float) -> np.ndarray:
    """Home win, draw, away win and over 2.5 goals under independent Poisson scores."""
    goals = np.arange(MAX_GOALS + 1)
    grid = np.outer(poisson.pmf(goals, home_rate), poisson.pmf(goals, away_rate))
    totals = goals[:, None] + goals[None, :]
    return np.array([
        np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum(), grid[totals >= 3].sum()
    ])


def implied_rates(
    p_home: float, p_draw: float, p_away: float, p_over: float
) -> tuple[float, float]:
    """The two Poisson scoring rates whose outcomes best match the market's probabilities."""
    target = np.array([p_home, p_draw, p_away, p_over])
    if not np.all(np.isfinite(target)):
        return float("nan"), float("nan")

    def residuals(log_rates: np.ndarray) -> np.ndarray:
        return outcome_probabilities(*np.exp(log_rates)) - target

    fit = least_squares(residuals, np.log([1.4, 1.1]), method="lm")
    home, away = np.exp(fit.x)
    return float(home), float(away)


def with_rates(probabilities: pd.DataFrame) -> pd.DataFrame:
    rates = [
        implied_rates(r.p_home, r.p_draw, r.p_away, r.p_over)
        for r in probabilities.itertuples()
    ]
    return probabilities.assign(
        market_home=[r[0] for r in rates], market_away=[r[1] for r in rates]
    )


def calibrated(rate: np.ndarray | float, calibration: tuple[float, float] = CALIBRATION):
    b0, b1 = calibration
    return np.exp(b0 + b1 * np.log(rate))


def fetch_upcoming(path: Path = UPCOMING_PATH, *, timeout: float = 30.0) -> Path:
    """Download football-data.co.uk's coming fixtures with prices."""
    import httpx

    response = httpx.get(
        UPCOMING_URL, follow_redirects=True, timeout=timeout, headers={"User-Agent": "fplass"}
    )
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path


def coming_round(con, season: str, gameweek: int, upcoming: pd.DataFrame) -> pd.DataFrame:
    """The gameweek's fixtures that the market has priced, with its expected goals.

    Matches are paired by club (each pairing is played once at each ground a season), so prices
    for any other round in the file are ignored.
    """
    league = upcoming[upcoming.iloc[:, 0].astype(str).str.strip() == LEAGUE]
    if league.empty:
        return pd.DataFrame(columns=["fixture_id", "xg_home", "xg_away"])
    priced = with_rates(market_probabilities(league))
    fixtures = con.execute(
        """
        SELECT f.fixture_id, th.code AS home_code, ta.code AS away_code
        FROM fixtures f
        JOIN teams th ON th.season = f.season AND th.team_id = f.team_h
        JOIN teams ta ON ta.season = f.season AND ta.team_id = f.team_a
        WHERE f.season = ? AND f.event = ?
        """,
        [season, gameweek],
    ).fetchdf()
    joined = fixtures.merge(priced, on=["home_code", "away_code"], how="inner")
    joined = joined.dropna(subset=["market_home", "market_away"])
    return pd.DataFrame({
        "fixture_id": joined["fixture_id"].astype(int),
        "xg_home": calibrated(joined["market_home"].to_numpy(float)),
        "xg_away": calibrated(joined["market_away"].to_numpy(float)),
    })


def live_fixture_xg(
    con, season: str, gameweek: int, *, path: Path = UPCOMING_PATH, download: bool = True
) -> tuple[pd.DataFrame | None, str]:
    """The coming round's market goals for the advisor, and a note on what was used.

    Never raises: without the file or its prices the projection keeps the team model's goals.
    """
    try:
        if download:
            fetch_upcoming(path)
        upcoming = pd.read_csv(path, encoding="latin-1")
    except Exception as error:  # noqa: BLE001 - the plan must not fail for want of odds
        return None, f"Betting odds unavailable ({type(error).__name__}); team model's goals used."
    rates = coming_round(con, season, gameweek, upcoming)
    total = con.execute(
        "SELECT count(*) FROM fixtures WHERE season = ? AND event = ?", [season, gameweek]
    ).fetchone()[0]
    if rates.empty:
        return None, (
            f"No betting odds for GW{gameweek} yet; team model's goals used. They are usually "
            "published a few days before the round."
        )
    return rates, (
        f"GW{gameweek} expected goals from the betting market for {len(rates)} of {total} "
        "fixtures; later weeks from the team model."
    )
