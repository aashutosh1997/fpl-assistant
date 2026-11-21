"""Are the model's chances of big scores right? The whole distribution against history.

Every accuracy figure in the README is about the mean: the projection ranks players well
(Spearman 0.69 a week ahead) and its total is close (actual over projected 1.03). Mini-leagues
are decided by who returns, so the question that matters as much is whether a player given a
one-in-five chance of ten points scores ten one week in five. The panel keeps only a mean and
two quantiles per player, so this replays every deadline again for the deadline week alone and
keeps the probability of each score, from nothing (or less) to twenty and more.

Three checks follow, all on the same rows:

* **Calibration** of P(6+) — a return — and P(10+) — a haul — by probability bin, with the
  Brier skill against each position's base rate.
* **Spread.** A randomised PIT histogram, flat when the distributions are right, U-shaped when
  they are too narrow and humped when too wide; and how often a score falls below the
  predicted P10 or above the predicted P90, against how often the distribution says it should.
* **Captaincy.** At each deadline, among the fifteen highest means, the captain chosen by the
  mean, by P(10+) and by P90, scored on what each actually got, with the best of the fifteen
  for scale.

History records no injury flags, so a player who was out is projected from his form and the
order flow alone. The rows say whether the player played the gameweek before, so the flagged
cases can be told apart from the model's own error.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..ingest.sources import CURRENT_SEASON
from ..ingest.warehouse import connect
from ..paths import PANEL
from . import panel as panel_module

log = logging.getLogger(__name__)

TAILS = PANEL / "tails"
BUCKETS = 21  # bucket 0 is nothing or less, 1-19 the score itself, 20 is twenty or more
TOP = BUCKETS - 1
PMF = [f"p{k}" for k in range(BUCKETS)]
DEFAULT_DRAWS = 5_000
RETURN, HAUL = 6, 10
CAPTAIN_POOL = 15
STARTER = 0.5  # p_full at or above: likely to play an hour
PROBABILITY_BINS = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


# ------------------------------------------------------------------ building


def bucket_probabilities(points: np.ndarray) -> np.ndarray:
    """``(draws, players)`` points to ``(players, BUCKETS)`` probabilities, rows summing to 1."""
    clipped = np.clip(points, 0, TOP).astype(np.int64)
    n_draws, n_players = clipped.shape
    offsets = clipped + (np.arange(n_players) * BUCKETS)[None, :]
    counts = np.bincount(offsets.ravel(), minlength=n_players * BUCKETS)
    return counts.reshape(n_players, BUCKETS) / n_draws


def deadline_tails(
    con, context: panel_module.SeasonContext, gameweek: int, *, n_draws: int = DEFAULT_DRAWS
) -> pd.DataFrame:
    """One row per player for the deadline week: mean, chance of an hour, and the score pmf."""
    result, probabilities, player_matches = panel_module.simulate_deadline(
        con, context, gameweek, horizon=1, n_draws=n_draws
    )
    rows = panel_module.summarise(
        result, probabilities, player_matches, season=context.season, as_of_gw=gameweek
    )
    pmf = pd.DataFrame(bucket_probabilities(result.points[:, :, 0]), columns=PMF)
    pmf.insert(0, "element", result.elements)
    keep = ["season", "as_of_gw", "target_gw", "element", "p_full", "n_fixtures", "ep_mean"]
    return rows[keep].merge(pmf, on="element", how="left")


def played_gameweeks(con, season: str) -> set[int]:
    rows = con.execute("SELECT DISTINCT gw FROM player_gw WHERE season = ?", [season]).fetchall()
    return {int(r[0]) for r in rows}


def tails_path(season: str, out_dir: Path = TAILS) -> Path:
    return out_dir / f"{season}.parquet"


def build_season(season: str, *, n_draws: int = DEFAULT_DRAWS, out_dir: Path = TAILS) -> Path:
    """Every played deadline of one season, written to one parquet file."""
    con = connect(read_only=True)
    # One thread: DuckDB's parallel scans return rows in no fixed order, which reorders the
    # players the seeded draws are dealt to and makes two runs differ.
    con.execute("SET threads TO 1")
    try:
        context = panel_module.season_context(con, season)
        played = played_gameweeks(con, season)
        frames: list[pd.DataFrame] = []
        started = time.time()
        for gw in [g for g in context.gameweeks if g in played]:
            frames.append(deadline_tails(con, context, gw, n_draws=n_draws))
            log.info("%s GW%-2d tails (%.0fs elapsed)", season, gw, time.time() - started)
        rows = pd.concat(frames, ignore_index=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = tails_path(season, out_dir)
        con.register("_tail_rows", rows)
        con.execute(f"COPY _tail_rows TO '{path}' (FORMAT PARQUET)")
        con.unregister("_tail_rows")
        log.info("%s: %d rows -> %s", season, len(rows), path)
        return path
    finally:
        con.close()


def _season_task(args: tuple) -> str:
    season, n_draws, out_dir = args
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    logging.getLogger("fplass").setLevel(logging.WARNING)
    log.setLevel(logging.INFO)
    return str(build_season(season, n_draws=n_draws, out_dir=Path(out_dir)))


def build(
    seasons: list[str],
    *,
    n_draws: int = DEFAULT_DRAWS,
    workers: int = 1,
    refresh: bool = False,
    out_dir: Path = TAILS,
) -> list[Path]:
    """Build the seasons that have no file yet (the live season is always rebuilt)."""
    panel_module._single_threaded_environment()
    todo = [
        s for s in seasons
        if refresh or s == CURRENT_SEASON or not tails_path(s, out_dir).exists()
    ]
    tasks = [(s, n_draws, str(out_dir)) for s in todo]
    if workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            _season_task(task)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_season_task, tasks))
    return [tails_path(s, out_dir) for s in seasons if tails_path(s, out_dir).exists()]


# ------------------------------------------------------------------ scoring


def scored(con, paths: list[Path]) -> pd.DataFrame:
    """Tail rows joined to the score, the position, and whether the player played the week
    before."""
    files = ", ".join(f"'{p}'" for p in paths)
    return con.execute(
        f"""
        WITH actual AS (
            SELECT season, element, gw, sum(minutes) AS minutes, sum(total_points) AS total_points
            FROM player_gw GROUP BY season, element, gw
        ),
        seq AS (SELECT DISTINCT season, gw, gw_seq FROM player_gw_derived),
        before AS (
            SELECT a.season, a.element, s.gw_seq + 1 AS next_seq, a.minutes
            FROM actual a JOIN seq s ON s.season = a.season AND s.gw = a.gw
        )
        SELECT t.*, a.minutes, a.total_points, pl.element_type,
               coalesce(b.minutes, 0) > 0 AS played_before
        FROM read_parquet([{files}]) t
        JOIN actual a ON a.season = t.season AND a.element = t.element AND a.gw = t.target_gw
        JOIN players pl ON pl.season = t.season AND pl.element = t.element
        JOIN seq s ON s.season = t.season AND s.gw = t.target_gw
        LEFT JOIN before b
            ON b.season = t.season AND b.element = t.element AND b.next_seq = s.gw_seq
        WHERE pl.element_type BETWEEN 1 AND 4
        """
    ).fetchdf().assign(position=lambda f: f["element_type"].map(POSITIONS))


def chance_at_least(frame: pd.DataFrame, points: int) -> pd.Series:
    """The predicted P(score >= points), for 1 <= points <= TOP."""
    return frame[PMF[points:]].sum(axis=1)


def reliability(frame: pd.DataFrame, points: int, bins=PROBABILITY_BINS) -> pd.DataFrame:
    """Predicted against observed P(score >= points), by bin of the prediction."""
    predicted = chance_at_least(frame, points)
    observed = (frame["total_points"] >= points).astype(float)
    groups = pd.cut(predicted, bins=list(bins), include_lowest=True)
    table = (
        pd.DataFrame({"bin": groups, "predicted": predicted, "observed": observed})
        .groupby("bin", observed=True)
        .agg(n=("observed", "size"), predicted=("predicted", "mean"), observed=("observed", "mean"))
        .reset_index()
    )
    table["ratio"] = table["observed"] / table["predicted"]
    return table


def brier_skill(frame: pd.DataFrame, points: int, by: list[str] | None = None) -> pd.DataFrame:
    """Brier score of P(score >= points) and its skill against the position's base rate."""
    work = frame.assign(
        predicted=chance_at_least(frame, points),
        observed=(frame["total_points"] >= points).astype(float),
    )
    work["base"] = work.groupby("position")["observed"].transform("mean")
    work["sq"] = (work["predicted"] - work["observed"]) ** 2
    work["sq_base"] = (work["base"] - work["observed"]) ** 2
    keys = by or ["position"]
    out = work.groupby(keys).agg(
        n=("observed", "size"),
        predicted=("predicted", "mean"),
        observed=("observed", "mean"),
        brier=("sq", "mean"),
        brier_base=("sq_base", "mean"),
    )
    out["skill"] = 1 - out["brier"] / out["brier_base"]
    return out.reset_index()


def _cdf(frame: pd.DataFrame) -> np.ndarray:
    return np.cumsum(frame[PMF].to_numpy(), axis=1)


def pit(frame: pd.DataFrame, seed: int = 0, bins: int = 10) -> pd.Series:
    """Share of rows in each decile of the randomised PIT; 0.1 each when calibrated."""
    cdf = _cdf(frame)
    bucket = np.clip(frame["total_points"].to_numpy(), 0, TOP).astype(int)
    rows = np.arange(len(frame))
    upper = cdf[rows, bucket]
    lower = np.where(bucket > 0, cdf[rows, np.maximum(bucket - 1, 0)], 0.0)
    values = lower + np.random.default_rng(seed).random(len(frame)) * (upper - lower)
    counts = np.histogram(np.clip(values, 0, 1), bins=bins, range=(0, 1))[0]
    return pd.Series(counts / counts.sum(), index=[f"{i / bins:.1f}" for i in range(bins)])


def quantile_tails(frame: pd.DataFrame) -> pd.DataFrame:
    """How often a score falls below the predicted P10 or above the P90, against the forecast.

    Scores are whole numbers with most of the mass on 0-2, so the nominal 10% cannot be met
    exactly; the forecast column is what the distribution itself says the share should be.
    """
    cdf = _cdf(frame)
    q10 = (cdf >= 0.10).argmax(axis=1)
    q90 = (cdf >= 0.90).argmax(axis=1)
    rows = np.arange(len(frame))
    bucket = np.clip(frame["total_points"].to_numpy(), 0, TOP).astype(int)
    below_forecast = np.where(q10 > 0, cdf[rows, np.maximum(q10 - 1, 0)], 0.0)
    above_forecast = 1 - cdf[rows, q90]
    return pd.DataFrame(
        {
            "tail": ["below P10", "above P90"],
            "forecast": [below_forecast.mean(), above_forecast.mean()],
            "observed": [(bucket < q10).mean(), (bucket > q90).mean()],
        }
    )


def captaincy(frame: pd.DataFrame, pool: int = CAPTAIN_POOL) -> pd.DataFrame:
    """Actual points of the captain each rule picks from each deadline's ``pool`` best means."""
    work = frame.assign(
        haul=chance_at_least(frame, HAUL),
        p90=(_cdf(frame) >= 0.90).argmax(axis=1),
    )
    picks = []
    for (season, gw), group in work.groupby(["season", "as_of_gw"]):
        top = group.nlargest(pool, "ep_mean")
        picks.append(
            {
                "season": season,
                "as_of_gw": gw,
                "mean": top.loc[top["ep_mean"].idxmax(), "total_points"],
                "haul": top.loc[top["haul"].idxmax(), "total_points"],
                # Ties on a whole-number P90 are common: the mean breaks them.
                "p90": top.sort_values(["p90", "ep_mean"], ascending=False)["total_points"].iloc[0],
                "best": top["total_points"].max(),
            }
        )
    return pd.DataFrame(picks)


def captaincy_summary(picks: pd.DataFrame) -> pd.DataFrame:
    """Per season: average captain points by rule, and each rule's paired gain over the mean."""
    rows = []
    for season, group in [*picks.groupby("season"), ("all", picks)]:
        row = {"season": season, "deadlines": len(group)}
        for rule in ("mean", "haul", "p90", "best"):
            row[rule] = group[rule].mean()
        for rule in ("haul", "p90"):
            diff = group[rule] - group["mean"]
            row[f"{rule}_vs_mean"] = diff.mean()
            row[f"{rule}_se"] = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def report(frame: pd.DataFrame) -> tuple[str, dict[str, pd.DataFrame]]:
    """The printed summary and the tables behind it."""
    starters = frame[frame["p_full"] >= STARTER]
    played = starters[starters["played_before"]]
    tables: dict[str, pd.DataFrame] = {}
    lines = [
        f"{frame['season'].nunique()} seasons, {frame.groupby(['season', 'as_of_gw']).ngroups} "
        f"deadlines, {len(frame):,} player-weeks ({len(starters):,} likely starters, "
        f"p_full >= {STARTER})"
    ]
    for label, points in (("RETURN (6+)", RETURN), ("HAUL (10+)", HAUL)):
        for subset, rows in (("likely starters", starters), ("everyone", frame)):
            table = reliability(rows, points)
            tables[f"reliability_{points}_{subset.split()[0]}"] = table
            lines += ["", f"{label}, {subset}: predicted against observed by bin"]
            lines.append(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        skill = brier_skill(starters, points)
        tables[f"skill_{points}"] = skill
        lines += ["", f"{label}, likely starters: Brier skill against the position base rate"]
        lines.append(skill.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        split = brier_skill(starters, points, by=["played_before"])
        tables[f"skill_{points}_played"] = split
        lines.append(split.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    for subset, rows in (("likely starters", starters), ("likely starters who played", played)):
        shares = pit(rows)
        tables[f"pit_{subset.replace(' ', '_')}"] = shares.rename("share").to_frame()
        lines += ["", f"PIT deciles, {subset} (0.100 each when the spread is right)"]
        lines.append("  " + "  ".join(f"{v:.3f}" for v in shares))
        quantiles = quantile_tails(rows)
        tables[f"quantiles_{subset.replace(' ', '_')}"] = quantiles
        lines.append(quantiles.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    summary = captaincy_summary(captaincy(frame))
    tables["captaincy"] = summary
    lines += [
        "",
        f"CAPTAINCY: actual points of the pick among each deadline's {CAPTAIN_POOL} best means "
        "(haul = highest P(10+), p90 = highest P90, best = the top scorer, for scale)",
        summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"),
    ]
    return "\n".join(lines), tables
