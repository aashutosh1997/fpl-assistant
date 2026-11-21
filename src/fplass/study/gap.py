"""How far behind real managers is the model, and where does it lose?

The replay's paper manager scores about 2,275 a season, and the README called that "a good human
season" with nothing behind it. This puts it against the managers the crawl has read, the same
way on both sides: points net of hits, then what the hits cost, what the armband added, what was
left on the bench, and the rest (the eleven that played, substitutes and Bench Boost included).

Two comparisons:

* **This season**, gameweek by gameweek up to the last finished one: the paper manager replayed
  on the study panel against last season's top 10k and 50k, today's top 10k (who are chosen by
  these results, so describe the leaders rather than judge anyone), the mini-leagues and you,
  with the overall rank its total would hold.
* **Past seasons**, from every crawled manager's record of final totals and ranks: each
  replayed season's points-to-rank curve, the paper manager's rank on it, and what the top 10k
  and 100k took.

The study panel has no injury flags (history never recorded them), so the paper manager plays
this season slightly handicapped against the live model; its decisions are otherwise the
planner's own.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import manager as manager_module
from ..backtest.panel import PANEL_VERSION
from ..optimise.policy import PolicyConfig
from ..paths import BACKTEST
from .missed import study_panel_path
from .store import OVERALL_LEAGUE, attach_managers

log = logging.getLogger(__name__)

HIT_COST = 4
DEEP_RANKS = (300_000, 500_000, 750_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000,
              4_000_000, 6_000_000)
COHORT_LABELS = {
    "prior10k": "last season top 10k",
    "prior50k": "last season top 50k",
    "now": "top 10k today (hindsight)",
    "league": "your mini-leagues",
    "us": "you",
}
COMPONENTS = ("total", "gross", "hits", "captain", "bench", "squad")
# A cohort's captain split is shown only when this share of it had picks read every week.
CAPTAIN_COVERAGE = 0.5


# ------------------------------------------------------------------ the rank curve


def rank_curve(points: np.ndarray, ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A monotone points-to-rank curve: more points, never a worse rank.

    Fitted on log rank, since ranks run from one to millions and a curve fitted on rank itself
    would be all tail. An isotonic fit is a staircase, which cannot be read backwards (a flat
    step is many totals at one rank), so each step is replaced by its midpoint: the curve
    returned falls strictly, as sorted totals and the fitted rank at each.
    """
    from sklearn.isotonic import IsotonicRegression

    points, ranks = np.asarray(points, float), np.asarray(ranks, float)
    keep = np.isfinite(points) & np.isfinite(ranks) & (ranks > 0)
    x, y = points[keep], np.log(ranks[keep])
    if len(x) == 0:
        return np.array([]), np.array([])
    grid = np.unique(x)
    fitted = IsotonicRegression(increasing=False).fit(x, y).predict(grid)
    steps = pd.DataFrame({"x": grid, "y": fitted}).groupby("y", sort=False)["x"].mean()
    steps = steps.sort_values()
    return steps.to_numpy(), np.exp(steps.index.to_numpy())


def implied_rank(curve: tuple[np.ndarray, np.ndarray], points: float) -> float:
    """The rank a total would hold, NaN outside the range the curve has seen."""
    grid, ranks = curve
    if len(grid) == 0 or points < grid[0] or points > grid[-1]:
        return float("nan")
    return float(np.exp(np.interp(points, grid, np.log(ranks))))


def points_at_rank(curve: tuple[np.ndarray, np.ndarray], rank: float) -> float:
    """The total that held a given rank: the curve read the other way."""
    grid, ranks = curve
    if len(grid) == 0 or rank < ranks.min() or rank > ranks.max():
        return float("nan")
    # Ranks fall as points rise, so reverse both to interpolate on an increasing axis.
    return float(np.interp(np.log(rank), np.log(ranks[::-1]), grid[::-1]))


def weighted_percentile_of(values: np.ndarray, weights: np.ndarray, x: float) -> float:
    """Share of the (weighted) population below ``x``, ties counted half."""
    total = weights.sum()
    if total <= 0:
        return float("nan")
    below = weights[values < x].sum() + 0.5 * weights[values == x].sum()
    return float(below / total)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cumulative = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, cumulative, v))


# ------------------------------------------------------------------ this season


def paper_manager(con, season: str, last_gw: int) -> pd.DataFrame:
    """The planner replayed on this season's study panel, one row per gameweek."""
    source = study_panel_path(season)
    if not source.exists():
        raise FileNotFoundError(f"no study panel at {source}; run `fpl study panel` first")
    replay = manager_module.replay_season(con, season, source=source, max_gameweek=last_gw)
    return replay.trace()


def paper_components(trace: pd.DataFrame) -> dict[str, float]:
    """The paper manager's season so far, split the same way as a real manager's."""
    gross = float(trace["raw_points"].sum())
    captain = float(trace["captain_points"].sum())
    return {
        "total": float(trace["points"].sum()),
        "gross": gross,
        "hits": HIT_COST * float(trace["hits"].sum()),
        "captain": captain,
        "bench": float(trace["bench_points"].sum()),
        "squad": gross - captain,
    }


def manager_components(con, season: str, last_gw: int) -> pd.DataFrame:
    """Every crawled manager's season so far, by component.

    ``captain`` is the armband's extra copy (two under a Triple Captain), passing to the vice
    when the captain did not play, and is left missing for managers whose picks were not read
    for every week. ``bench`` is what was left on the bench, so nothing in a Bench Boost week.
    """
    attach_managers(con)
    return con.execute(
        """
        WITH weeks AS (
            SELECT entry,
                   sum(points) AS gross,
                   sum(event_transfers_cost) AS hits,
                   sum(CASE WHEN chip = 'bboost' THEN 0 ELSE points_on_bench END) AS bench,
                   max(CASE WHEN gw = ? THEN total_points END) AS total,
                   max(CASE WHEN gw = ? THEN overall_rank END) AS rank,
                   count(*) AS weeks
            FROM m.manager_gw WHERE season = ? AND gw <= ?
            GROUP BY entry
        ),
        scores AS (
            SELECT element, gw, sum(total_points) AS points, sum(minutes) AS minutes
            FROM player_gw WHERE season = ? GROUP BY element, gw
        ),
        armband AS (
            SELECT p.entry, p.gw,
                   max(CASE WHEN p.is_captain THEN p.multiplier END) AS multiplier,
                   max(CASE WHEN p.is_captain THEN coalesce(s.minutes, 0) END) AS c_minutes,
                   max(CASE WHEN p.is_captain THEN coalesce(s.points, 0) END) AS c_points,
                   max(CASE WHEN p.is_vice_captain THEN coalesce(s.minutes, 0) END) AS v_minutes,
                   max(CASE WHEN p.is_vice_captain THEN coalesce(s.points, 0) END) AS v_points
            FROM m.manager_picks p
            LEFT JOIN scores s ON s.element = p.element AND s.gw = p.gw
            WHERE p.season = ? AND p.gw <= ?
            GROUP BY p.entry, p.gw
        ),
        captains AS (
            SELECT entry, count(*) AS pick_weeks,
                   sum((coalesce(multiplier, 2) - 1) * CASE
                       WHEN c_minutes > 0 THEN c_points
                       WHEN v_minutes > 0 THEN v_points
                       ELSE 0 END) AS captain
            FROM armband GROUP BY entry
        )
        SELECT w.entry, w.total, w.rank, w.gross, w.hits, w.bench, w.weeks,
               CASE WHEN c.pick_weeks = w.weeks THEN c.captain END AS captain
        FROM weeks w LEFT JOIN captains c ON c.entry = w.entry
        WHERE w.total IS NOT NULL
        """,
        [last_gw, last_gw, season, last_gw, season, season, last_gw],
    ).fetchdf().assign(squad=lambda f: f["gross"] - f["captain"])


def cohort_members(con, season: str, last_gw: int, me: int | None) -> pd.DataFrame:
    """(cohort, entry, weight) for the cohorts compared, membership read at the last week."""
    from .cohorts import memberships

    members = memberships(con, season, [last_gw], me=me)
    return members[members["cohort"].isin(COHORT_LABELS)][["cohort", "entry", "weight"]]


def deep_standings(client, ranks=DEEP_RANKS) -> pd.DataFrame:
    """(total, rank) read from the overall standings at a few deep ranks.

    Only meaningful between gameweeks, when the standings' totals are the last finished
    gameweek's; the caller checks that.
    """
    rows = []
    for rank in ranks:
        page = rank // 50 + 1
        try:
            payload = client.league_standings(OVERALL_LEAGUE, page)
        except Exception as error:  # a page beyond the last manager, or a refusal
            log.warning("standings page %d: %s", page, error)
            continue
        for row in (payload.get("standings") or {}).get("results") or []:
            rows.append({"total": row.get("total"), "rank": row.get("rank")})
    return pd.DataFrame(rows, columns=["total", "rank"])


def season_table(
    paper: dict[str, float],
    managers: pd.DataFrame,
    members: pd.DataFrame,
    curve: tuple[np.ndarray, np.ndarray],
    average: float | None = None,
) -> pd.DataFrame:
    """The paper manager beside each cohort: weighted means, its percentile, implied rank.

    ``average`` is FPL's own average score summed over the gameweeks, every manager counted.
    """
    rows = [
        {"who": "paper manager (the model)", "managers": 1, **paper,
         "rank": implied_rank(curve, paper["total"]), "paper_percentile": np.nan}
    ]
    if average is not None:
        rows.append(
            {"who": "every manager (FPL average)", "total": average,
             "rank": implied_rank(curve, average), "paper_percentile": np.nan}
        )
    for cohort, label in COHORT_LABELS.items():
        # Captain and squad are averaged over the managers whose picks were read every week,
        # the rest over everyone; total = gross - hits holds for any subset.
        chosen = members[members["cohort"] == cohort].merge(managers, on="entry")
        if chosen.empty:
            continue
        weights = chosen["weight"].to_numpy(float)
        row = {"who": label, "managers": len(chosen),
               "with_captain": int(chosen["captain"].notna().sum())}
        for column in COMPONENTS:
            valid = chosen[column].notna().to_numpy()
            values = chosen[column].to_numpy(float)
            row[column] = (
                float(np.average(values[valid], weights=weights[valid])) if valid.any() else np.nan
            )
        if row["with_captain"] < CAPTAIN_COVERAGE * len(chosen):
            row["captain"] = row["squad"] = np.nan
        row["rank"] = weighted_quantile(
            chosen["rank"].to_numpy(float), weights, 0.5
        )
        row["paper_percentile"] = weighted_percentile_of(
            chosen["total"].to_numpy(float), weights, paper["total"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ past seasons


def season_name(season: str) -> str:
    """'2024-25' -> '2024/25', the form entry history's ``past`` uses."""
    return season.replace("-", "/")


def paper_seasons(rules: str = "season", out_dir: Path = BACKTEST) -> pd.DataFrame:
    """The paper manager's season totals from the default replay's traces.

    ``rules="season"`` reads the replay played under each season's own chips and transfer
    economy (``fpl backtest manager --config rules=season``), the only fair comparison with
    real managers' totals. ``"current"`` reads the tuning replay, played under 2026-27's rules.
    """
    config = PolicyConfig(rules=rules)
    tag = manager_module.run_tag(manager_module.POLICY_CURRENT, config, PANEL_VERSION)
    paths = sorted(out_dir.glob(f"manager_{tag}_20*.csv"))
    rows = [manager_module.summary_from_trace(p) for p in paths]
    columns = ["season", "points", "hits", "captain_points"]
    return pd.DataFrame(rows)[columns] if rows else pd.DataFrame(columns=columns)


def past_table(con, paper: pd.DataFrame) -> pd.DataFrame:
    """Per replayed season: the paper manager's rank, and what the top 10k and 100k took."""
    attach_managers(con)
    tables = {r[0] for r in con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE database_name = 'm'"
    ).fetchall()}
    if "manager_past" not in tables:
        return pd.DataFrame()
    past = con.execute(
        "SELECT season_name, total_points, rank FROM m.manager_past "
        # FPL's past rows hold a few broken records: rank 0, or totals of -6,505.
        "WHERE total_points > 0 AND rank > 0"
    ).fetchdf()
    rows = []
    for row in paper.itertuples():
        seen = past[past["season_name"] == season_name(row.season)]
        if len(seen) < 50:
            continue
        curve = rank_curve(seen["total_points"].to_numpy(float), seen["rank"].to_numpy(float))
        rows.append(
            {
                "season": row.season,
                "managers": len(seen),
                "deepest": int(seen["rank"].max()),
                "paper_points": int(row.points),
                "paper_rank": implied_rank(curve, row.points),
                "top10k_points": points_at_rank(curve, 10_000),
                "top100k_points": points_at_rank(curve, 100_000),
                "top1m_points": points_at_rank(curve, 1_000_000),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["behind_top10k"] = out["paper_points"] - out["top10k_points"]
    return out


# ------------------------------------------------------------------ the report


def _rank_text(rank: float) -> str:
    if not np.isfinite(rank):
        return "beyond the curve"
    if rank >= 1_000_000:
        return f"{rank / 1e6:.1f}M"
    return f"{rank / 1e3:.0f}k" if rank >= 1_000 else f"{rank:.0f}"


def format_report(
    season: str,
    last_gw: int,
    table: pd.DataFrame,
    trace: pd.DataFrame,
    past: pd.DataFrame,
) -> str:
    lines = [
        f"=== The model against real managers, {season} GW1-{last_gw} ===",
        "Per manager, points over the season so far: total is net of hits; captain the armband's",
        "extra copy; bench what was left on it; squad the rest (the eleven that played, subs and",
        "Bench Boost included). Cohort figures are weighted means; rank the median overall rank,",
        "and for the paper manager the rank its total holds now.",
        "",
    ]
    shown = table.copy()
    shown["rank"] = shown["rank"].map(_rank_text)
    shown["paper_percentile"] = shown["paper_percentile"].map(
        lambda v: "" if not np.isfinite(v) else f"{v:.0%}"
    )
    shown = shown.rename(columns={"paper_percentile": "model beats"})
    lines.append(shown.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    cohorts = table[table["with_captain"].notna()] if "with_captain" in table else table.iloc[:0]
    if not cohorts.empty and cohorts["captain"].isna().any():
        lines += [
            "",
            "Captain and squad are blank where under half of a cohort had picks read every week",
            "(the crawl reads squads from transfers, and picks only to check them).",
        ]
    paper = table.iloc[0]
    for label in ("last season top 10k", "top 10k today (hindsight)"):
        match = table[table["who"] == label]
        if match.empty:
            continue
        other = match.iloc[0]
        gap = {c: paper[c] - other[c] for c in ("total", "gross", "squad", "captain", "hits",
                                               "bench")}
        split = (
            f"squad {gap['squad']:+.1f}, captain {gap['captain']:+.1f}"
            if np.isfinite(gap["captain"])
            else f"points before hits {gap['gross']:+.1f}"
        )
        lines += [
            "",
            f"Against {label}: {gap['total']:+.1f} in total = {split}, hits {-gap['hits']:+.1f} "
            f"(bench left unused {gap['bench']:+.1f}, not in the total)",
        ]

    chips = ", ".join(f"{r.chip} GW{r.gameweek}" for r in trace.itertuples() if r.chip)
    lines += ["", f"Paper manager chips so far: {chips or 'none'}"]

    if past.empty:
        lines += [
            "",
            "PAST SEASONS: nothing to compare. They need the past-season records (`fpl study "
            "crawl` reads them) and the replay under each season's own rules (`fpl backtest "
            "manager --panel-version panel.5 --config rules=season`).",
        ]
    else:
        shown = past.copy()
        shown["paper_rank"] = shown["paper_rank"].map(_rank_text)
        lines += [
            "",
            "PAST SEASONS: the paper manager, playing each season under its own chips and",
            "transfer rules, placed on that season's points-to-rank curve, which is built from",
            "every crawled manager's final totals (managers = records that season).",
            shown.to_string(index=False, float_format=lambda v: f"{v:.0f}"),
        ]
    return "\n".join(lines)
