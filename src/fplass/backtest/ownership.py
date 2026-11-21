"""Does the crowd's ownership know something the projection doesn't? Nine seasons, held out.

Across every replayed deadline, likely starters owned by under 1% of managers scored 7% below
the projection and those owned by 30% or more 6% above it, in all nine seasons, at every level
of projected points. Ownership at a deadline is public and known before it, so it is a fair
input. This module asks whether it *improves* the projection out of sample, the bar any layer
must clear before the planner sees it.

The layer is a multiplier on a player's projected points for each horizon ``h`` (0 is the
deadline's own gameweek)::

    adjusted = ep * exp(b0[h] + b1[h] * log(share + FLOOR_SHARE))

``share`` is the fraction of managers holding the player at the deadline. The coefficients are
fitted by least squares on every other season and scored on the held-out one, against the
baseline of the projection rescaled the same way (``ep * exp(b0[h])``), so the test credits
ownership, not a recalibration of the level.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import spearmanr

from ..paths import PANEL
from .panel import PANEL_VERSION, season_gameweeks

log = logging.getLogger(__name__)

FLOOR_SHARE = 0.001  # a tenth of a percent: below it ownership is noise
HORIZONS = 8
TOP_N = 30
MIN_P_FULL = 0.1  # rows the test is about: players with a real chance of playing
ADJUSTED_VERSION = f"{PANEL_VERSION}own"


def load_rows(
    con, season: str, *, version: str = PANEL_VERSION, panel_dir: Path = PANEL
) -> pd.DataFrame:
    """Every (deadline, player, target) of a season's panel with ownership and the outcome."""
    path = panel_dir / f"{season}.{version}.parquet"
    panel = con.execute(
        "SELECT as_of_gw, element, target_gw, sum(ep_mean) AS ep, max(p_full) AS p_full "
        "FROM read_parquet(?) GROUP BY 1, 2, 3",
        [str(path)],
    ).fetchdf()
    calendar = season_gameweeks(con, season)
    position = {gw: i for i, gw in enumerate(calendar)}
    panel["h"] = panel["target_gw"].map(position) - panel["as_of_gw"].map(position)
    panel = panel[panel["h"].between(0, HORIZONS - 1)]

    week = con.execute(
        """
        WITH g AS (
            SELECT gw, element, max(selected) AS selected, sum(total_points) AS points
            FROM player_gw WHERE season = ? GROUP BY 1, 2
        )
        SELECT gw, element, selected, points,
               selected / (sum(selected) OVER (PARTITION BY gw) / 15.0) AS share
        FROM g
        """,
        [season],
    ).fetchdf()
    owned = week[["gw", "element", "share"]].rename(columns={"gw": "as_of_gw"})
    outcome = week[["gw", "element", "points"]].rename(columns={"gw": "target_gw"})
    rows = panel.merge(owned, on=["as_of_gw", "element"], how="left").merge(
        outcome, on=["target_gw", "element"], how="left"
    )
    rows["share"] = rows["share"].fillna(0.0)
    rows["points"] = rows["points"].fillna(0.0)
    rows.insert(0, "season", season)
    return rows


def _features(frame: pd.DataFrame) -> np.ndarray:
    return np.log(frame["share"].to_numpy(float) + FLOOR_SHARE)


def _fit_one(ep: np.ndarray, x: np.ndarray | None, points: np.ndarray) -> np.ndarray:
    """Least-squares coefficients of ``points ~ ep * exp(b0 + b1 x)`` (b1 absent without x)."""

    def residuals(beta: np.ndarray) -> np.ndarray:
        lift = beta[0] + (beta[1] * x if x is not None else 0.0)
        return ep * np.exp(lift) - points

    start = np.zeros(2 if x is not None else 1)
    return least_squares(residuals, start, method="lm").x


@dataclass(slots=True)
class Layer:
    """Per-horizon coefficients: ``level`` alone (the baseline) and ``with_share``."""

    level: dict[int, float]
    with_share: dict[int, tuple[float, float]]

    def baseline(self, frame: pd.DataFrame) -> np.ndarray:
        b0 = frame["h"].map(self.level).to_numpy(float)
        return frame["ep"].to_numpy(float) * np.exp(b0)

    def adjusted(self, frame: pd.DataFrame) -> np.ndarray:
        b0 = frame["h"].map({h: c[0] for h, c in self.with_share.items()}).to_numpy(float)
        b1 = frame["h"].map({h: c[1] for h, c in self.with_share.items()}).to_numpy(float)
        return frame["ep"].to_numpy(float) * np.exp(b0 + b1 * _features(frame))


def fit(rows: pd.DataFrame) -> Layer:
    usable = rows[(rows["p_full"] >= MIN_P_FULL) & (rows["ep"] > 0)]
    level, with_share = {}, {}
    for h, group in usable.groupby("h"):
        ep = group["ep"].to_numpy(float)
        points = group["points"].to_numpy(float)
        level[int(h)] = float(_fit_one(ep, None, points)[0])
        b = _fit_one(ep, _features(group), points)
        with_share[int(h)] = (float(b[0]), float(b[1]))
    return Layer(level=level, with_share=with_share)


def _lift(pred: np.ndarray, points: np.ndarray) -> float:
    order = np.argsort(-pred)[:TOP_N]
    mean = points.mean()
    return float(points[order].mean() / mean) if mean > 0 else float("nan")


def score(frame: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """RMSE over the rows, and Spearman and top-30 lift averaged over the deadlines."""
    frame = frame.assign(pred=pred)
    rmse = float(np.sqrt(np.mean((frame["pred"] - frame["points"]) ** 2)))
    ranks, lifts = [], []
    for _, week in frame.groupby("as_of_gw"):
        if len(week) < TOP_N:
            continue
        ranks.append(spearmanr(week["pred"], week["points"]).statistic)
        lifts.append(_lift(week["pred"].to_numpy(), week["points"].to_numpy(float)))
    return {"rmse": rmse, "spearman": float(np.nanmean(ranks)), "lift": float(np.nanmean(lifts))}


def held_out(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Layer]]:
    """Leave one season out: fit on the rest, score the baseline and the layer on it."""
    results, layers = [], {}
    for season in sorted(rows["season"].unique()):
        layer = fit(rows[rows["season"] != season])
        layers[season] = layer
        test = rows[(rows["season"] == season) & (rows["p_full"] >= MIN_P_FULL)]
        for h, group in test.groupby("h"):
            for variant, pred in (("baseline", layer.baseline(group)),
                                  ("ownership", layer.adjusted(group))):
                results.append({"season": season, "h": int(h), "variant": variant,
                                **score(group, pred), "b1": layer.with_share[int(h)][1]})
    return pd.DataFrame(results), layers


def paired(results: pd.DataFrame, h: int = 0) -> pd.DataFrame:
    """Per metric at one horizon: the mean gain of the layer, its SE over seasons, seasons up."""
    at = results[results["h"] == h].pivot(index="season", columns="variant")
    rows = []
    for metric, sign in (("rmse", -1), ("spearman", 1), ("lift", 1)):
        gain = sign * (at[(metric, "ownership")] - at[(metric, "baseline")])
        rows.append({
            "metric": metric,
            "baseline": at[(metric, "baseline")].mean(),
            "ownership": at[(metric, "ownership")].mean(),
            "gain": gain.mean(),
            "se": gain.std(ddof=1) / np.sqrt(len(gain)),
            "seasons_up": int((gain > 0).sum()),
            "seasons": len(gain),
        })
    return pd.DataFrame(rows)


def verdict(row) -> str:
    """Two SEs and three seasons in four, the bar the study's signal test uses."""
    if row.gain > 2 * row.se and row.seasons_up >= 0.75 * row.seasons:
        return "signal"
    if row.gain < -2 * row.se:
        return "worse"
    return "no clear signal"


def bands(rows: pd.DataFrame, layers: dict[str, Layer], h: int = 0) -> pd.DataFrame:
    """Actual over predicted by ownership band, likely starters, before and after the layer."""
    out = []
    for season, layer in layers.items():
        test = rows[(rows["season"] == season) & (rows["h"] == h) & (rows["p_full"] >= 0.5)]
        out.append(test.assign(base=layer.baseline(test), adjusted=layer.adjusted(test)))
    frame = pd.concat(out)
    frame["band"] = pd.cut(frame["share"], [-1, 0.01, 0.05, 0.15, 0.30, 2],
                           labels=["<1%", "1-5%", "5-15%", "15-30%", "30%+"])
    table = frame.groupby("band", observed=True).agg(
        rows=("points", "size"), points=("points", "sum"), base=("base", "sum"),
        adjusted=("adjusted", "sum"),
    )
    table["before"] = table["points"] / table["base"]
    table["after"] = table["points"] / table["adjusted"]
    return table


def write_adjusted_panel(
    con, season: str, layer: Layer, *, panel_dir: Path = PANEL, version: str = ADJUSTED_VERSION
) -> Path:
    """The season's panel tilted by ownership, with the layer fitted without it.

    Each projection is multiplied by the layer over the baseline (``adjusted / baseline``), so
    only the tilt between owned and unowned players moves, not the overall level: a replay of
    this panel against panel.5 credits ownership alone. Only ``ep_mean`` matters to the replay;
    the quantiles are scaled by the same factor so the file stays self-consistent.
    """
    source = panel_dir / f"{season}.{PANEL_VERSION}.parquet"
    panel = con.execute("SELECT * FROM read_parquet(?)", [str(source)]).fetchdf()
    rows = load_rows(con, season, panel_dir=panel_dir)
    factor = rows.assign(adjusted=layer.adjusted(rows), base=layer.baseline(rows))
    factor["factor"] = np.where(factor["base"] > 0, factor["adjusted"] / factor["base"], 1.0)
    panel = panel.merge(
        factor[["as_of_gw", "element", "target_gw", "factor"]],
        on=["as_of_gw", "element", "target_gw"],
        how="left",
    )
    panel["factor"] = panel["factor"].fillna(1.0)
    for column in ("ep_mean", "ep_p10", "ep_p90"):
        panel[column] = panel[column] * panel["factor"]
    panel = panel.drop(columns=["factor"])
    panel["model_version"] = panel["model_version"].astype(str) + "+own"
    out = panel_dir / f"{season}.{version}.parquet"
    con.register("_adjusted", panel)
    try:
        con.execute(f"COPY _adjusted TO '{out}' (FORMAT PARQUET)")
    finally:
        con.unregister("_adjusted")
    return out


def report(results: pd.DataFrame, table: pd.DataFrame) -> str:
    lines = ["=== Crowd ownership as a projection layer, nine seasons, one held out at a time", ""]
    for h in sorted(results["h"].unique()):
        p = paired(results, int(h))
        b1 = results[(results["h"] == h) & (results["variant"] == "ownership")]["b1"]
        parts = [
            f"{r.metric} {r.baseline:.4f}->{r.ownership:.4f} ({verdict(r)}: {r.gain:+.4f}, "
            f"SE {r.se:.4f}, {r.seasons_up}/{r.seasons})"
            for r in p.itertuples()
        ]
        lines.append(f"h={h}  b1 {b1.mean():+.3f} (range {b1.min():+.3f} to {b1.max():+.3f})")
        lines += [f"    {part}" for part in parts]
    lines += ["", "Actual over predicted, likely starters, next gameweek, by ownership:",
              table.round(3).to_string()]
    return "\n".join(lines)
