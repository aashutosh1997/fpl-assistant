"""Personas: the most consistent managers' transfers, the model's verdict, and a model of the choice.

Three questions, answered on this season's decisions only (FPL deletes a season's picks and
transfers when the next one starts, so no earlier season's are available to anyone):

Does the model back them?
    Every net transfer outside a Wildcard or Free Hit, scored as :mod:`missed` scores the
    cohorts': the model's eight-week gain, where the buy ranks among the affordable players of
    the position, how often it is the model's own pick, and the actual gain against the model's
    pick over the same four weeks.
Can the choices be predicted?
    A conditional logit over the affordable players of the sold player's position (the buy) and
    over the squad (the sale), on eight things a manager can see at the deadline. Fitted on the
    elite pool and scored on gameweeks it did not see.
Is there a personality, or several?
    A model tuned to each manager, shrunk toward the pool's, scored on that manager's held-out
    weeks against the pool's; and a mixture of K styles against one, on held-out weeks.

The elite pool is the managers who finished four or more of the last six seasons inside the top
50,000, chosen on past seasons alone so this season's results cannot select them. They are found
only among the crawled managers: inside the top 250,000 when the crawl first read them (a
quarter of those below the top 10,000, so a band manager stands for four), or inside the top
10,000 since. A veteran having a bad season below that is missed.

Named managers (``fpl study persona --add``) are read whatever their rank, every gameweek's squad
included. Before each deadline their likely sale and buy is logged to
``data/snapshots/personas/<season>_predictions.csv`` and scored once the deadline has passed, so
the persona builds a track record rather than a claim. Their decisions are archived beside it,
small enough to commit every week.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..paths import SNAPSHOTS
from . import missed as missed_module
from .store import attach_managers

log = logging.getLogger(__name__)

PERSONAS = SNAPSHOTS / "personas"
PAST_SEASONS = 6
ELITE_RANK = 50_000
ELITE_SEASONS = 4
TIER_RANK = 10_000
SQUAD_CHIPS = ("wildcard", "freehit")

BUY_FEATURES = (
    "model_8w", "model_next", "form_4", "minutes_4", "price", "owned_pct", "crowd_in_pct",
    "price_rise_3w",
)
SALE_FEATURES = (
    "model_8w", "model_next", "form_4", "minutes_4", "price", "owned_pct", "crowd_out_pct",
    "price_rise_3w", "flagged",
)
FEATURE_LABELS = {
    "model_8w": "model, 8 weeks",
    "model_next": "model, next week",
    "form_4": "points, last 4",
    "minutes_4": "minutes, last 4",
    "price": "price",
    "owned_pct": "ownership",
    "crowd_in_pct": "bought this week",
    "crowd_out_pct": "sold this week",
    "price_rise_3w": "price rise, 3 weeks",
    "flagged": "flagged",
}
VARIANTS = {
    "the model's 8 weeks": ("model_8w",),
    "+ its next week": ("model_8w", "model_next"),
    "the crowd only": ("owned_pct", "crowd"),
    "all but this week's crowd": "no_crowd",
    "all (the elite style)": "all",
}


# ------------------------------------------------------------------------------- who is who


def past_season_names(season: str, n: int = PAST_SEASONS) -> list[str]:
    """'2026-27' -> ['2020/21', ..., '2025/26'], the form entry history's ``past`` uses."""
    start = int(season[:4])
    return [f"{y}/{str(y + 1)[-2:]}" for y in range(start - n, start)]


def _has_table(con, name: str) -> bool:
    return bool(
        con.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE database_name = 'm' AND table_name = ?",
            [name],
        ).fetchone()[0]
    )


def past_records(con, season: str) -> pd.DataFrame:
    """Each crawled manager's last six seasons: finishes inside the top 10k and 50k, points."""
    names = past_season_names(season)
    frame = con.execute(
        f"""
        SELECT entry, count(*) AS seasons,
               sum(CAST(rank <= {TIER_RANK} AS INTEGER)) AS top10k,
               sum(CAST(rank <= {ELITE_RANK} AS INTEGER)) AS top50k,
               sum(total_points) AS points
        FROM m.manager_past
        WHERE season_name IN ({", ".join("?" for _ in names)})
        GROUP BY entry
        """,
        names,
    ).fetchdf()
    return frame.set_index("entry")


def elite_pool(con, season: str, records: pd.DataFrame | None = None) -> pd.DataFrame:
    """Ranked managers (top pages or the sampled band) with 4+ of 6 seasons in the top 50k."""
    records = past_records(con, season) if records is None else records
    entries = con.execute(
        "SELECT entry, source, weight FROM m.manager_entries WHERE season = ? "
        "AND source IN ('top', 'band')",
        [season],
    ).fetchdf()
    chosen = records.index[records["top50k"] >= ELITE_SEASONS]
    pool = entries[entries["entry"].isin(chosen)].copy()
    pool["top10k"] = pool["entry"].map(records["top10k"]).astype(int)
    return pool.reset_index(drop=True)


def named_managers(con, season: str) -> pd.DataFrame:
    """The managers followed by name, with a label where one was given."""
    if not _has_table(con, "manager_named"):
        return pd.DataFrame(columns=["entry", "label", "weight"])
    frame = con.execute(
        "SELECT n.entry, n.label FROM m.manager_named n "
        "JOIN m.manager_entries e ON e.entry = n.entry AND e.season = ? ORDER BY n.entry",
        [season],
    ).fetchdf()
    frame["label"] = frame["label"].fillna(frame["entry"].astype(str))
    frame["weight"] = 1.0
    return frame


# ------------------------------------------------------------------------------- features


def feature_table(
    con,
    inputs: missed_module.Inputs,
    *,
    live: pd.DataFrame | None = None,
    live_gw: int | None = None,
    total_players: float | None = None,
) -> pd.DataFrame:
    """Every player's features at every deadline, indexed by (gw, element).

    All are known at the deadline except this week's transfers by every manager, which are
    visible as they happen; a variant leaves them out. ``live`` supplies them for a deadline
    still to come (``transfers_in_event`` and ``transfers_out_event`` from bootstrap-static).
    """
    season = inputs.season
    rows = con.execute(
        "SELECT gw, element, sum(total_points) AS pts, sum(minutes) AS minutes, "
        "any_value(selected) AS selected, any_value(transfers_in) AS tin, "
        "any_value(transfers_out) AS tout, any_value(value) AS value "
        "FROM player_gw WHERE season = ? GROUP BY 1, 2",
        [season],
    ).fetchdf()
    next_week = con.execute(
        "SELECT as_of_gw AS gw, element, max(ep_mean) AS ep FROM read_parquet(?) "
        "WHERE season = ? AND target_gw = as_of_gw GROUP BY 1, 2",
        [str(missed_module.study_panel_path(season)), season],
    ).fetchdf().set_index(["gw", "element"])["ep"]

    def wide(column: str, fill: float | None = 0.0) -> pd.DataFrame:
        table = rows.pivot(index="element", columns="gw", values=column)
        return table.fillna(fill) if fill is not None else table

    points, minutes = wide("pts"), wide("minutes")
    owned, value = wide("selected", None).ffill(axis=1), wide("value", None).ffill(axis=1)
    bought, sold = wide("tin"), wide("tout")
    managers = rows.groupby("gw")["selected"].sum() / 15.0
    if live is not None and live_gw is not None:
        bought[live_gw] = live["transfers_in_event"].astype(float)
        sold[live_gw] = live["transfers_out_event"].astype(float)
        managers.loc[live_gw] = float(total_players or managers.iloc[-1])

    elements = pd.Index(inputs.players.index, name="element")
    prices = inputs.prices.set_index(["gw", "element"])["price"]
    flags = (
        inputs.flags.set_index(["gw", "element"])["flagged"].astype(float)
        if not inputs.flags.empty
        else pd.Series(dtype=float)
    )
    frames = []
    for gw in inputs.deadlines:
        before = [g for g in range(gw - 4, gw) if g in points.columns]
        f = pd.DataFrame(index=elements)
        try:
            f["model_8w"] = inputs.values.xs(gw, level="gw")["ep_h"].reindex(elements).fillna(0.0)
        except KeyError:
            f["model_8w"] = 0.0
        f["model_next"] = next_week.xs(gw, level="gw").reindex(elements).fillna(0.0) if gw in next_week.index.get_level_values(0) else 0.0
        f["form_4"] = points.reindex(index=elements, columns=before).fillna(0.0).sum(axis=1) if before else 0.0
        f["minutes_4"] = (
            minutes.reindex(index=elements, columns=before).fillna(0.0).sum(axis=1) / (90.0 * len(before))
            if before
            else 0.0
        )
        f["price"] = prices.xs(gw, level="gw").reindex(elements) / 10.0 if gw in prices.index.get_level_values(0) else np.nan
        if gw - 1 in owned.columns and gw - 1 in managers.index:
            f["owned_pct"] = 100.0 * owned[gw - 1].reindex(elements).fillna(0.0) / managers[gw - 1]
        else:
            f["owned_pct"] = 0.0
        crowd = managers.get(gw, np.nan)
        f["crowd_in_pct"] = 100.0 * bought[gw].reindex(elements).fillna(0.0) / crowd if gw in bought.columns else 0.0
        f["crowd_out_pct"] = 100.0 * sold[gw].reindex(elements).fillna(0.0) / crowd if gw in sold.columns else 0.0
        if gw > 1 and gw - 1 in value.columns:
            start = value[max(gw - 4, 1)] if max(gw - 4, 1) in value.columns else value[gw - 1]
            f["price_rise_3w"] = ((value[gw - 1] - start).reindex(elements).fillna(0.0)) / 10.0
        else:
            f["price_rise_3w"] = 0.0
        f["flagged"] = flags.xs(gw, level="gw").reindex(elements).fillna(0.0) if gw in flags.index.get_level_values(0) else 0.0
        f.insert(0, "gw", gw)
        frames.append(f.reset_index())
    table = pd.concat(frames, ignore_index=True)
    table["price"] = table["price"].fillna(table["element"].map(inputs.players["start_cost"]) / 10.0)
    return table.fillna(0.0).set_index(["gw", "element"]).sort_index()


# ---------------------------------------------------------------------------- choice sets


@dataclass(slots=True)
class ChoiceSets:
    """Choice sets packed row-wise: set i is rows ``starts[i]`` to ``starts[i] + sizes[i]``."""

    entry: np.ndarray
    gw: np.ndarray
    elements: np.ndarray  # one per row
    X: np.ndarray  # rows x features
    starts: np.ndarray
    sizes: np.ndarray
    chosen: np.ndarray  # the chosen row of each set, absolute
    columns: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.sizes)

    @classmethod
    def build(cls, rows: list[tuple[int, int, list[int], int]], features: pd.DataFrame,
              columns: tuple[str, ...]) -> ChoiceSets:
        """From (entry, gw, candidate elements, chosen element) rows; the chosen must be among them."""
        kept = [r for r in rows if len(r[2]) >= 2 and r[3] in r[2]]
        if not kept:
            empty = np.zeros(0, dtype=int)
            return cls(empty, empty, empty, np.zeros((0, len(columns))), empty, empty, empty, columns)
        sizes = np.array([len(r[2]) for r in kept])
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        gws = np.repeat([r[1] for r in kept], sizes)
        elements = np.concatenate([np.asarray(r[2]) for r in kept])
        index = pd.MultiIndex.from_arrays([gws, elements])
        X = features.reindex(index)[list(columns)].fillna(0.0).to_numpy(dtype=float)
        chosen = starts + np.array([r[2].index(r[3]) for r in kept])
        return cls(
            np.array([r[0] for r in kept]), np.array([r[1] for r in kept]), elements, X,
            starts, sizes, chosen, columns,
        )

    def subset(self, mask: np.ndarray) -> ChoiceSets:
        picked = np.flatnonzero(mask)
        if len(picked) == 0:
            return ChoiceSets(
                self.entry[:0], self.gw[:0], self.elements[:0], self.X[:0], self.starts[:0],
                self.sizes[:0], self.chosen[:0], self.columns,
            )
        rows = np.concatenate([np.arange(self.starts[i], self.starts[i] + self.sizes[i]) for i in picked])
        sizes = self.sizes[picked]
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        chosen = starts + (self.chosen[picked] - self.starts[picked])
        return ChoiceSets(
            self.entry[picked], self.gw[picked], self.elements[rows], self.X[rows], starts,
            sizes, chosen, self.columns,
        )

    def select(self, columns: tuple[str, ...]) -> ChoiceSets:
        idx = [self.columns.index(c) for c in columns]
        return ChoiceSets(
            self.entry, self.gw, self.elements, self.X[:, idx], self.starts, self.sizes,
            self.chosen, tuple(columns),
        )

    @staticmethod
    def concat(parts: list[ChoiceSets]) -> ChoiceSets:
        parts = [p for p in parts if len(p)]
        offsets = np.cumsum([0] + [len(p.elements) for p in parts[:-1]])
        return ChoiceSets(
            np.concatenate([p.entry for p in parts]),
            np.concatenate([p.gw for p in parts]),
            np.concatenate([p.elements for p in parts]),
            np.vstack([p.X for p in parts]),
            np.concatenate([p.starts + o for p, o in zip(parts, offsets, strict=True)]),
            np.concatenate([p.sizes for p in parts]),
            np.concatenate([p.chosen + o for p, o in zip(parts, offsets, strict=True)]),
            parts[0].columns,
        )


# ---------------------------------------------------------------------------- the logit


@dataclass(slots=True)
class Logit:
    """Weights per standard deviation of each feature, and the scaling they were fitted on."""

    columns: tuple[str, ...]
    beta: np.ndarray
    mu: np.ndarray
    sd: np.ndarray

    def utilities(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mu) / self.sd) @ self.beta

    def probabilities(self, sets: ChoiceSets) -> np.ndarray:
        return _softmax(self.utilities(sets.X), sets)


def _group(sets: ChoiceSets) -> np.ndarray:
    return np.repeat(np.arange(len(sets.sizes)), sets.sizes)


def _softmax(u: np.ndarray, sets: ChoiceSets) -> np.ndarray:
    group = _group(sets)
    u = u - np.maximum.reduceat(u, sets.starts)[group]
    e = np.exp(u)
    return e / np.add.reduceat(e, sets.starts)[group]


def scaling(sets: ChoiceSets) -> tuple[np.ndarray, np.ndarray]:
    mu = sets.X.mean(axis=0)
    sd = sets.X.std(axis=0)
    return mu, np.where(sd > 0, sd, 1.0)


def fit_logit(
    sets: ChoiceSets,
    *,
    mu: np.ndarray | None = None,
    sd: np.ndarray | None = None,
    prior: np.ndarray | None = None,
    lam: float = 1.0,
    weights: np.ndarray | None = None,
    start: np.ndarray | None = None,
) -> Logit:
    """Maximum likelihood with a ridge toward ``prior`` (zero by default), per-set weights optional."""
    if mu is None or sd is None:
        mu, sd = scaling(sets)
    Z = (sets.X - mu) / sd
    group = _group(sets)
    w = np.ones(len(sets)) if weights is None else np.asarray(weights, dtype=float)
    ref = np.zeros(Z.shape[1]) if prior is None else prior

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        u = Z @ beta
        u = u - np.maximum.reduceat(u, sets.starts)[group]
        e = np.exp(u)
        total = np.add.reduceat(e, sets.starts)
        p = e / total[group]
        loglik = np.log(p[sets.chosen] + 1e-300)
        expect = np.add.reduceat(p[:, None] * Z, sets.starts)
        value = -(w * loglik).sum() + lam * ((beta - ref) ** 2).sum()
        grad = -(w[:, None] * (Z[sets.chosen] - expect)).sum(axis=0) + 2 * lam * (beta - ref)
        return value, grad

    x0 = ref.copy() if start is None else start.copy()
    beta = minimize(objective, x0, jac=True, method="L-BFGS-B").x
    return Logit(sets.columns, beta, mu, sd)


def set_loglik(logit: Logit, sets: ChoiceSets) -> np.ndarray:
    """Each set's log-probability of the actual choice."""
    return np.log(logit.probabilities(sets)[sets.chosen] + 1e-300)


def score_sets(p: np.ndarray, sets: ChoiceSets) -> pd.DataFrame:
    """Per set: nats above a uniform guess, and the rank of the actual choice (0 is first)."""
    chosen_p = p[sets.chosen]
    ahead = np.add.reduceat((p > np.repeat(chosen_p, sets.sizes)).astype(int), sets.starts)
    return pd.DataFrame(
        {
            "entry": sets.entry,
            "gw": sets.gw,
            "nats": np.log(chosen_p + 1e-300) + np.log(sets.sizes),
            "rank": ahead,
            "size": sets.sizes,
        }
    )


def summarise_scores(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {"choices": 0, "nats": np.nan, "first": np.nan, "top 5": np.nan}
    return {
        "choices": len(frame),
        "nats": float(frame["nats"].mean()),
        "first": float((frame["rank"] == 0).mean()),
        "top 5": float((frame["rank"] < 5).mean()),
    }


def _variant_columns(name: str, columns: tuple[str, ...]) -> tuple[str, ...]:
    spec = VARIANTS[name]
    crowd = [c for c in columns if c.startswith("crowd")]
    if spec == "all":
        return columns
    if spec == "no_crowd":
        return tuple(c for c in columns if c not in crowd)
    return tuple(c for c in columns if c in spec or ("crowd" in spec and c in crowd))


def held_out(pool: ChoiceSets, targets: dict[str, ChoiceSets], *, lam: float = 1.0) -> pd.DataFrame:
    """Each variant fitted on the pool's other gameweeks and scored on each target's held-out one."""
    rows = []
    weeks = sorted(set(pool.gw))
    mu, sd = scaling(pool)
    for name in VARIANTS:
        columns = _variant_columns(name, pool.columns)
        idx = [pool.columns.index(c) for c in columns]
        fits = {g: fit_logit(pool.subset(pool.gw != g).select(columns), mu=mu[idx], sd=sd[idx], lam=lam) for g in weeks}
        for target, sets in targets.items():
            parts = []
            for g in sorted(set(sets.gw)):
                if g not in fits:
                    continue
                test = sets.subset(sets.gw == g).select(columns)
                parts.append(score_sets(fits[g].probabilities(test), test))
            frame = pd.concat(parts) if parts else pd.DataFrame(columns=["nats", "rank"])
            rows.append({"variant": name, "target": target, **summarise_scores(frame)})
    return pd.DataFrame(rows)


def personal_fits(pool: ChoiceSets, sets: ChoiceSets, entry: int, *, lam: float) -> pd.DataFrame:
    """One manager's held-out weeks under the pool's fit and under a fit tuned to them."""
    mu, sd = scaling(pool)
    mine = sets.subset(sets.entry == entry)
    parts = []
    for g in sorted(set(mine.gw)):
        base = fit_logit(pool.subset(pool.gw != g), mu=mu, sd=sd)
        own = fit_logit(mine.subset(mine.gw != g), mu=mu, sd=sd, prior=base.beta, lam=lam)
        test = mine.subset(mine.gw == g)
        a = score_sets(base.probabilities(test), test).assign(model="pool")
        b = score_sets(own.probabilities(test), test).assign(model="personal")
        parts += [a, b]
    return pd.concat(parts) if parts else pd.DataFrame()


def individual_style(
    pool: ChoiceSets, *, lams: tuple[float, ...] = (3.0, 10.0, 30.0), min_moves: int = 8,
    min_weeks: int = 4, max_managers: int = 80,
) -> pd.DataFrame:
    """Personal minus pooled, nats per held-out choice, per manager; one row per shrinkage.

    The pool's fit for a held-out week leaves out that week for everyone; the personal fit is
    the same, then tuned on the manager's own other weeks with a ridge toward it.
    """
    counts = pd.Series(pool.entry).value_counts()
    weeks = pd.DataFrame({"entry": pool.entry, "gw": pool.gw}).groupby("entry")["gw"].nunique()
    eligible = [int(e) for e in counts.index if counts[e] >= min_moves and weeks[e] >= min_weeks][:max_managers]
    if not eligible:
        return pd.DataFrame(columns=["lam", "managers", "choices", "difference", "se", "better"])
    mu, sd = scaling(pool)
    base = {g: fit_logit(pool.subset(pool.gw != g), mu=mu, sd=sd) for g in sorted(set(pool.gw))}
    out = {lam: [] for lam in lams}
    for entry in eligible:
        mine = pool.subset(pool.entry == entry)
        for lam in lams:
            gains, n = 0.0, 0
            for g in sorted(set(mine.gw)):
                test = mine.subset(mine.gw == g)
                own = fit_logit(mine.subset(mine.gw != g), mu=mu, sd=sd, prior=base[g].beta, lam=lam,
                                start=base[g].beta)
                gains += (set_loglik(own, test) - set_loglik(base[g], test)).sum()
                n += len(test)
            out[lam].append(gains / n)
    rows = []
    for lam, diffs in out.items():
        d = np.array(diffs)
        rows.append({
            "lam": lam, "managers": len(d), "choices": int(sum(counts[e] for e in eligible)),
            "difference": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan,
            "better": float((d > 0).mean()),
        })
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------- several styles


@dataclass(slots=True)
class Mixture:
    logits: list[Logit]
    shares: np.ndarray
    members: pd.DataFrame  # entry -> responsibility per style


def fit_mixture(sets: ChoiceSets, k: int, *, iterations: int = 25, restarts: int = 2,
                seed: int = 7, lam: float = 1.0) -> Mixture:
    """A mixture of ``k`` conditional logits over managers, by EM.

    Each manager belongs to one style; their responsibilities weigh their choice sets in each
    style's fit. The best of a few random starts on the training likelihood is kept.
    """
    mu, sd = scaling(sets)
    entries, inverse = np.unique(sets.entry, return_inverse=True)
    rng = np.random.default_rng(seed)
    best, best_ll = None, -np.inf
    for _ in range(restarts if k > 1 else 1):
        resp = rng.dirichlet(np.ones(k), size=len(entries)) if k > 1 else np.ones((len(entries), 1))
        logits: list[Logit | None] = [None] * k
        ll = -np.inf
        for _ in range(iterations):
            shares = resp.mean(axis=0)
            logits = [
                fit_logit(sets, mu=mu, sd=sd, lam=lam, weights=resp[inverse, j],
                          start=None if logits[j] is None else logits[j].beta)
                for j in range(k)
            ]
            per_set = np.column_stack([set_loglik(lg, sets) for lg in logits])
            per_manager = np.vstack([np.bincount(inverse, weights=per_set[:, j], minlength=len(entries)) for j in range(k)]).T
            joint = per_manager + np.log(shares + 1e-12)
            top = joint.max(axis=1, keepdims=True)
            new_ll = float((top[:, 0] + np.log(np.exp(joint - top).sum(axis=1))).sum())
            resp = np.exp(joint - top)
            resp /= resp.sum(axis=1, keepdims=True)
            if new_ll - ll < 1e-4:
                ll = new_ll
                break
            ll = new_ll
        if ll > best_ll:
            members = pd.DataFrame(resp, index=pd.Index(entries, name="entry"))
            best, best_ll = Mixture(logits, resp.mean(axis=0), members), ll
    return best


def mixture_loglik(mixture: Mixture, sets: ChoiceSets) -> np.ndarray:
    """Each set's log-probability, mixing styles by the manager's responsibilities (or shares)."""
    per_set = np.column_stack([set_loglik(lg, sets) for lg in mixture.logits])
    weights = np.vstack([
        mixture.members.loc[e].to_numpy() if e in mixture.members.index else mixture.shares
        for e in sets.entry
    ])
    top = per_set.max(axis=1, keepdims=True)
    return top[:, 0] + np.log((weights * np.exp(per_set - top)).sum(axis=1) + 1e-300)


def style_shares(mixture: Mixture, sets: ChoiceSets) -> pd.DataFrame:
    """Each manager's posterior over the styles, from their own choice sets."""
    per_set = np.column_stack([set_loglik(lg, sets) for lg in mixture.logits])
    entries, inverse = np.unique(sets.entry, return_inverse=True)
    joint = np.vstack([
        np.bincount(inverse, weights=per_set[:, j], minlength=len(entries)) for j in range(per_set.shape[1])
    ]).T + np.log(mixture.shares + 1e-12)
    joint = np.exp(joint - joint.max(axis=1, keepdims=True))
    return pd.DataFrame(joint / joint.sum(axis=1, keepdims=True), index=pd.Index(entries, name="entry"))


def several_styles(pool: ChoiceSets, ks: tuple[int, ...] = (1, 2, 3)) -> pd.DataFrame:
    """Held-out log-likelihood of k styles against one, two folds by alternate gameweeks.

    A manager's styles are read from one fold and judged on the other, so a mixture can only
    win by finding something that carries over to weeks it did not see.
    """
    folds = [pool.gw % 2 == 0, pool.gw % 2 == 1]
    per_k = {k: [] for k in ks}
    for train_mask in folds:
        train, test = pool.subset(train_mask), pool.subset(~train_mask)
        for k in ks:
            mixture = fit_mixture(train, k)
            per_k[k].append(pd.DataFrame({"entry": test.entry, "ll": mixture_loglik(mixture, test) + np.log(test.sizes)}))
    one = pd.concat(per_k[ks[0]])
    rows = []
    for k in ks:
        frame = pd.concat(per_k[k])
        diff = (frame["ll"].to_numpy() - one["ll"].to_numpy())
        by_manager = pd.Series(diff).groupby(frame["entry"].to_numpy()).mean()
        rows.append({
            "styles": k, "choices": len(frame), "nats": float(frame["ll"].mean()),
            "vs_one": float(diff.mean()),
            "se": float(by_manager.std(ddof=1) / np.sqrt(len(by_manager))) if k != ks[0] else 0.0,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the study


@dataclass(slots=True)
class Study:
    inputs: missed_module.Inputs
    features: pd.DataFrame
    scored: pd.DataFrame
    groups: dict[str, pd.DataFrame]  # name -> entry, weight
    records: pd.DataFrame
    named: pd.DataFrame
    candidates: dict[tuple[int, int], pd.DataFrame]
    owned: dict[tuple[int, int], set[int]]  # (entry, gw) -> squad kept after that gameweek
    banks: dict[tuple[int, int], float]  # (entry, gw) -> bank after that gameweek, tenths


def load_study(con, season: str, *, live: pd.DataFrame | None = None, live_gw: int | None = None,
               total_players: float | None = None) -> Study:
    """Read everything once: the cohort study's inputs, the groups, every move scored."""
    attach_managers(con)
    inputs = missed_module.load_inputs(con, season)
    records = past_records(con, season)
    named = named_managers(con, season)
    pool = elite_pool(con, season, records)
    groups = {
        "named": named[["entry", "weight"]],
        "elite": pool[["entry", "weight"]],
        "4+ top-10k": pool.loc[pool["top10k"] >= ELITE_SEASONS, ["entry", "weight"]],
    }
    prior = inputs.members[inputs.members["cohort"] == "prior10k"]
    groups["last season top 10k"] = prior.groupby("entry")["weight"].first().reset_index()

    wanted = set().union(*[set(g["entry"]) for g in groups.values()])
    chip_weeks = inputs.chips[inputs.chips["chip"].isin(SQUAD_CHIPS)][["entry", "gw"]]
    moves = inputs.squads.moves.merge(chip_weeks.assign(skip=True), on=["entry", "gw"], how="left")
    moves = moves[moves["skip"].isna() & moves["gw"].isin(inputs.deadlines) & moves["entry"].isin(wanted)]
    moves = moves.drop(columns=["skip", "chip"])
    scored = missed_module.score_moves(moves, inputs.values)
    scored = missed_module.model_alternatives(scored, inputs)

    features = feature_table(con, inputs, live=live, live_gw=live_gw, total_players=total_players)
    slots = features[["price", "model_8w"]].join(inputs.players["element_type"], on="element").reset_index()
    candidates = {(int(g), int(t)): f for (g, t), f in slots.groupby(["gw", "element_type"])}

    kept = inputs.squads.kept[inputs.squads.kept["entry"].isin(wanted)]
    owned = {(int(e), int(g)): set(f["element"]) for (e, g), f in kept.groupby(["entry", "gw"])}
    banks = inputs.banks[inputs.banks["entry"].isin(wanted)]
    bank = {(int(e), int(g)): float(b) for e, g, b in zip(banks["entry"], banks["gw"], banks["bank"], strict=True)}
    study = Study(inputs, features, scored, groups, records, named, candidates, owned, bank)
    scored["buy_pct"] = [buy_percentile(study, r) for r in scored.itertuples(index=False)]
    scored["same_as_model"] = (scored["element_in"] == scored["alt_in"]).astype(float)
    scored["backs"] = (scored["model_h"] > 0).astype(float)
    return study


def _bank(study: Study, entry: int, gw: int) -> float:
    value = study.banks.get((int(entry), int(gw) - 1), 0.0)
    return 0.0 if pd.isna(value) else value


def owned_before(study: Study, entry: int, gw: int) -> set[int]:
    return study.owned.get((int(entry), int(gw) - 1), set())


def affordable(study: Study, entry: int, gw: int, sold: int, owned: set[int] | None = None) -> pd.DataFrame:
    """The players of the sold player's position the manager could buy with the sale and the bank."""
    kind = study.inputs.players["element_type"].get(sold)
    pool = study.candidates.get((gw, int(kind))) if kind is not None else None
    if pool is None:
        return pd.DataFrame(columns=["element", "price", "model_8w"])
    owned = owned_before(study, entry, gw) if owned is None else owned
    sale = study.features["price"].get((gw, sold), np.nan)
    budget = sale + _bank(study, entry, gw) / 10.0
    return pool[(pool["price"] <= budget + 1e-9) & ~pool["element"].isin(owned)]


def buy_percentile(study: Study, move) -> float:
    pool = affordable(study, move.entry, move.gw, move.element_out)
    if pool.empty:
        return np.nan
    mine = study.features["model_8w"].get((move.gw, move.element_in), 0.0)
    return float((pool["model_8w"] < mine).mean())


def buy_sets(study: Study, moves: pd.DataFrame) -> ChoiceSets:
    rows = []
    for r in moves.itertuples(index=False):
        pool = affordable(study, r.entry, r.gw, r.element_out)
        elements = pool["element"].tolist()
        if r.element_in not in elements:
            elements.append(int(r.element_in))  # sell-on fees and the bank are approximate
        rows.append((int(r.entry), int(r.gw), elements, int(r.element_in)))
    return ChoiceSets.build(rows, study.features, BUY_FEATURES)


def sale_sets(study: Study, moves: pd.DataFrame) -> ChoiceSets:
    """Each sale from the squad held before the deadline, less the week's other sales."""
    rows = []
    for (entry, gw), week in moves.groupby(["entry", "gw"]):
        owned = owned_before(study, entry, gw)
        for out in week["element_out"]:
            others = set(week["element_out"]) - {out}
            rows.append((int(entry), int(gw), sorted(owned - others), int(out)))
    return ChoiceSets.build(rows, study.features, SALE_FEATURES)


# ------------------------------------------------------------------------------ the tables


def _wmean(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna()
    return float((values[mask] * weights[mask]).sum() / weights[mask].sum()) if weights[mask].sum() else np.nan


def support_table(study: Study) -> pd.DataFrame:
    """Per group: how often the model backs the moves, and how they did against its own pick."""
    out = {}
    for name, members in study.groups.items():
        weight = members.set_index("entry")["weight"]
        frame = study.scored[study.scored["entry"].isin(weight.index)]
        w = frame["entry"].map(weight).fillna(1.0)
        played = frame["weeks"] > 0
        beat = (frame["real_w"] - frame["alt_real_w"]).where(played)
        out[name] = {
            "managers": frame["entry"].nunique(),
            "moves": len(frame),
            "model backs (8-week gain > 0)": _wmean(frame["backs"], w),
            "buy's percentile by the model": _wmean(frame["buy_pct"], w),
            "same buy as the model": _wmean(frame["same_as_model"], w),
            "actual gain, 4 weeks": _wmean(frame["real_w"].where(played), w),
            "actual vs the model's pick": _wmean(beat, w),
        }
    return pd.DataFrame(out)


def captaincy(con, study: Study) -> pd.DataFrame:
    """Each manager-week with picks: their captain and the model's top projection in their XI."""
    season = study.inputs.season
    picks = con.execute(
        "SELECT entry, gw, element, slot, is_captain FROM m.manager_picks "
        "WHERE season = ? AND gw <= ? AND slot <= 11",
        [season, study.inputs.last_played],
    ).fetchdf()
    wanted = set().union(*[set(g["entry"]) for g in study.groups.values()])
    picks = picks[picks["entry"].isin(wanted)]
    points = con.execute(
        "SELECT gw, element, sum(total_points) AS pts FROM player_gw WHERE season = ? GROUP BY 1, 2",
        [season],
    ).fetchdf().set_index(["gw", "element"])["pts"]
    index = pd.MultiIndex.from_arrays([picks["gw"], picks["element"]])
    picks["ep"] = study.features["model_next"].reindex(index).to_numpy()
    picks["pts"] = points.reindex(index).fillna(0.0).to_numpy()
    picks = picks.dropna(subset=["ep"])
    best = picks.loc[picks.groupby(["entry", "gw"])["ep"].idxmax()].set_index(["entry", "gw"])
    mine = picks[picks["is_captain"]].set_index(["entry", "gw"])
    table = mine[["element", "pts"]].join(best[["element", "pts"]], rsuffix="_model", how="inner")
    table.columns = ["captain", "captain_pts", "model_captain", "model_pts"]
    table["agree"] = table["captain"] == table["model_captain"]
    return table.reset_index()


def captaincy_table(study: Study, caps: pd.DataFrame) -> pd.DataFrame:
    named = set(study.named["entry"])
    weeks = sorted(set(caps.loc[~caps["entry"].isin(named), "gw"]))
    out = {}
    for name, members in study.groups.items():
        weight = members.set_index("entry")["weight"]
        frame = caps[caps["entry"].isin(weight.index) & caps["gw"].isin(weeks)]
        w = frame["entry"].map(weight).fillna(1.0)
        out[name] = {
            "manager-weeks": len(frame),
            "same captain as the model": _wmean(frame["agree"].astype(float), w),
            "their captain's points": _wmean(frame["captain_pts"], w),
            "the model's captain's points": _wmean(frame["model_pts"], w),
        }
    return pd.DataFrame(out)


def habits_table(con, study: Study) -> pd.DataFrame:
    frame = con.execute(
        "SELECT entry, gw, event_transfers, event_transfers_cost, chip FROM m.manager_gw "
        "WHERE season = ? AND gw BETWEEN 2 AND ?",
        [study.inputs.season, study.inputs.last_played],
    ).fetchdf()
    out = {}
    for name, members in study.groups.items():
        h = frame[frame["entry"].isin(members["entry"])]
        plain = h[~h["chip"].isin(SQUAD_CHIPS)]
        per = plain.groupby("entry").agg(
            moves=("event_transfers", "mean"),
            hits=("event_transfers_cost", lambda x: (x > 0).mean()),
            rolls=("event_transfers", lambda x: (x == 0).mean()),
        )
        chips = h.dropna(subset=["chip"]).groupby("chip")["gw"].median()
        out[name] = {
            "transfers a week (median manager)": per["moves"].median(),
            "weeks with a hit": per["hits"].median(),
            "weeks rolled": per["rolls"].median(),
            **{f"{c} played, median week": chips.get(c, np.nan) for c in ("bboost", "3xc", "wildcard", "freehit")},
        }
    return pd.DataFrame(out)


# ------------------------------------------------------------------------ live predictions


def predict(study: Study, buy: Logit, sale: Logit, entry: int, gw: int, *, sales: int = 3,
            buys: int = 3) -> pd.DataFrame:
    """The likely sales from the current squad, and for each the likely buys and the model's pick."""
    owned = owned_before(study, entry, gw)
    if not owned:
        return pd.DataFrame()
    squad = sorted(owned)
    out_sets = ChoiceSets.build([(entry, gw, squad, squad[0])], study.features, SALE_FEATURES)
    p_out = sale.probabilities(out_sets)
    rows = []
    for i in np.argsort(-p_out)[:sales]:
        sold = int(out_sets.elements[i])
        pool = affordable(study, entry, gw, sold, owned)
        if pool.empty:
            continue
        elements = pool["element"].tolist()
        in_sets = ChoiceSets.build([(entry, gw, elements, elements[0])], study.features, BUY_FEATURES)
        p_in = buy.probabilities(in_sets)
        model_pick = int(pool.sort_values("model_8w", ascending=False)["element"].iloc[0])
        for rank, j in enumerate(np.argsort(-p_in)[:buys]):
            rows.append({
                "entry": entry, "gw": gw, "sell": sold, "p_sell": float(p_out[i]),
                "buy": int(in_sets.elements[j]), "p_buy": float(p_in[j]), "buy_rank": rank,
                "model_pick": model_pick,
            })
    return pd.DataFrame(rows)


def predictions_path(season: str, root: Path = PERSONAS) -> Path:
    return root / f"{season}_predictions.csv"


def log_predictions(frame: pd.DataFrame, path: Path, made_at: pd.Timestamp) -> pd.DataFrame:
    """Keep the latest prediction made before each deadline: rows for (entry, gw) are replaced."""
    frame = frame.assign(made_at=made_at.isoformat())
    if path.exists():
        old = pd.read_csv(path)
        keys = set(zip(frame["entry"], frame["gw"], strict=True))
        old = old[[(e, g) not in keys for e, g in zip(old["entry"], old["gw"], strict=True)]]
        frame = pd.concat([old, frame], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = frame.sort_values(["gw", "entry", "p_sell", "buy_rank"], ascending=[True, True, False, True])
    frame.to_csv(path, index=False)
    return frame


def score_predictions(log_frame: pd.DataFrame, moves: pd.DataFrame, chips: pd.DataFrame,
                      habits: pd.DataFrame) -> pd.DataFrame:
    """Each logged deadline that has passed: did they move, and was the move predicted?

    ``moves`` holds every net move (chip weeks included), ``chips`` the (entry, gw, chip) played
    and ``habits`` the (entry, gw) rows the history has, so a week with no move is a roll.
    """
    played = set(zip(habits["entry"], habits["gw"], strict=True))
    chip_of = {(r.entry, r.gw): r.chip for r in chips.itertuples(index=False)}
    rows = []
    for (entry, gw), pred in log_frame.groupby(["entry", "gw"]):
        if (entry, gw) not in played:
            continue
        chip = chip_of.get((entry, gw))
        actual = moves[(moves["entry"] == entry) & (moves["gw"] == gw)]
        sales = pred.drop_duplicates("sell").sort_values("p_sell", ascending=False)["sell"].tolist()
        row = {"entry": entry, "gw": gw, "chip": chip, "moves": len(actual)}
        if chip in SQUAD_CHIPS or actual.empty:
            row.update({"sale_first": np.nan, "sale_listed": np.nan, "buy_first": np.nan, "buy_listed": np.nan})
        else:
            sold = set(actual["element_out"])
            row["sale_first"] = float(sales[0] in sold) if sales else np.nan
            row["sale_listed"] = float(bool(sold & set(sales)))
            firsts, listed = [], []
            for out, into in zip(actual["element_out"], actual["element_in"], strict=True):
                options = pred[pred["sell"] == out].sort_values("buy_rank")["buy"].tolist()
                if options:
                    firsts.append(options[0] == into)
                    listed.append(into in options)
            row["buy_first"] = float(np.mean(firsts)) if firsts else np.nan
            row["buy_listed"] = float(np.mean(listed)) if listed else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def export_named(con, season: str, *, out_dir: Path = PERSONAS) -> list[Path]:
    """The named managers' own decisions, small enough to commit every week."""
    attach_managers(con)
    if not _has_table(con, "manager_named"):
        return []
    target = out_dir / season
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    tables = {
        "manager_named": "SELECT * FROM m.manager_named",
        "manager_past": "SELECT * FROM m.manager_past WHERE entry IN (SELECT entry FROM m.manager_named)",
    }
    for table in ("manager_gw", "manager_transfers", "manager_picks"):
        tables[table] = (
            f"SELECT * FROM m.{table} WHERE season = '{season}' "
            "AND entry IN (SELECT entry FROM m.manager_named)"
        )
    for table, query in tables.items():
        path = target / f"{table}.csv.gz"
        con.execute(f"COPY ({query} ORDER BY ALL) TO '{path}' (FORMAT CSV, HEADER, COMPRESSION GZIP)")
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------------- report


def _name(study: Study, element) -> str:
    return missed_module.name(study.inputs, element)


def _table(frame: pd.DataFrame, digits: int = 2) -> list[str]:
    return ["  " + line for line in frame.round(digits).to_string().splitlines()]


def _weights(logit: Logit) -> str:
    order = np.argsort(-np.abs(logit.beta))
    return ", ".join(f"{FEATURE_LABELS[logit.columns[i]]} {logit.beta[i]:+.2f}" for i in order)


def report(
    con,
    season: str,
    *,
    upcoming: int | None = None,
    live: pd.DataFrame | None = None,
    total_players: float | None = None,
    styles: tuple[int, ...] = (1, 2, 3),
    log_root: Path = PERSONAS,
    now: pd.Timestamp | None = None,
) -> list[str]:
    """The persona study, as printed lines. ``upcoming`` is a deadline still to come, if any."""
    now = now or pd.Timestamp.now(tz="UTC")
    study = load_study(con, season, live=live, live_gw=upcoming, total_players=total_players)
    lines: list[str] = []
    pool = study.groups["elite"]
    full = study.records[study.records["seasons"] == PAST_SEASONS].sort_values("points", ascending=False)
    seasons = past_season_names(season)
    lines += [
        f"The elite pool: {len(pool)} crawled managers with {ELITE_SEASONS}+ of the {PAST_SEASONS} "
        f"seasons {seasons[0]}-{seasons[-1][-2:]} inside the top {ELITE_RANK:,} "
        f"({len(study.groups['4+ top-10k'])} with {ELITE_SEASONS}+ inside the top {TIER_RANK:,}).",
        "Chosen on past seasons only, among managers the crawl found inside the top 250,000.",
    ]
    for r in study.named.itertuples(index=False):
        if r.entry in full.index:
            place = int((full["points"] > full.loc[r.entry, "points"]).sum()) + 1
            rec = full.loc[r.entry]
            lines.append(
                f"  {r.label}: {int(rec['points']):,} points over the six seasons, {int(rec['top10k'])} "
                f"top-10k finishes; #{place:,} of {len(full):,} crawled managers who played all six."
            )
        else:
            lines.append(f"  {r.label}: did not play all six seasons.")

    lines += ["", "Does the model back their transfers? (net moves outside a Wildcard or Free Hit)"]
    lines += _table(support_table(study))
    for r in study.named.itertuples(index=False):
        mine = study.scored[study.scored["entry"] == r.entry].sort_values("gw")
        lines.append(f"  {r.label}, every move: model's 8-week gain, the buy's percentile, actual over 4 weeks")
        for m in mine.itertuples(index=False):
            actual = f"{m.real_w:+4.0f} in {int(m.weeks)}w" if m.weeks and pd.notna(m.real_w) else "     -"
            alt = _name(study, m.alt_in) if pd.notna(m.alt_in) else "-"
            alt_real = f"{m.alt_real_w:+4.0f}" if m.weeks and pd.notna(m.alt_real_w) else "   -"
            lines.append(
                f"    GW{m.gw:<2} {_name(study, m.element_out):>15} -> {_name(study, m.element_in):<15} "
                f"{m.model_h:+5.1f}  {m.buy_pct:4.0%}  {actual}   model's pick {alt} {alt_real}"
            )

    caps = captaincy(con, study)
    lines += ["", "Captaincy against the model's top projection in the same eleven (weeks with every group's picks)"]
    lines += _table(captaincy_table(study, caps))
    for r in study.named.itertuples(index=False):
        c = caps[caps["entry"] == r.entry].sort_values("gw")
        if c.empty:
            continue
        overruled = c[~c["agree"]]
        lines.append(
            f"  {r.label}: the model's captain {int(c['agree'].sum())} of {len(c)} weeks; their captains "
            f"{c['captain_pts'].sum():.0f} points, the model's {c['model_pts'].sum():.0f}. Overruled: "
            + (", ".join(
                f"GW{o.gw} {_name(study, o.captain)} {o.captain_pts:.0f} over {_name(study, o.model_captain)} {o.model_pts:.0f}"
                for o in overruled.itertuples(index=False)
            ) or "never")
        )
    lines += ["", "Habits, GW2 on"]
    lines += _table(habits_table(con, study))

    # ---- the choice model
    elite_moves = study.scored[study.scored["entry"].isin(pool["entry"])]
    named_moves = study.scored[study.scored["entry"].isin(study.named["entry"])]
    tier_moves = study.scored[study.scored["entry"].isin(study.groups["4+ top-10k"]["entry"])]
    fitted: dict[str, Logit] = {}
    for side, build in (("buy", buy_sets), ("sale", sale_sets)):
        pool_sets = build(study, elite_moves)
        if len(pool_sets) < 50:
            lines += ["", f"Too few elite {side}s ({len(pool_sets)}) to fit a choice model."]
            continue
        targets = {"elite": pool_sets, "4+ top-10k": build(study, tier_moves)}
        named_sets = build(study, named_moves) if len(named_moves) else None
        if named_sets is not None and len(named_sets):
            targets["named"] = named_sets
        typical = int(np.median(pool_sets.sizes))
        what = (
            f"the buy, given the sale (about {typical} affordable players to choose from)"
            if side == "buy"
            else f"the sale (from {typical} in the squad)"
        )
        lines += ["", f"Predicting {what}, on gameweeks the fit did not see:"]
        table = held_out(pool_sets, targets).set_index(["variant", "target"])
        lines += _table(table, 3)
        mu, sd = scaling(pool_sets)
        fitted[side] = fit_logit(pool_sets, mu=mu, sd=sd)
        lines.append(f"  the elite style, per standard deviation: {_weights(fitted[side])}")
        if named_sets is not None:
            for r in study.named.itertuples(index=False):
                mine = named_sets.subset(named_sets.entry == r.entry)
                if not len(mine):
                    continue
                own = fit_logit(mine, mu=mu, sd=sd, prior=fitted[side].beta, lam=3.0)
                held = personal_fits(pool_sets, named_sets, r.entry, lam=3.0)
                pooled = summarise_scores(held[held["model"] == "pool"])
                personal = summarise_scores(held[held["model"] == "personal"])
                lines.append(
                    f"  {r.label}, tuned to themselves: {_weights(own)}. On their {pooled['choices']} held-out "
                    f"{side}s the elite style names it first {pooled['first']:.0%}, the tuned one {personal['first']:.0%}."
                )
        style = individual_style(pool_sets)
        lines.append("  A style of one's own? Personal fits minus the pool's, nats a held-out choice:")
        for s in style.itertuples(index=False):
            lines.append(
                f"    shrink {s.lam:g}: {s.difference:+.3f} (s.e. {s.se:.3f}) over {s.managers} managers, "
                f"better for {s.better:.0%}"
            )
        if side == "buy" and len(styles) > 1:
            mix = several_styles(pool_sets, styles)
            lines.append("  Several styles? Held-out, against one (alternate weeks fitted, the others scored):")
            for m in mix.itertuples(index=False):
                lines.append(f"    {m.styles} style(s): {m.nats:.3f} nats a choice, {m.vs_one:+.3f} vs one (s.e. {m.se:.3f})")
            best = mix.loc[mix["vs_one"] - 2 * mix["se"] > 0]
            if best.empty:
                lines.append("    No mixture beats one style by two standard errors: one elite style, not several.")
            else:
                k = int(best.sort_values("vs_one").iloc[-1]["styles"])
                mixture = fit_mixture(pool_sets, k)
                for j, lg in enumerate(mixture.logits):
                    lines.append(f"    style {j + 1} ({mixture.shares[j]:.0%}): {_weights(lg)}")
                if named_sets is not None and len(named_sets):
                    shares = style_shares(mixture, named_sets)
                    for r in study.named.itertuples(index=False):
                        if r.entry in shares.index:
                            lines.append(f"    {r.label}: " + ", ".join(
                                f"style {j + 1} {p:.0%}" for j, p in enumerate(shares.loc[r.entry])
                            ))

    # ---- track record and the next prediction
    path = predictions_path(season, log_root)
    if path.exists():
        logged = pd.read_csv(path)
        named_ids = set(study.named["entry"])
        moves = study.inputs.squads.moves[study.inputs.squads.moves["entry"].isin(named_ids)]
        habits = con.execute(
            "SELECT entry, gw FROM m.manager_gw WHERE season = ? AND entry IN (SELECT entry FROM m.manager_named)",
            [season],
        ).fetchdf() if _has_table(con, "manager_named") else pd.DataFrame(columns=["entry", "gw"])
        # A deadline that has passed is scored at once: the squads are public from then on.
        passed = logged if upcoming is None else logged[logged["gw"] < upcoming]
        record = score_predictions(passed, moves, study.inputs.chips, habits)
        if not record.empty:
            lines += ["", "Track record of the logged predictions:"]
            for r in record.itertuples(index=False):
                label = study.named.set_index("entry")["label"].get(r.entry, r.entry)
                if r.chip in SQUAD_CHIPS:
                    lines.append(f"  {label} GW{r.gw}: played the {r.chip}, not scored")
                elif r.moves == 0:
                    lines.append(f"  {label} GW{r.gw}: rolled")
                else:
                    lines.append(
                        f"  {label} GW{r.gw}: {r.moves} move(s); sale named first {r.sale_first:.0%}, listed "
                        f"{r.sale_listed:.0%}; buy named first {r.buy_first:.0%}, listed {r.buy_listed:.0%}"
                    )
            made = record.dropna(subset=["sale_first"])
            if len(made):
                lines.append(
                    f"  over {len(made)} deadlines with moves: sale first {made['sale_first'].mean():.0%}, "
                    f"buy first {made['buy_first'].mean():.0%}, buy listed {made['buy_listed'].mean():.0%}"
                )
    if upcoming is not None and "buy" in fitted and "sale" in fitted and len(study.named):
        frames = [predict(study, fitted["buy"], fitted["sale"], int(e), upcoming) for e in study.named["entry"]]
        frames = [f for f in frames if not f.empty]
        if frames:
            pred = pd.concat(frames, ignore_index=True)
            log_predictions(pred, path, now)
            lines += ["", f"If they move before the GW{upcoming} deadline (logged to {path}):"]
            for entry, rows in pred.groupby("entry", sort=False):
                label = study.named.set_index("entry")["label"].get(entry, entry)
                lines.append(f"  {label}:")
                for sold, opts in rows.groupby("sell", sort=False):
                    buys = ", ".join(f"{_name(study, b)} {p:.0%}" for b, p in zip(opts["buy"], opts["p_buy"], strict=True))
                    lines.append(
                        f"    sell {_name(study, sold):<15} {opts['p_sell'].iloc[0]:4.0%}  ->  {buys}"
                        f"   (the model's pick: {_name(study, opts['model_pick'].iloc[0])})"
                    )
    return lines
