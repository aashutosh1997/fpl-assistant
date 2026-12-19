"""Predicting how long a player will actually be on the pitch.

This is the most important model in the system and the one most often skimped on. A midfielder
projected at 5.5 points is worth 5.5 points only if he starts; if there is a 30% chance he is
benched, his real expectation is closer to 4, and the difference between those two numbers decides
most transfers. Worse, the error is not symmetric — a benched premium costs you the captaincy too.

The target is deliberately not "expected minutes". FPL pays in steps: nothing for not playing, one
point up to 59 minutes, two points and eligibility for a clean sheet from 60. So we predict the
full three-way distribution and let the simulator sample from it:

    0        did not play
    1-59     came on, or was withdrawn early
    60+      full appearance, clean sheet eligible

**A limitation worth stating plainly.** The historical dataset carries no per-gameweek availability
flags — no ``status``, no ``chance_of_playing``, no injury news as it stood before each deadline.
So the model can only learn from *observed playing patterns*: rolling minutes, start rates, how
recently a player featured. At prediction time we then apply the live availability fields from the
API as an explicit adjustment on top (see :func:`apply_availability`). That split is honest about
what is learned from history versus what is known only today, and it avoids the trap of training on
a feature that will not exist when it matters.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..scoring import normalise_positions

log = logging.getLogger(__name__)

# Minutes outcome classes, in the order the model's probability columns follow.
CLASS_NONE, CLASS_CAMEO, CLASS_FULL = 0, 1, 2
CLASS_LABELS = ("p_none", "p_cameo", "p_full")

FULL_APPEARANCE_MINUTES = 60

# The minutes an appearance can last within each class; FPL records at most ninety a match.
CAMEO_RANGE = (1, FULL_APPEARANCE_MINUTES - 1)
FULL_RANGE = (FULL_APPEARANCE_MINUTES, 90)

FEATURES = (
    "roll_minutes_3",
    "roll_minutes_5",
    "roll_minutes_10",
    "roll_start_rate_5",
    "roll_played_rate_5",
    "minutes_last",
    "minutes_prev",
    "started_last",
    "gap_days",
    "team_congestion_7d",
    "season_progress",
    "log_price",
    "is_gkp",
    "is_def",
    "is_mid",
    "is_fwd",
    "debut_window",
)


def build_features(con, *, seasons: list[str] | None = None) -> pd.DataFrame:
    """Assemble the per-player-per-match feature frame for the minutes model.

    Everything here is computed from the ``player_gw_as_of`` view and lagged window functions, so
    no row can see its own gameweek's outcome or the market's reaction to it.

    Rolling windows are ordered by ``gw_seq`` rather than ``gw``: 2019-20's gameweeks jump from 29
    to 39 across the COVID suspension, and a window keyed on the raw label would silently average
    across a four-month break.
    """
    season_filter = ""
    params: list[object] = []
    if seasons:
        placeholders = ", ".join("?" for _ in seasons)
        season_filter = f"AND p.season IN ({placeholders})"
        params = list(seasons)

    frame = con.execute(
        f"""
        WITH base AS (
            SELECT
                p.season, p.element, p.fixture_id, p.gw, p.gw_seq, p.position,
                p.kickoff_time, p.minutes, p.starts, p.prev_value,
                pl.team_id,
                CASE WHEN p.minutes >= {FULL_APPEARANCE_MINUTES} THEN {CLASS_FULL}
                     WHEN p.minutes > 0 THEN {CLASS_CAMEO}
                     ELSE {CLASS_NONE} END AS minutes_class
            FROM player_gw_as_of p
            JOIN players pl ON pl.season = p.season AND pl.element = p.element
            WHERE p.position NOT IN ('AM') {season_filter}
        ),
        windowed AS (
            SELECT
                *,
                -- All windows exclude the current row: "3 PRECEDING AND 1 PRECEDING".
                avg(minutes) OVER (w ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING)
                    AS roll_minutes_3,
                avg(minutes) OVER (w ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING)
                    AS roll_minutes_5,
                avg(minutes) OVER (w ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING)
                    AS roll_minutes_10,
                avg(CASE WHEN starts > 0 THEN 1.0 ELSE 0.0 END)
                    OVER (w ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS roll_start_rate_5,
                avg(CASE WHEN minutes > 0 THEN 1.0 ELSE 0.0 END)
                    OVER (w ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS roll_played_rate_5,
                lag(minutes, 1) OVER w AS minutes_last,
                lag(minutes, 2) OVER w AS minutes_prev,
                lag(CASE WHEN starts > 0 THEN 1.0 ELSE 0.0 END, 1) OVER w AS started_last,
                lag(kickoff_time, 1) OVER w AS previous_kickoff,
                count(*) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
                    AS matches_so_far
            FROM base
            WINDOW w AS (PARTITION BY season, element ORDER BY gw_seq, fixture_id)
        )
        SELECT
            w.*,
            -- How many matches the player's club plays in the surrounding week. Congestion is
            -- what drives rotation, and it is a property of the club's calendar, not the player.
            (
                SELECT count(*) FROM fixtures f
                WHERE f.season = w.season
                  AND (f.team_h = w.team_id OR f.team_a = w.team_id)
                  AND f.kickoff_time BETWEEN w.kickoff_time - INTERVAL 7 DAY
                                         AND w.kickoff_time + INTERVAL 7 DAY
            ) AS team_congestion_7d
        FROM windowed w
        ORDER BY w.season, w.element, w.gw_seq
        """,
        params,
    ).fetchdf()

    return _finalise_features(frame)


def _finalise_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive the remaining columns and fill the unavoidable gaps."""
    frame = frame.copy()

    gap = (frame["kickoff_time"] - frame["previous_kickoff"]).dt.total_seconds() / 86400.0
    # A player's first match of a season has no previous kickoff. 14 days stands in for a normal
    # pre-season or international break rather than pretending the gap is unknown.
    frame["gap_days"] = gap.fillna(14.0).clip(0, 60)

    frame["season_progress"] = frame["gw_seq"] / 38.0
    price = pd.to_numeric(frame["prev_value"], errors="coerce")
    # Price is our only proxy for "how good does FPL think this player is", which correlates
    # strongly with being picked. Missing at a player's first appearance.
    frame["log_price"] = np.log(price.fillna(price.median()) / 10.0)

    position = frame["position"].replace({"GK": "GKP"})
    for label, code in (("is_gkp", "GKP"), ("is_def", "DEF"), ("is_mid", "MID"), ("is_fwd", "FWD")):
        frame[label] = (position == code).astype("float64")

    # Early in a player's record the rolling features are mostly missing, and the model should
    # know that rather than seeing imputed values as though they were observed.
    frame["debut_window"] = (frame["matches_so_far"].fillna(0) < 3).astype("float64")

    for column in (
        "roll_minutes_3",
        "roll_minutes_5",
        "roll_minutes_10",
        "minutes_last",
        "minutes_prev",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    for column in ("roll_start_rate_5", "roll_played_rate_5", "started_last"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)

    frame["team_congestion_7d"] = (
        pd.to_numeric(frame["team_congestion_7d"], errors="coerce").fillna(1.0).clip(1, 5)
    )
    return frame


@dataclass(slots=True)
class MinutesModel:
    """A fitted three-class minutes model."""

    model: LogisticRegression
    scaler: StandardScaler
    features: tuple[str, ...]
    classes: np.ndarray
    n_train: int

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Probabilities of not playing / a cameo / a full appearance.

        Also returns ``expected_minutes``, but only as a diagnostic — the simulator samples the
        class and then the minutes within it, because expected minutes cannot express the step
        at 60 that FPL actually pays on.
        """
        missing = [f for f in self.features if f not in frame.columns]
        if missing:
            raise ValueError(f"missing features: {missing}")

        matrix = self.scaler.transform(frame[list(self.features)].to_numpy(dtype="float64"))
        probabilities = self.model.predict_proba(matrix)

        out = pd.DataFrame(index=frame.index)
        for class_index, label in enumerate(CLASS_LABELS):
            column = np.where(self.classes == class_index)[0]
            out[label] = probabilities[:, column[0]] if len(column) else 0.0

        # Mean minutes within each class, from the training distribution: a cameo averages around
        # half an hour, a full appearance a little over 80 minutes once substitutions are counted.
        out["expected_minutes"] = out["p_cameo"] * 30.0 + out["p_full"] * 82.0
        return out


def fit(
    features: pd.DataFrame,
    *,
    holdout_seasons: list[str] | None = None,
    regularisation: float = 1.0,
) -> tuple[MinutesModel, pd.DataFrame]:
    """Fit the minutes model, returning it alongside the held-out evaluation set.

    Args:
        features: Output of :func:`build_features`.
        holdout_seasons: Seasons to exclude from training and return for evaluation. Splitting by
            season rather than at random is the only honest option: rows from the same player in
            the same season are heavily correlated, so a random split would leak.
        regularisation: Inverse L2 strength passed to the logistic regression.
    """
    holdout_seasons = holdout_seasons or []
    train = features[~features["season"].isin(holdout_seasons)]
    holdout = features[features["season"].isin(holdout_seasons)]

    usable = train.dropna(subset=["minutes_class"])
    matrix = usable[list(FEATURES)].to_numpy(dtype="float64")
    target = usable["minutes_class"].to_numpy(dtype="int64")

    scaler = StandardScaler().fit(matrix)
    # lbfgs is multinomial by default in current scikit-learn; the explicit multi_class argument
    # was removed, so passing it would break on 1.7+.
    model = LogisticRegression(C=regularisation, max_iter=2000, solver="lbfgs").fit(
        scaler.transform(matrix), target
    )

    log.info(
        "minutes model fitted on %d rows (%d seasons), holdout %d rows",
        len(usable),
        usable["season"].nunique(),
        len(holdout),
    )
    return (
        MinutesModel(
            model=model,
            scaler=scaler,
            features=FEATURES,
            classes=model.classes_,
            n_train=len(usable),
        ),
        holdout,
    )


# FPL's news gives a date for most absences: "Expected back 11 Oct", "Suspended until 17 Oct".
RETURN_DATE = re.compile(r"(?:Expected back|Suspended until) (\d{1,2}) ([A-Z][a-z]{2})")
MONTHS = {m: i for i, m in enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), start=1)}


def return_date(news: str | None, season: str) -> pd.Timestamp | None:
    """The date a flagged player is due back, read from FPL's news, or None if it gives none.

    The year comes from the season: August to December are its first year, the rest its second.
    """
    match = RETURN_DATE.search(news or "")
    if not match or match.group(2) not in MONTHS:
        return None
    month = MONTHS[match.group(2)]
    first_year = int(season[:4])
    year = first_year if month >= 8 else first_year + 1
    try:
        return pd.Timestamp(year=year, month=month, day=int(match.group(1)))
    except ValueError:
        return None


def availability_by_gameweek(
    availability: pd.DataFrame,
    rows: pd.DataFrame,
    deadlines: dict[int, pd.Timestamp],
    season: str,
) -> pd.DataFrame:
    """Today's flags as they apply to each player-match row of a horizon.

    ``chance_of_playing_next_round`` is FPL's view of the next gameweek only. Applying it to every
    gameweek of the horizon held a player with a knock at a quarter-off ceiling for two months:
    Cole Palmer, flagged 75% before GW6 after five straight starts, projected at a 48-62% chance of
    an hour through GW13. So a doubt caps the first gameweek alone; an absence with a return date
    rules the player out until that date; an absence without one, or a player who has left the
    club, stays ruled out for the horizon, since nothing says when it ends.

    Args:
        availability: ``element``, ``status``, ``chance_of_playing_next_round`` and ``news``.
        rows: The player-match frame, with ``element`` and ``event``.
        deadlines: Deadline per gameweek; a gameweek counts as after a return date when its
            deadline falls on or after that day.
        season: The season, for the year of a news date.

    Returns:
        ``status`` and ``chance_of_playing_next_round`` aligned to ``rows``.
    """
    merged = rows[["element", "event"]].merge(availability, on="element", how="left")
    first = int(rows["event"].min()) if len(rows) else 0
    status = merged["status"].copy()
    chance = pd.to_numeric(merged["chance_of_playing_next_round"], errors="coerce")
    later = merged["event"].to_numpy() > first

    news = merged["news"] if "news" in merged.columns else pd.Series(None, index=merged.index)
    back = news.map(lambda text: return_date(text, season))
    deadline = merged["event"].map(lambda gw: deadlines.get(int(gw))).map(
        lambda d: pd.Timestamp(d).normalize() if d is not None and pd.notna(d) else None
    )
    returned = pd.Series(
        [b is not None and d is not None and d >= b for b, d in zip(back, deadline, strict=True)],
        index=merged.index,
    )

    doubt_passed = later & (status == "d").to_numpy()
    absence_over = later & status.isin(["i", "s"]).to_numpy() & returned.to_numpy()
    clear = doubt_passed | absence_over
    status = status.mask(clear, "a")
    chance = chance.mask(clear)
    return pd.DataFrame(
        {"status": status.to_numpy(), "chance_of_playing_next_round": chance.to_numpy()},
        index=rows.index,
    )


def availability_ceiling(
    index: pd.Index,
    *,
    status: pd.Series | None = None,
    chance_of_playing: pd.Series | None = None,
) -> pd.Series:
    """The most each player can be expected to feature, from today's flags: 1.0 with no news.

    ``chance_of_playing_next_round`` where FPL gives one; zero for a player who cannot feature
    at all (injured, suspended, gone or not registered), whatever the percentage says; and a
    half for a doubt FPL has not quantified, since it uses ``d`` for 75% and below.
    """
    target = pd.Series(1.0, index=index)
    if chance_of_playing is not None:
        chance = pd.to_numeric(chance_of_playing, errors="coerce") / 100.0
        target = target.where(chance.isna(), chance)
    if status is not None:
        ruled_out = status.isin(["i", "s", "u", "n"])
        target = target.mask(ruled_out, 0.0)
        if chance_of_playing is not None:
            unquantified_doubt = (status == "d") & pd.to_numeric(
                chance_of_playing, errors="coerce"
            ).isna()
            target = target.mask(unquantified_doubt, 0.5)
    return target


def enforce_ceiling(probabilities: pd.DataFrame, ceiling) -> pd.DataFrame:
    """Scale each player's chance of featuring back down to his ceiling wherever it is above it.

    The steps after :func:`apply_availability` (the recalibration layer, the new-signing widening
    and the lineup constraint) all move probabilities for their own reasons, and none of them
    knows about the news. This is the last word: no player ends up likelier to feature than FPL
    says he is fit to.
    """
    out = probabilities.copy()
    ceiling = np.asarray(ceiling, dtype="float64")
    play = (out["p_full"] + out["p_cameo"]).to_numpy(dtype="float64")
    over = play > ceiling + 1e-12
    scale = np.ones_like(play)
    scale[over] = ceiling[over] / play[over]
    out["p_full"] = out["p_full"].to_numpy(dtype="float64") * scale
    out["p_cameo"] = out["p_cameo"].to_numpy(dtype="float64") * scale
    out["p_none"] = 1.0 - out["p_full"] - out["p_cameo"]
    if "expected_minutes" in out.columns:
        out["expected_minutes"] = out["p_cameo"] * 30.0 + out["p_full"] * 82.0
    return out


def apply_availability(
    predictions: pd.DataFrame,
    *,
    status: pd.Series | None = None,
    chance_of_playing: pd.Series | None = None,
) -> pd.DataFrame:
    """Fold today's injury and availability news into a historical-pattern prediction.

    The model cannot learn this from history because the dataset has no per-gameweek availability
    flags, so it is applied here instead.

    ``chance_of_playing_next_round`` is a **ceiling on availability, not a prediction of starting**,
    and the distinction is the whole subtlety here. A player with no news has a ceiling of 100%,
    which says nothing at all about whether he is first choice — a third-choice goalkeeper is
    perfectly available and still will not play.

    So the adjustment only ever *reduces* the model's probability, never raises it toward the
    ceiling. Treating the ceiling as a target instead forces every unflagged player to a 100%
    chance of playing, which flattens the entire squad-depth signal the minutes model exists to
    provide. In practice that promoted a backup goalkeeper to captain.

    Statuses: ``a`` available, ``d`` doubtful, ``i`` injured, ``s`` suspended, ``u`` unavailable,
    ``n`` on loan or otherwise not in the squad.
    """
    out = predictions.copy()
    play_probability = out["p_cameo"] + out["p_full"]
    target = availability_ceiling(out.index, status=status, chance_of_playing=chance_of_playing)

    # Capped at 1.0 so the ceiling can only ever pull a probability down. Without the cap, a
    # target of 1.0 (no news) divided by a modest predicted play probability produces a scale
    # above 1 and inflates every unflagged player toward certainty.
    scale = np.where(
        play_probability > 0,
        np.minimum(1.0, target / play_probability.replace(0, np.nan)),
        0.0,
    )
    scale = np.nan_to_num(scale, nan=0.0)

    # Returning from a knock usually means a shorter outing, so shift a fifth of the retained
    # full-appearance mass into the cameo class when a player is flagged at all.
    flagged = target < 1.0
    new_full = out["p_full"] * scale
    new_cameo = out["p_cameo"] * scale
    shift = np.where(flagged, new_full * 0.2, 0.0)
    out["p_full"] = new_full - shift
    out["p_cameo"] = new_cameo + shift
    out["p_none"] = 1.0 - out["p_full"] - out["p_cameo"]
    out["expected_minutes"] = out["p_cameo"] * 30.0 + out["p_full"] * 82.0
    return out


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def _solve_tilt(probabilities: np.ndarray, target: float, iterations: int = 80) -> float:
    """Find the shared log-odds shift that makes probabilities sum to ``target``.

    Bisection on lambda in ``sum(sigmoid(logit(p) + lambda)) == target``. Monotone in lambda, so
    bisection is reliable and needs no derivatives.
    """
    if len(probabilities) == 0:
        return 0.0
    logits = _logit(probabilities)
    low, high = -14.0, 14.0
    for _ in range(iterations):
        mid = (low + high) / 2
        total = 1.0 / (1.0 + np.exp(-(logits + mid)))
        if total.sum() < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2


# Expected players per team-match who reach sixty minutes. Eleven start, but ``p_full`` is the
# probability of a *full* appearance and roughly one starter in fourteen is withdrawn before the
# hour: P(60+ | started) is 0.93 in every season 2022-26 and the count of sixty-minute appearances
# per team-match runs 10.28-10.33. Forcing the sum to eleven predicted 220 such appearances in each
# of the first two 2026/27 gameweeks against 210 and 209 actual, and dilutes every player's share
# of his team's goals by the same seven percent.
FULL_APPEARANCES_PER_TEAM = 10.3

# A bench of three was the rule until 2022. The target the simulator actually uses is measured per
# season by :func:`measure_lineup`; this stands only when there is nothing to measure.
SUBSTITUTE_APPEARANCES_PER_TEAM = 3.0


@dataclass(slots=True)
class LineupTargets:
    """How many sixty-minute and shorter appearances a team makes per match, measured.

    The five-substitute rule moved cameos (1-59 minutes) from 3.2-3.5 a team-match in 2016-22
    to 4.6-4.9 in 2022-26. Calibrating to a hand-set three left the simulator a third of its
    cameos short in every recent season (34 simulated against 53 actual for midfielders a
    gameweek), and with them the appearance points and the minutes that earn substitutes a share
    of their team's goals.
    """

    full: float
    cameo: float
    seasons: tuple[str, ...] = ()


def measure_lineup(con, seasons: list[str]) -> LineupTargets | None:
    """Sixty-minute and cameo appearances per team-match in the given seasons, or None."""
    team_matches, full, cameo = con.execute(
        """
        WITH played AS (
            SELECT count(*) * 2 AS team_matches
            FROM fixtures
            WHERE list_contains(?, season) AND finished AND team_h_score IS NOT NULL
        ), appearances AS (
            SELECT sum((minutes >= 60)::INT) AS full_apps,
                   sum((minutes BETWEEN 1 AND 59)::INT) AS cameos
            FROM player_gw
            WHERE list_contains(?, season) AND position <> 'AM'
        )
        SELECT played.team_matches, appearances.full_apps, appearances.cameos
        FROM played, appearances
        """,
        [list(seasons), list(seasons)],
    ).fetchone()
    if not team_matches or full is None or cameo is None:
        return None
    return LineupTargets(
        full=float(full) / float(team_matches),
        cameo=float(cameo) / float(team_matches),
        seasons=tuple(seasons),
    )


def calibrate_to_lineup(
    probabilities: pd.DataFrame,
    team_match: pd.Series,
    *,
    starters: float = FULL_APPEARANCES_PER_TEAM,
    substitutes: float = SUBSTITUTE_APPEARANCES_PER_TEAM,
    fixed: np.ndarray | None = None,
) -> pd.DataFrame:
    """Rescale minutes probabilities so each team fields a legal number of players.

    The model predicts each player independently, which means nothing stops it from expecting
    seventeen players on the pitch for one club and seven for another. Measured across a real
    gameweek the spread was 7.2 to 17.7 expected players per team, against a true value of eleven
    starters plus three substitutes (see :data:`FULL_APPEARANCES_PER_TEAM` for why the target
    for the sixty-minute class is a little under eleven).

    That is not a cosmetic problem. The simulator distributes a team's goals among its players in
    proportion to rate times minutes, so an inflated squad-wide minutes total dilutes every
    individual's share. It penalises clubs whose threat is concentrated in one player — precisely
    the Haalands the optimiser most needs to price correctly — and flatters clubs with large,
    uncertain squads where the model spreads probability thinly.

    The adjustment is a shared shift in **log-odds**, solved per club so the probabilities sum to
    eleven starters and three substitutes.

    Working in log-odds rather than scaling the probabilities directly is what makes this safe.
    A multiplicative rescale has to be capped or it pushes nailed starters above 1.0 — and once
    capped, the entire shortfall is dumped on the players who still have headroom, inflating
    mid-probability ones absurdly. That is not hypothetical: it took Sessegnon, whose record is
    twenty full appearances in thirty-eight and whose raw probability was 0.61, and reported him at
    0.985 — a near-certain starter — which in turn made a 4.5m defender the third-highest scoring
    player in the league and the model's preferred captain.

    A log-odds shift has no such failure mode. It is monotone, so ordering is preserved exactly;
    it saturates naturally at 0 and 1, so no cap is needed; and it moves each player in proportion
    to how uncertain they already were, which is the correct distribution of the adjustment. A
    near-certain starter barely moves while a genuine squad player moves a lot.

    The shift can be large for a promoted club whose players have no Premier League record —
    Coventry's raw starters summed to 4.3 — and that is the honest answer: eleven of them will
    start, and we do not know which, so the probability spreads across the squad.

    ``fixed`` marks players held where they are: those carrying injury news. Without it a club
    with several doubts was short of eleven after the news, and the shift that filled it lifted
    the doubtful players too. Before GW16 of 2026/27 Calvert-Lewin, flagged 75%, came out 96%
    likely to feature, with two flagged Leeds team-mates beside him at 95% and 94%. Held, their
    share of the eleven and the three is taken as given and the shift fills the rest from the
    others, which is the redistribution the lineup step exists for.
    """
    out = probabilities.copy()
    groups = pd.Series(team_match).to_numpy()
    held = np.zeros(len(out), dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool)

    for column, target in (("p_full", starters), ("p_cameo", substitutes)):
        values = out[column].to_numpy(dtype="float64").copy()
        for _, indices in pd.Series(np.arange(len(values))).groupby(groups):
            index = indices.to_numpy()
            free = index[~held[index]]
            block = values[free]
            if len(block) == 0 or block.sum() <= 1e-9:
                continue
            goal = min(target - values[index[held[index]]].sum(), len(block) * 0.98)
            if goal <= 0:
                continue
            shift = _solve_tilt(block, goal)
            values[free] = 1.0 / (1.0 + np.exp(-(_logit(block) + shift)))
        out[column] = values

    # Keep the three classes a valid distribution. Where the two targets cannot both be met —
    # a club with an unusually short listed squad — starters take priority over substitutes,
    # since eleven players must take the field and the bench is what gets cut short.
    out["p_full"] = out["p_full"].clip(0.0, 1.0)
    out["p_cameo"] = out["p_cameo"].clip(lower=0.0).clip(upper=1.0 - out["p_full"])
    out["p_none"] = 1.0 - out["p_full"] - out["p_cameo"]
    out["expected_minutes"] = out["p_cameo"] * 30.0 + out["p_full"] * 82.0
    return out


def evaluate(model: MinutesModel, holdout: pd.DataFrame) -> dict[str, float]:
    """Calibration and sharpness on held-out seasons.

    Log loss and the Brier score are both reported against a base-rate baseline. Accuracy alone
    would be misleading — always predicting "full appearance" scores well on accuracy and is
    useless for deciding a captaincy.
    """
    usable = holdout.dropna(subset=["minutes_class"])
    if usable.empty:
        return {}

    predictions = model.predict(usable)
    probabilities = predictions[list(CLASS_LABELS)].to_numpy()
    actual = usable["minutes_class"].to_numpy(dtype="int64")
    onehot = np.zeros_like(probabilities)
    onehot[np.arange(len(actual)), actual] = 1.0

    clipped = np.clip(probabilities, 1e-9, 1.0)
    log_loss = float(-np.mean(np.log(clipped[np.arange(len(actual)), actual])))
    brier = float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1)))

    base_rates = np.bincount(actual, minlength=3) / len(actual)
    baseline_log_loss = float(-np.mean(np.log(np.clip(base_rates[actual], 1e-9, 1.0))))
    baseline_brier = float(np.mean(np.sum((base_rates[None, :] - onehot) ** 2, axis=1)))

    return {
        "n": int(len(usable)),
        "log_loss": log_loss,
        "baseline_log_loss": baseline_log_loss,
        "brier": brier,
        "baseline_brier": baseline_brier,
        "skill_vs_baseline": 1.0 - brier / baseline_brier,
        "accuracy": float(np.mean(np.argmax(probabilities, axis=1) == actual)),
    }


def reliability(model: MinutesModel, holdout: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed rate of a full appearance, in probability bins.

    Calibration matters more than ranking here. Bench Boost value is a sum of eleven-to-fifteen
    such probabilities, so a model that is systematically 10% optimistic about players starting
    will systematically overvalue the chip.
    """
    usable = holdout.dropna(subset=["minutes_class"])
    predicted = model.predict(usable)["p_full"].to_numpy()
    observed = (usable["minutes_class"].to_numpy() == CLASS_FULL).astype(float)

    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(predicted, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        mask = which == b
        if not mask.any():
            continue
        rows.append(
            {
                "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
                "n": int(mask.sum()),
                "predicted": float(predicted[mask].mean()),
                "observed": float(observed[mask].mean()),
            }
        )
    out = pd.DataFrame(rows)
    out["error"] = out["observed"] - out["predicted"]
    return out


@dataclass(slots=True)
class MinutesProfile:
    """How long a cameo and a full appearance last, by position, as measured in a season.

    The model above predicts the class; the length within it decides the goals conceded while a
    player is on the pitch, whether his clean sheet stands, and his share of his team's goals.
    A uniform draw over 60-90 had a starting keeper leave early in almost every simulated match:
    in 2017-26 keepers played the full ninety in 99.6% of their 60+ appearances, defenders in
    88%, midfielders in 62% and forwards in 54%, and outfield cameos averaged 21-23 minutes, not
    thirty.
    """

    cameo: dict[str, np.ndarray]  # position -> probability of each minute in CAMEO_RANGE
    full: dict[str, np.ndarray]  # position -> probability of each minute in FULL_RANGE
    seasons: tuple[str, ...] = ()

    def cdf(self, kind: str, position: str) -> np.ndarray | None:
        """Cumulative probabilities over the class's minutes, or None if never observed."""
        table = self.cameo if kind == "cameo" else self.full
        pmf = table.get(position)
        if pmf is None:
            return None
        cumulative = np.cumsum(pmf)
        cumulative[-1] = 1.0
        return cumulative


def measure_profile(con, seasons: list[str]) -> MinutesProfile:
    """Measure the minutes distribution within each class from the given seasons.

    Callers pass the last completed season before the one being projected, the same prior the
    bonus model uses: the five-substitute rule moved defenders' full-ninety share from about 92%
    to 83% in 2022-23, so pooling older seasons would carry the old game into the new one.
    """
    frame = con.execute(
        """
        SELECT position, minutes, count(*) AS n
        FROM player_gw_derived
        WHERE list_contains(?, season) AND minutes > 0
        GROUP BY position, minutes
        """,
        [list(seasons)],
    ).fetchdf()
    frame["position"] = normalise_positions(frame["position"])
    frame["minutes"] = frame["minutes"].astype(int).clip(upper=FULL_RANGE[1])

    cameo: dict[str, np.ndarray] = {}
    full: dict[str, np.ndarray] = {}
    for position, rows in frame.groupby("position"):
        for table, (low, high) in ((cameo, CAMEO_RANGE), (full, FULL_RANGE)):
            within = rows[(rows["minutes"] >= low) & (rows["minutes"] <= high)]
            counts = np.bincount(
                within["minutes"].to_numpy() - low,
                weights=within["n"].to_numpy(dtype="float64"),
                minlength=high - low + 1,
            )
            if counts.sum() > 0:
                table[str(position)] = counts / counts.sum()
    return MinutesProfile(cameo=cameo, full=full, seasons=tuple(seasons))
