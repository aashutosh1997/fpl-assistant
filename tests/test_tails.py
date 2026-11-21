"""Tests for the distribution checks: hand-built forecasts whose calibration is known.

A forecast whose scores are drawn from itself must come out calibrated on every check; one that
is too narrow must show it in the PIT and the quantile tails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fplass.backtest import tails
from fplass.backtest.tails import BUCKETS, PMF


def _poisson_pmf(mean: float) -> np.ndarray:
    k = np.arange(BUCKETS)
    logs = k * np.log(mean) - mean - np.array([np.sum(np.log(np.arange(1, j + 1))) for j in k])
    pmf = np.exp(logs)
    pmf[-1] += max(0.0, 1 - pmf.sum())
    return pmf / pmf.sum()


def forecasts(n: int = 20_000, *, narrow: bool = False, seed: int = 1) -> pd.DataFrame:
    """Rows with a pmf and a score drawn from the true distribution.

    With ``narrow`` the stated pmf is a tighter one around the same mean than the truth. The
    seed must differ from the PIT's own (0), or its uniforms would echo the means drawn here.
    """
    rng = np.random.default_rng(seed)
    means = rng.uniform(1.0, 7.0, n)
    stated, scores = [], []
    for mean in means:
        truth = _poisson_pmf(mean)
        scores.append(int(rng.choice(BUCKETS, p=truth)))
        if narrow:
            tight = np.zeros(BUCKETS)
            centre = int(round(mean))
            tight[max(centre - 1, 0) : centre + 2] = 1.0
            stated.append(tight / tight.sum())
        else:
            stated.append(truth)
    frame = pd.DataFrame(np.array(stated), columns=PMF)
    frame["total_points"] = scores
    frame["ep_mean"] = means
    frame["position"] = rng.choice(["DEF", "MID", "FWD"], n)
    frame["season"] = "2024-25"
    frame["as_of_gw"] = np.arange(n) // 50
    return frame


def test_bucket_probabilities_clip_the_ends_and_sum_to_one():
    points = np.array([[-2, 3, 25], [0, 3, 20], [1, 4, 19], [0, 3, 2]])
    pmf = tails.bucket_probabilities(points)
    assert pmf.shape == (3, BUCKETS)
    assert pmf.sum(axis=1) == pytest.approx(np.ones(3))
    assert pmf[0, 0] == pytest.approx(0.75)  # -2 and three zeros all land in "nothing or less"
    assert pmf[2, 20] == pytest.approx(0.5)  # 25 and 20 share the top bucket
    assert pmf[1, 3] == pytest.approx(0.75)


def test_a_forecast_drawn_from_itself_is_calibrated():
    frame = forecasts()
    table = tails.reliability(frame, 6)
    big = table[table["n"] > 500]
    assert np.abs(big["observed"] - big["predicted"]).max() < 0.03
    assert tails.pit(frame).to_numpy() == pytest.approx(np.full(10, 0.1), abs=0.015)
    quantiles = tails.quantile_tails(frame).set_index("tail")
    assert quantiles["observed"].to_numpy() == pytest.approx(
        quantiles["forecast"].to_numpy(), abs=0.015
    )
    assert (tails.brier_skill(frame, 6)["skill"] > 0).all()


def test_a_forecast_too_narrow_shows_in_the_pit_and_the_tails():
    frame = forecasts(narrow=True)
    shares = tails.pit(frame).to_numpy()
    assert shares[0] + shares[-1] > 0.3  # U-shaped: scores land outside what it allowed
    above = tails.quantile_tails(frame).set_index("tail").loc["above P90"]
    assert above["observed"] > above["forecast"] + 0.1


def test_captaincy_scores_each_rule_on_what_its_pick_actually_got():
    pmf_safe = np.zeros(BUCKETS)
    pmf_safe[5] = 1.0  # always five: the higher mean, no haul
    pmf_swing = np.zeros(BUCKETS)
    pmf_swing[0], pmf_swing[12] = 0.65, 0.35  # mean 4.2, a 35% haul
    frame = pd.DataFrame([pmf_safe, pmf_swing], columns=PMF)
    frame["ep_mean"] = [5.0, 4.2]
    frame["total_points"] = [5, 12]
    frame["season"] = "2024-25"
    frame["as_of_gw"] = 1
    picks = tails.captaincy(frame).iloc[0]
    assert picks["mean"] == 5 and picks["haul"] == 12 and picks["p90"] == 12
    assert picks["best"] == 12
    summary = tails.captaincy_summary(tails.captaincy(frame)).set_index("season")
    assert summary.loc["all", "haul_vs_mean"] == pytest.approx(7.0)
