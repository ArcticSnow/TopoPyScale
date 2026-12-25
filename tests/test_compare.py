"""Tests for the comparison metrics in topo_compare."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("seaborn")

from TopoPyScale import topo_compare as tc


def test_correct_trend_rmse_with_cancelling_errors():
    # errors of -1, 1, -1, 1: the bias is 0 but the RMSE is 1
    df = pd.DataFrame({'obs': [1., 3., 3., 5.], 'dow': [2., 2., 4., 4.]})
    metrics = tc.correct_trend(df, apply_correction=False)
    assert metrics['bias'] == 0
    assert metrics['RMSE'] == 1.0


def test_correct_trend_rmse_matches_definition():
    rng = np.random.default_rng(0)
    obs = rng.normal(0, 5, 200)
    dow = obs + rng.normal(1, 2, 200)
    df = pd.DataFrame({'obs': obs, 'dow': dow})
    metrics = tc.correct_trend(df, apply_correction=False)
    expected = np.sqrt(np.mean((obs - dow) ** 2))
    assert metrics['RMSE'] == pytest.approx(expected, abs=0.05)
