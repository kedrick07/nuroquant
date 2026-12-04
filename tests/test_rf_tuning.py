import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from models.tuning import (
    RF_FIXED,
    RF_GRID,
    RF_SEEDS,
    rf_complexity,
    select_rf_config,
)


FEATURES = ["f1", "f2"]


def make_panel(n_dates=200, n_tickers=12, seed=0):
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range("2020-01-01", periods=n_dates)
    rows = []
    for date in calendar:
        x = rng.normal(size=(n_tickers, 2))
        y = x[:, 0] + rng.normal(size=n_tickers)
        for ticker in range(n_tickers):
            rows.append({
                "date": date,
                "ticker": f"T{ticker}",
                "f1": x[ticker, 0],
                "f2": x[ticker, 1],
                "target_rank": y[ticker],
                "target_ret5": y[ticker],
            })
    return calendar, pd.DataFrame(rows)


def tune(mr, calendar, outer, grid=RF_GRID, seeds=(42,)):
    return select_rf_config(
        mr, calendar, outer, FEATURES, calendar[::5], grid=grid, seeds=seeds
    )


@pytest.fixture(autouse=True)
def reduce_forest_size(monkeypatch):
    def small_rf(config, seed):
        fixed = {**RF_FIXED, "n_estimators": 8, "n_jobs": 1}
        return RandomForestRegressor(**fixed, **config, random_state=seed)

    monkeypatch.setattr("models.tuning.rf_model", small_rf)


def test_selects_registered_config_and_returns_finite_scores():
    calendar, mr = make_panel()
    best, scores = tune(mr, calendar, np.arange(120))

    assert best in RF_GRID
    assert list(scores.index) == list(range(len(RF_GRID)))
    assert np.isfinite(scores.to_numpy()).all()


def test_ignores_rows_outside_outer_train():
    calendar, mr = make_panel()
    outer = np.arange(120)
    poisoned = mr.copy()
    outside = ~poisoned["date"].isin(calendar[outer])
    poisoned.loc[outside, FEATURES + ["target_rank", "target_ret5"]] = np.nan

    best_clean, scores_clean = tune(mr, calendar, outer)
    best_poisoned, scores_poisoned = tune(poisoned, calendar, outer)

    assert best_clean == best_poisoned
    pd.testing.assert_series_equal(scores_clean, scores_poisoned)


def test_selection_is_deterministic():
    calendar, mr = make_panel()
    first = tune(mr, calendar, np.arange(120))
    second = tune(mr, calendar, np.arange(120))

    assert first[0] == second[0]
    pd.testing.assert_series_equal(first[1], second[1])


def test_uses_all_three_seeds_in_each_inner_fold(monkeypatch):
    class FakeModel:
        def fit(self, features, target):
            return self

        def predict(self, features):
            return np.arange(len(features))

    calls = []

    def fake_rf(config, seed):
        calls.append(seed)
        return FakeModel()

    monkeypatch.setattr("models.tuning.rf_model", fake_rf)
    calendar, mr = make_panel()

    select_rf_config(
        mr, calendar, np.arange(120), FEATURES, calendar[::5], grid=RF_GRID[:1]
    )

    assert calls == list(RF_SEEDS) * 4


def test_ties_prefer_simpler_registered_configuration(monkeypatch):
    class FakeModel:
        def fit(self, features, target):
            return self

        def predict(self, features):
            return np.arange(len(features))

    monkeypatch.setattr("models.tuning.rf_model", lambda config, seed: FakeModel())
    monkeypatch.setattr(
        "models.tuning.rank_ic_by_date",
        lambda scored: pd.Series([0.1]),
    )
    calendar, mr = make_panel()

    best, _ = tune(mr, calendar, np.arange(120))

    assert best == {"min_samples_leaf": 20, "max_features": "sqrt"}
    assert rf_complexity(best) < rf_complexity(
        {"min_samples_leaf": 20, "max_features": 0.5}
    )


def test_non_finite_fold_invalidates_candidate(monkeypatch):
    class FakeModel:
        def fit(self, features, target):
            return self

        def predict(self, features):
            return np.arange(len(features))

    calls = {"count": 0}

    def fake_ic(scored):
        calls["count"] += 1
        value = np.nan if calls["count"] == 1 else 0.1
        return pd.Series([value])

    monkeypatch.setattr("models.tuning.rf_model", lambda config, seed: FakeModel())
    monkeypatch.setattr("models.tuning.rank_ic_by_date", fake_ic)
    calendar, mr = make_panel()

    best, scores = tune(mr, calendar, np.arange(120))

    assert best in RF_GRID[1:]
    assert np.isnan(scores.loc[0])


def test_pre_registered_grid_seeds_and_budget():
    assert RF_GRID == [
        {"min_samples_leaf": 5, "max_features": "sqrt"},
        {"min_samples_leaf": 5, "max_features": 0.5},
        {"min_samples_leaf": 20, "max_features": "sqrt"},
        {"min_samples_leaf": 20, "max_features": 0.5},
    ]
    assert RF_SEEDS == (42, 43, 44)
    assert {
        "criterion": RF_FIXED["criterion"],
        "bootstrap": RF_FIXED["bootstrap"],
        "max_depth": RF_FIXED["max_depth"],
        "max_samples": RF_FIXED["max_samples"],
        "min_samples_split": RF_FIXED["min_samples_split"],
        "n_estimators": RF_FIXED["n_estimators"],
    } == {
        "criterion": "squared_error",
        "bootstrap": True,
        "max_depth": None,
        "max_samples": None,
        "min_samples_split": 2,
        "n_estimators": 200,
    }
