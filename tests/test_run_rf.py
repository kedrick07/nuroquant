import numpy as np
import pandas as pd

from models import run_rf
from models.tuning import RF_GRID, RF_SEEDS


def test_rf_runner_wires_seed_averaged_fit_into_shared_cpcv(monkeypatch):
    config = RF_GRID[0]
    inner = pd.Series([0.1, 0.2, 0.3, 0.4], index=range(4))
    tuning_calls = []
    model_seeds = []
    captured = {}

    def fake_select(mr, calendar, train_pos, features, weekly):
        tuning_calls.append((mr, calendar, train_pos, features, weekly))
        return config, inner

    class FakeModel:
        def __init__(self, seed):
            self.seed = seed

        def fit(self, features, target):
            assert list(features.columns) == ["f1"]
            assert len(target) == 2
            return self

        def predict(self, features):
            return np.full(len(features), self.seed, dtype=float)

    def fake_rf_model(selected_config, seed):
        assert selected_config is config
        model_seeds.append(seed)
        return FakeModel(seed)

    def fake_run_cpcv_experiment(**kwargs):
        captured.update(kwargs)
        calendar = pd.date_range("2020-01-01", periods=4)
        train_pos, test_pos = np.array([0, 1]), np.array([2, 3])
        train = pd.DataFrame({"f1": [1.0, 2.0], "target_rank": [0.1, -0.1]})
        test = pd.DataFrame({"f1": [3.0, 4.0]})
        captured["fit_result"] = kwargs["fit_predict_split"](
            0, (0, 1), train_pos, test_pos, train, test,
            train, calendar, ["f1"], calendar[::2],
        )
        return "parent-run-id"

    monkeypatch.setattr(run_rf, "select_rf_config", fake_select)
    monkeypatch.setattr(run_rf, "rf_model", fake_rf_model)
    monkeypatch.setattr(run_rf, "run_cpcv_experiment", fake_run_cpcv_experiment)

    result = run_rf.run_rf(
        "F1", family="smoke", variant="test", splits=[0],
        panel_path="test-panel.parquet", tracking_kwargs={"db_path": "test.db"},
    )

    fit_result = captured["fit_result"]
    assert len(fit_result) == 5
    pred, params, metrics, inner_scores, summary = fit_result
    assert result == "parent-run-id"
    assert captured["model_name"] == "random_forest"
    assert captured["allowed_tiers"] == ("F0", "F1")
    assert captured["seeds"] == RF_SEEDS
    assert captured["family"] == "smoke"
    assert captured["variant"] == "test"
    assert captured["splits"] == [0]
    assert captured["panel_path"] == "test-panel.parquet"
    assert captured["tracking_kwargs"] == {"db_path": "test.db"}
    assert captured["parent_params"]["inner_folds"] == 4
    assert captured["parent_params"]["selection_metric"] == "mean_weekly_rank_ic"
    assert len(tuning_calls) == 1
    assert model_seeds == list(RF_SEEDS)
    np.testing.assert_array_equal(pred, np.full(2, 43.0))
    assert params["selected_config"] == "leaf5_mfsqrt"
    assert params["selected_min_samples_leaf"] == 5
    assert params["selected_max_features"] == "sqrt"
    assert metrics == {"inner_best_ic": 0.4}
    assert inner_scores["leaf5_mfsqrt"] == 0.1
    assert summary == "leaf5_mfsqrt"
