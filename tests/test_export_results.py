from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from models.cpcv import make_combos, make_groups
from models.export_results import _parent_runs, compute_trial_outputs
from models.runner import weekly_eval_dates


@pytest.fixture
def synthetic_predictions():
    calendar = pd.bdate_range("2019-03-04", periods=1217)
    model_pos = np.arange(19, 1212)
    groups = make_groups(model_pos)
    combos = make_combos()
    weekly_dates = weekly_eval_dates(calendar, model_pos)
    predictions = {}

    for split_idx, combo in enumerate(combos):
        test_pos = np.concatenate([groups[group] for group in combo])
        rows = []
        for date in calendar[test_pos]:
            target = np.arange(1, 6, dtype=float)
            for ticker, target_ret5 in enumerate(target):
                rows.append({
                    "date": date,
                    "ticker": f"stock_{ticker}",
                    "target_ret5": target_ret5,
                    "pred": target_ret5,
                })
        predictions[split_idx] = pd.DataFrame(rows)

    return calendar, model_pos, weekly_dates, predictions


def _export_synthetic(synthetic_predictions, predictions=None, metrics=None):
    calendar, model_pos, _, original_predictions = synthetic_predictions
    predictions = predictions or original_predictions
    metrics = metrics or {split_idx: 1.0 for split_idx in range(28)}
    return compute_trial_outputs(
        trial_id="xgboost_F0_main",
        split_predictions=predictions,
        split_metrics=metrics,
        calendar=calendar,
        model_pos=model_pos,
        parent_mean_split_weekly_ic=float(np.mean(list(metrics.values()))),
    )


def test_perfect_predictor_has_path_ic_one(synthetic_predictions):
    weekly, mean_path_ic = _export_synthetic(synthetic_predictions)

    assert len(weekly) == 239
    assert weekly["mean_path_ic"].to_numpy() == pytest.approx(np.ones(239))
    assert mean_path_ic == pytest.approx(1.0)


def test_reversed_predictor_has_path_ic_minus_one(synthetic_predictions):
    _, _, _, original = synthetic_predictions
    reversed_predictions = {}
    for split_idx, frame in original.items():
        reversed_frame = frame.copy()
        reversed_frame["pred"] = -reversed_frame["target_ret5"]
        reversed_predictions[split_idx] = reversed_frame
    metrics = {split_idx: -1.0 for split_idx in range(28)}

    weekly, mean_path_ic = _export_synthetic(
        synthetic_predictions, reversed_predictions, metrics
    )

    assert weekly["mean_path_ic"].to_numpy() == pytest.approx(-np.ones(239))
    assert mean_path_ic == pytest.approx(-1.0)


def test_missing_weekly_date_fails(synthetic_predictions):
    _, _, weekly_dates, original = synthetic_predictions
    missing_date = weekly_dates[20]
    predictions = {
        split_idx: frame[frame["date"] != missing_date].copy()
        for split_idx, frame in original.items()
    }

    with pytest.raises(RuntimeError, match=r"split \d+: missing weekly date"):
        _export_synthetic(synthetic_predictions, predictions)


def test_artifact_metric_mismatch_reports_split_index(synthetic_predictions):
    metrics = {split_idx: 1.0 for split_idx in range(28)}
    metrics[7] = 0.9

    with pytest.raises(RuntimeError, match=r"split 7: artifact mean weekly IC"):
        _export_synthetic(synthetic_predictions, metrics=metrics)


def test_duplicate_finished_counted_parents_list_run_ids():
    def parent(run_id):
        return SimpleNamespace(
            data=SimpleNamespace(tags={
                "trial_id": "xgboost_F0_main",
                "trial_family": "core",
                "counts_toward_N": "true",
            }),
            info=SimpleNamespace(status="FINISHED", run_id=run_id),
        )

    class FakeClient:
        def search_runs(self, experiment_ids, max_results):
            return [parent("run-one"), parent("run-two")]

    with pytest.raises(RuntimeError) as error:
        _parent_runs(FakeClient(), "synthetic-experiment")

    assert "run-one" in str(error.value)
    assert "run-two" in str(error.value)
