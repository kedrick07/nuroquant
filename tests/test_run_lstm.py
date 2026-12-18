import numpy as np
import pandas as pd
import pytest
import torch
from mlflow.tracking import MlflowClient

from models import run_lstm
from models.cpcv import make_combos, make_groups, split_positions
from models.runner import F0, F1_EXTRA
from models.tracking import setup
from models.tuning import LSTM_GRID


def synthetic_panel():
    dates = pd.bdate_range("2019-01-01", periods=180)
    tickers = [f"T{i:02}" for i in range(30)]
    rows = []
    features = F0 + F1_EXTRA
    for date_idx, date in enumerate(dates):
        for ticker_idx, ticker in enumerate(tickers):
            rank = (ticker_idx - 14.5) / 30
            row = {
                "date": date,
                "ticker": ticker,
                "model_row": date_idx >= 20,
                "target_rank": rank if date_idx >= 20 else np.nan,
                "target_ret5": rank if date_idx >= 20 else np.nan,
            }
            row.update({
                feature: (date_idx + ticker_idx / 30) / 200
                for feature in features
            })
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("tier", ["F0", "F1"])
def test_runner_uses_temporary_tracking_and_never_fits_outer_test_dates(
    tier, tmp_path, monkeypatch
):
    panel = synthetic_panel()
    panel_path = tmp_path / "panel.parquet"
    panel.to_parquet(panel_path, index=False)
    setup(
        db_path=tmp_path / "tracking.db",
        artifact_dir=tmp_path / "artifacts",
        experiment=f"lstm-{tier}",
    )
    calendar = pd.DatetimeIndex(sorted(panel["date"].unique()))
    model_pos = np.flatnonzero(
        panel.groupby("date")["model_row"].first().sort_index().to_numpy(bool)
    )
    test_positions = np.concatenate([
        make_groups(model_pos)[group] for group in make_combos()[0]
    ])
    test_dates = set(calendar[test_positions])
    fit_dates = []

    class FakeModel:
        pass

    def fake_select(batches, mr, calendar_arg, train_pos, weekly, **kwargs):
        assert not test_dates.intersection(batches["dates"])
        assert not test_dates.intersection(
            pd.DatetimeIndex(batches["window_dates"].reshape(-1))
        )
        return LSTM_GRID[0], pd.Series([0.1]), []

    def fake_fit(train, validation, config, seed, **kwargs):
        assert not test_dates.intersection(train["dates"])
        assert not test_dates.intersection(validation["dates"])
        assert not test_dates.intersection(
            pd.DatetimeIndex(train["window_dates"].reshape(-1))
        )
        assert not test_dates.intersection(
            pd.DatetimeIndex(validation["window_dates"].reshape(-1))
        )
        fit_dates.append((tuple(train["dates"]), seed))
        return FakeModel(), {"epochs_used": 2, "fit_time_seconds": 0.01}

    monkeypatch.setattr(run_lstm, "select_lstm_config", fake_select)
    monkeypatch.setattr(run_lstm, "fit_lstm", fake_fit)
    monkeypatch.setattr(
        run_lstm,
        "predict_lstm",
        lambda model, batches, device=None: batches["y"].copy(),
    )
    run_id = run_lstm.run_lstm(
        tier,
        family="smoke",
        variant="main",
        splits=[0],
        panel_path=panel_path,
        tracking_kwargs={
            "db_path": tmp_path / "tracking.db",
            "artifact_dir": tmp_path / "artifacts",
            "experiment": f"lstm-{tier}",
        },
        device="cpu",
        first_input_date=calendar[0],
    )

    client = MlflowClient()
    parent = client.get_run(run_id)
    assert parent.data.tags["trial_id"] == f"lstm_{tier}_main"
    assert parent.data.tags["trial_family"] == "smoke"
    assert parent.data.tags["counts_toward_N"] == "false"
    assert parent.data.tags["seeds"] == "42,43,44"
    assert parent.info.run_name.startswith(f"lstm_{tier}_main_smoke_")
    assert parent.data.params["device"] == "cpu"
    assert parent.data.params["torch_version"] == torch.__version__
    assert len(fit_dates) == 3
    child_runs = client.search_runs(
        [parent.info.experiment_id],
        filter_string=f"tags.`mlflow.parentRunId` = '{run_id}'",
    )
    assert len(child_runs) == 1
    assert "refit_s42_fit_seconds" in child_runs[0].data.metrics
    assert "refit_s42_epochs" in child_runs[0].data.metrics
    assert len(client.list_artifacts(child_runs[0].info.run_id, "predictions")) == 1
