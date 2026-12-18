import numpy as np
import pandas as pd
import pytest
import torch

from models.lstm import (
    DateBatchedLSTM, fit_lstm, predict_lstm, resolve_device,
)
from models.tuning import (
    LSTM_FIXED, LSTM_GRID, LSTM_SEEDS, inner_splits, lstm_complexity,
    select_lstm_config,
)


def make_batches(seed=0, n_dates=6, n_stocks=4, lookback=5, n_features=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_dates, n_stocks, lookback, n_features)).astype(
        np.float32
    )
    y = rng.normal(size=(n_dates, n_stocks)).astype(np.float32)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    return {
        "dates": dates,
        "tickers": np.asarray([f"T{i}" for i in range(n_stocks)]),
        "X": X,
        "y": y,
        "window_dates": np.tile(dates.to_numpy(), (n_dates, 1)),
    }


def tiny_config():
    return {"hidden_size": 4, "num_layers": 1, "dropout": 0.25}


def test_lstm_grid_seeds_and_budget_are_pinned():
    assert len(LSTM_GRID) == 8
    assert {
        (config["hidden_size"], config["num_layers"], config["dropout"])
        for config in LSTM_GRID
    } == {
        (hidden, layers, dropout)
        for hidden in (32, 64)
        for layers in (1, 2)
        for dropout in (0.2, 0.4)
    }
    assert LSTM_SEEDS == (42, 43, 44)
    assert LSTM_FIXED == {
        "lookback": 20,
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "max_epochs": 50,
        "patience": 5,
        "early_stopping_fraction": 0.15,
        "early_stopping_purge": 5,
        "inner_folds": 2,
    }


def test_one_layer_applies_output_dropout_not_lstm_dropout():
    model = DateBatchedLSTM(
        n_features=3, hidden_size=4, num_layers=1, dropout=0.8
    )
    assert model.lstm.dropout == 0
    assert model.dropout.p == 0.8
    model.train()
    inputs = torch.ones(32, 5, 3)

    first = model(inputs)
    second = model(inputs)

    assert not torch.equal(first, second)


def test_cpu_fit_is_seed_deterministic_and_predictions_are_finite():
    train = make_batches(seed=1)
    validation = make_batches(seed=2, n_dates=3)

    first_model, first_info = fit_lstm(
        train, validation, tiny_config(), 42, device="cpu",
        max_epochs=3, patience=2,
    )
    second_model, second_info = fit_lstm(
        train, validation, tiny_config(), 42, device="cpu",
        max_epochs=3, patience=2,
    )

    for name, value in first_model.state_dict().items():
        torch.testing.assert_close(value, second_model.state_dict()[name], rtol=0, atol=0)
    assert first_info["epochs_used"] == second_info["epochs_used"]
    assert np.isfinite(first_info["fit_time_seconds"])
    prediction = predict_lstm(first_model, validation, device="cpu")
    assert prediction.shape == validation["y"].shape
    assert np.isfinite(prediction).all()


def test_non_finite_fit_inputs_fail_explicitly():
    train = make_batches()
    train["X"][0, 0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        fit_lstm(
            train, make_batches(n_dates=3), tiny_config(), 42,
            device="cpu", max_epochs=1,
        )


def test_non_finite_predictions_fail_explicitly():
    model = DateBatchedLSTM(3, 4, 1, 0.2)
    with torch.no_grad():
        model.linear.weight.fill_(float("nan"))

    with pytest.raises(FloatingPointError, match="predictions became non-finite"):
        predict_lstm(model, make_batches(n_dates=1), device="cpu")


def test_default_device_fails_clearly_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="require CUDA"):
        resolve_device()


def test_lstm_config_ties_prefer_simpler_model(monkeypatch):
    grid = [
        {"hidden_size": 64, "num_layers": 2, "dropout": 0.2},
        {"hidden_size": 32, "num_layers": 1, "dropout": 0.2},
        {"hidden_size": 32, "num_layers": 1, "dropout": 0.4},
    ]
    monkeypatch.setattr(
        "models.tuning.inner_splits",
        lambda *args, **kwargs: [(np.arange(0, 10), np.arange(20, 25)),
                                 (np.arange(30, 40), np.arange(50, 55))],
    )
    monkeypatch.setattr(
        "models.tuning.select_date_batches",
        lambda batches, calendar, positions, blocked=None: batches,
    )
    monkeypatch.setattr(
        "models.tuning.split_early_stopping_batches",
        lambda batches, calendar, fraction, purge: (batches, batches),
    )

    class FakeModel:
        pass

    monkeypatch.setattr(
        "models.tuning.fit_lstm",
        lambda *args, **kwargs: (FakeModel(), {
            "epochs_used": 1, "fit_time_seconds": 0.01,
        }),
    )
    monkeypatch.setattr(
        "models.tuning.predict_lstm",
        lambda model, batches, device=None: np.tile(
            np.arange(4), (len(batches["dates"]), 1)
        ),
    )
    monkeypatch.setattr(
        "models.tuning._fold_mean_ic", lambda scored: 0.25
    )
    batches = make_batches(n_dates=60)
    batches["dates"] = pd.bdate_range("2020-01-01", periods=60)
    calendar = pd.bdate_range("2020-01-01", periods=60)
    mr = pd.DataFrame({
        "date": np.repeat(calendar, 4),
        "ticker": np.tile(batches["tickers"], 60),
        "target_ret5": np.tile(np.arange(4), 60),
    })

    best, scores, records = select_lstm_config(
        batches,
        mr,
        calendar,
        np.arange(60),
        calendar[::5],
        grid=grid,
        seeds=(42,),
        device="cpu",
    )

    assert best == grid[2]
    assert scores.tolist() == [0.25, 0.25, 0.25]
    assert len(records) == 6
    assert lstm_complexity(best) < lstm_complexity(grid[1])


def test_inner_fits_and_scores_respect_purged_validation_boundaries(monkeypatch):
    calendar = pd.bdate_range("2020-01-01", periods=200)
    tickers = np.asarray([f"T{i:02}" for i in range(30)])
    dates = calendar[20:180]
    rng = np.random.default_rng(42)
    batches = {
        "dates": dates,
        "tickers": tickers,
        "X": rng.normal(size=(len(dates), 30, 20, 2)).astype(np.float32),
        "y": np.tile(np.arange(30), (len(dates), 1)).astype(np.float32),
        "window_dates": np.stack([
            calendar[position - 19:position + 1]
            for position in range(20, 180)
        ]),
    }
    mr = pd.DataFrame({
        "date": np.repeat(dates, len(tickers)),
        "ticker": np.tile(tickers, len(dates)),
        "target_ret5": np.tile(np.arange(30), len(dates)),
    })
    outer_train = np.arange(20, 180)
    folds = [
        valid for _, valid in inner_splits(
            outer_train, len(calendar), n_splits=2
        )
    ]
    fit_calls = []

    class FakeModel:
        pass

    def fake_fit(train, validation, config, seed, **kwargs):
        fit_calls.append((train, validation))
        return FakeModel(), {"epochs_used": 1, "fit_time_seconds": 0.01}

    monkeypatch.setattr("models.tuning.fit_lstm", fake_fit)
    monkeypatch.setattr(
        "models.tuning.predict_lstm",
        lambda model, selected, device=None: np.tile(
            np.arange(30), (len(selected["dates"]), 1)
        ),
    )

    select_lstm_config(
        batches,
        mr,
        calendar,
        outer_train,
        calendar[::5],
        grid=[LSTM_GRID[0]],
        seeds=(42,),
        device="cpu",
    )

    assert len(fit_calls) == 2
    for (train, early_valid), inner_valid_positions in zip(fit_calls, folds):
        validation_dates = set(calendar[inner_valid_positions])
        assert not validation_dates.intersection(train["dates"])
        assert not validation_dates.intersection(early_valid["dates"])
        blocked = np.zeros(len(calendar), dtype=bool)
        for position in inner_valid_positions:
            blocked[max(0, position - 5):position + 21] = True
        train_window_positions = calendar.get_indexer(
            pd.DatetimeIndex(train["window_dates"].reshape(-1))
        ).reshape(train["window_dates"].shape)
        assert not blocked[train_window_positions].any()
