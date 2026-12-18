"""Tuned LSTM over CPCV splits, logged to MLflow."""
import numpy as np
import pandas as pd
import torch

from models.lstm import fit_lstm, predict_lstm, resolve_device
from models.lstm_data import (
    blocked_positions, make_date_batches, select_date_batches,
    split_early_stopping_batches,
)
from models.runner import (
    PANEL_PATH, load_panel, parse_runner_args, run_cpcv_experiment,
)
from models.tracking import SEEDS
from models.tuning import (
    LSTM_FIXED, LSTM_GRID, LSTM_SEEDS, lstm_config_name, select_lstm_config,
)


def _input_start_date(first_input_date):
    if first_input_date is not None:
        return pd.Timestamp(first_input_date)
    from features.config import FIRST_LSTM_INPUT_DATE
    return pd.Timestamp(FIRST_LSTM_INPUT_DATE)


def _ordered_predictions(batches, predictions, test):
    prediction_index = pd.MultiIndex.from_product(
        [batches["dates"], batches["tickers"]], names=["date", "ticker"]
    )
    prediction_series = pd.Series(predictions.reshape(-1), index=prediction_index)
    test_index = pd.MultiIndex.from_frame(test[["date", "ticker"]])
    ordered = prediction_series.reindex(test_index).to_numpy()
    if len(ordered) != len(test) or not np.isfinite(ordered).all():
        raise RuntimeError("LSTM predictions do not align with outer test rows")
    return ordered


def _fit_metrics(inner_fits, refit_fits):
    metrics = {}
    for record in inner_fits:
        key = (
            f"inner_c{record['config']}_f{record['fold']}_"
            f"s{record['seed']}"
        )
        metrics[f"{key}_fit_seconds"] = float(record["fit_time_seconds"])
        metrics[f"{key}_epochs"] = int(record["epochs_used"])
    for record in refit_fits:
        key = f"refit_s{record['seed']}"
        metrics[f"{key}_fit_seconds"] = float(record["fit_time_seconds"])
        metrics[f"{key}_epochs"] = int(record["epochs_used"])
    if inner_fits:
        metrics["mean_inner_fit_seconds"] = float(np.mean([
            record["fit_time_seconds"] for record in inner_fits
        ]))
    if refit_fits:
        metrics["mean_refit_fit_seconds"] = float(np.mean([
            record["fit_time_seconds"] for record in refit_fits
        ]))
    return metrics


def run_lstm(
    tier,
    family="core",
    variant="main",
    splits=None,
    panel_path=PANEL_PATH,
    tracking_kwargs=None,
    device=None,
    first_input_date=None,
):
    device = resolve_device(device)
    panel = load_panel(panel_path)
    batches = make_date_batches(
        panel,
        tier,
        lookback=LSTM_FIXED["lookback"],
        min_input_date=_input_start_date(first_input_date),
    )

    def fit_predict_split(s, combo, train_pos, test_pos, train, test,
                          mr, calendar, features, weekly):
        outer_blocked = blocked_positions(
            len(calendar), test_pos, horizon=5, embargo=20
        )
        outer_batches = select_date_batches(
            batches, calendar, train_pos, blocked=outer_blocked
        )
        test_batches = select_date_batches(batches, calendar, test_pos)

        config, inner, inner_fits = select_lstm_config(
            outer_batches,
            mr,
            calendar,
            train_pos,
            weekly,
            grid=LSTM_GRID,
            seeds=LSTM_SEEDS,
            device=device,
        )
        early_train, early_valid = split_early_stopping_batches(
            outer_batches,
            calendar,
            fraction=LSTM_FIXED["early_stopping_fraction"],
            purge=LSTM_FIXED["early_stopping_purge"],
        )

        seed_predictions = []
        refit_fits = []
        for seed in SEEDS:
            model, fit_info = fit_lstm(
                early_train,
                early_valid,
                config,
                seed,
                device=device,
                max_epochs=LSTM_FIXED["max_epochs"],
                patience=LSTM_FIXED["patience"],
            )
            seed_predictions.append(
                predict_lstm(model, test_batches, device=device)
            )
            refit_fits.append({"seed": seed, **fit_info})

        predictions = np.mean(seed_predictions, axis=0)
        name = lstm_config_name(config)
        metrics = {
            "inner_best_ic": float(inner.max()),
            **_fit_metrics(inner_fits, refit_fits),
        }
        return (
            _ordered_predictions(test_batches, predictions, test),
            {
                "selected_config": name,
                "selected_hidden_size": config["hidden_size"],
                "selected_num_layers": config["num_layers"],
                "selected_dropout": config["dropout"],
            },
            metrics,
            {
                lstm_config_name(LSTM_GRID[idx]): float(value)
                for idx, value in inner.items()
            },
            name,
        )

    return run_cpcv_experiment(
        model_name="lstm",
        tier=tier,
        allowed_tiers=("F0", "F1"),
        family=family,
        variant=variant,
        splits=splits,
        seeds=SEEDS,
        parent_params={
            "torch_version": torch.__version__,
            "device": str(device),
            "fixed_params": str(LSTM_FIXED),
            "grid": str([lstm_config_name(config) for config in LSTM_GRID]),
            "seeds": ",".join(map(str, SEEDS)),
            "selection_metric": "mean_weekly_rank_ic",
        },
        fit_predict_split=fit_predict_split,
        panel_path=panel_path,
        tracking_kwargs=tracking_kwargs,
    )


if __name__ == "__main__":
    tier, family, variant, subset = parse_runner_args(
        "Run tuned LSTM over CPCV splits"
    )
    print("parent run:", run_lstm(tier, family, variant, subset))
