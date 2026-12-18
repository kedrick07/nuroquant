"""Time one CUDA LSTM fit on the first real CPCV split without MLflow."""
import argparse

from models.cpcv import load_calendar, make_combos, make_groups, split_positions
from models.lstm import fit_lstm, resolve_device
from models.lstm_data import (
    blocked_positions, make_date_batches, select_date_batches,
    split_early_stopping_batches,
)
from models.runner import PANEL_PATH, load_panel
from models.tracking import SEEDS
from models.tuning import LSTM_FIXED, LSTM_GRID, lstm_config_name


def time_one_fit(
    tier, panel_path=PANEL_PATH, device=None, first_input_date=None
):
    device = resolve_device(device)
    if first_input_date is None:
        from features.config import FIRST_LSTM_INPUT_DATE
        first_input_date = FIRST_LSTM_INPUT_DATE
    panel = load_panel(panel_path)
    batches = make_date_batches(
        panel,
        tier,
        lookback=LSTM_FIXED["lookback"],
        min_input_date=first_input_date,
    )
    calendar, model_pos = load_calendar(panel_path)
    groups = make_groups(model_pos)
    combo = make_combos()[0]
    train_pos, test_pos = split_positions(
        model_pos, groups, combo, len(calendar), horizon=5, embargo=20
    )
    outer_batches = select_date_batches(
        batches,
        calendar,
        train_pos,
        blocked=blocked_positions(len(calendar), test_pos, 5, 20),
    )
    early_train, early_valid = split_early_stopping_batches(
        outer_batches,
        calendar,
        fraction=LSTM_FIXED["early_stopping_fraction"],
        purge=LSTM_FIXED["early_stopping_purge"],
    )
    _, fit_info = fit_lstm(
        early_train,
        early_valid,
        LSTM_GRID[0],
        SEEDS[0],
        device=device,
        max_epochs=LSTM_FIXED["max_epochs"],
        patience=LSTM_FIXED["patience"],
    )
    print(
        f"{tier} split 00 {combo} {lstm_config_name(LSTM_GRID[0])} "
        f"seed={SEEDS[0]} fit_seconds={fit_info['fit_time_seconds']:.3f}"
    )
    return fit_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Time one LSTM fit on a real CPCV split"
    )
    parser.add_argument("tier", choices=("F0", "F1"))
    args = parser.parse_args()
    time_one_fit(args.tier)
