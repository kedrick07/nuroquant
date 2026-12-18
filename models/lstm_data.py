"""Build leakage-safe, date-batched LSTM feature windows."""
import numpy as np
import pandas as pd

from models.cpcv import make_groups, split_positions
from models.runner import tier_features


MIN_INPUT_DATE = pd.Timestamp("2019-03-04")


def _validate_panel(panel, tier):
    features = tier_features(tier)
    required = {"date", "ticker", "model_row", "target_rank", *features}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"panel is missing required columns: {sorted(missing)}")

    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame["date"].isna().any():
        raise ValueError("panel contains a missing date")
    if frame.duplicated(["date", "ticker"]).any():
        raise ValueError("panel contains duplicate (date, ticker) rows")
    if frame["ticker"].isna().any():
        raise ValueError("panel contains a missing ticker")
    if frame["model_row"].isna().any():
        raise ValueError("panel contains a missing model_row value")

    model_flags = frame.groupby("date")["model_row"].nunique()
    if model_flags.gt(1).any():
        raise ValueError("model_row must be consistent within each date")

    tickers = tuple(sorted(frame["ticker"].unique()))
    per_date_tickers = frame.groupby("date")["ticker"].agg(set)
    if any(tickers_for_date != set(tickers) for tickers_for_date in per_date_tickers):
        raise ValueError("every date must contain the same stock universe")
    return frame.sort_values(["date", "ticker"]).reset_index(drop=True), features, tickers


def make_date_batches(
    panel, tier, lookback, dates=None, min_input_date=MIN_INPUT_DATE
):
    """Return arrays shaped as dates × stocks × lookback × features."""
    if not isinstance(lookback, int) or lookback < 1:
        raise ValueError("lookback must be a positive integer")
    min_input_date = pd.Timestamp(min_input_date)
    frame, features, tickers = _validate_panel(panel, tier)
    calendar = pd.DatetimeIndex(sorted(frame["date"].unique()))
    date_positions = {date: idx for idx, date in enumerate(calendar)}
    by_date = {
        date: group.set_index("ticker").reindex(tickers)
        for date, group in frame.groupby("date", sort=True)
    }

    if dates is None:
        target_dates = pd.DatetimeIndex(
            frame.loc[frame["model_row"].astype(bool), "date"].drop_duplicates()
        ).sort_values()
    else:
        target_dates = pd.DatetimeIndex(
            pd.to_datetime(dates, errors="raise")
        ).sort_values()
        if target_dates.has_duplicates:
            raise ValueError("requested target dates must be unique")
        unknown = target_dates.difference(calendar)
        if len(unknown):
            raise ValueError(f"requested target dates absent from panel: {list(unknown)}")
        flags = frame.set_index("date")["model_row"]
        invalid = [date for date in target_dates if not bool(flags.loc[date].iloc[0])]
        if invalid:
            raise ValueError(f"requested target dates are not model rows: {invalid}")

    feature_batches = []
    target_batches = []
    window_dates = []
    output_dates = []
    for target_date in target_dates:
        end = date_positions[target_date]
        start = end - lookback + 1
        if start < 0:
            continue
        input_dates = calendar[start:end + 1]
        if input_dates[0] < min_input_date:
            continue

        per_date = [
            by_date[date][list(features)].to_numpy(dtype=np.float64)
            for date in input_dates
        ]
        window = np.stack(per_date, axis=0).transpose(1, 0, 2)
        if not np.isfinite(window).all():
            raise ValueError(
                f"non-finite feature value in window ending {target_date.date()}"
            )
        target = by_date[target_date]["target_rank"].to_numpy(dtype=np.float64)
        if not np.isfinite(target).all():
            raise ValueError(f"non-finite target_rank on {target_date.date()}")

        feature_batches.append(window)
        target_batches.append(target)
        window_dates.append(input_dates)
        output_dates.append(target_date)

    if not feature_batches:
        raise ValueError("no complete date-batched windows are available")
    return {
        "dates": pd.DatetimeIndex(output_dates),
        "tickers": np.asarray(tickers),
        "features": tuple(features),
        "X": np.stack(feature_batches, axis=0),
        "y": np.stack(target_batches, axis=0),
        "window_dates": np.stack(window_dates, axis=0),
    }


def make_training_batches(
    panel, tier, lookback, test_groups, horizon=5, embargo=20,
    min_input_date=MIN_INPUT_DATE,
):
    """Build training batches whose full feature windows avoid CPCV blocked zones."""
    frame, _, _ = _validate_panel(panel, tier)
    per_date = frame.groupby("date")["model_row"].first().sort_index()
    calendar = pd.DatetimeIndex(per_date.index)
    model_pos = np.flatnonzero(per_date.to_numpy(dtype=bool))
    groups = make_groups(model_pos)
    train_pos, test_pos = split_positions(
        model_pos,
        groups,
        tuple(test_groups),
        len(calendar),
        horizon=horizon,
        embargo=embargo,
    )

    blocked = blocked_positions(
        len(calendar), test_pos, horizon=horizon, embargo=embargo
    )

    safe_dates = []
    for end_position in train_pos:
        start_position = end_position - lookback + 1
        if start_position < 0:
            continue
        if calendar[start_position] < pd.Timestamp(min_input_date):
            continue
        if blocked[start_position:end_position + 1].any():
            continue
        safe_dates.append(calendar[end_position])

    return make_date_batches(
        frame,
        tier,
        lookback,
        dates=pd.DatetimeIndex(safe_dates),
        min_input_date=min_input_date,
    )


def blocked_positions(n_calendar, test_positions, horizon=5, embargo=20):
    """Mark calendar positions in the purge/embargo zone around test dates."""
    blocked = np.zeros(n_calendar, dtype=bool)
    for test_position in test_positions:
        blocked[
            max(0, test_position - horizon):
            test_position + embargo + 1
        ] = True
    return blocked


def select_date_batches(batches, calendar, endpoint_positions, blocked=None):
    """Select endpoint dates and omit windows touching an optional blocked zone."""
    calendar = pd.DatetimeIndex(calendar)
    endpoint_positions = np.asarray(endpoint_positions)
    if endpoint_positions.ndim != 1 or not np.issubdtype(
        endpoint_positions.dtype, np.integer
    ):
        raise ValueError("endpoint_positions must be a one-dimensional integer array")
    if np.any(endpoint_positions < 0) or np.any(endpoint_positions >= len(calendar)):
        raise ValueError("endpoint_positions are outside the calendar")

    selected_dates = calendar[endpoint_positions]
    keep = batches["dates"].isin(selected_dates)
    if blocked is not None:
        blocked = np.asarray(blocked, dtype=bool)
        if blocked.shape != (len(calendar),):
            raise ValueError("blocked must have one value per calendar date")
        window_positions = calendar.get_indexer(
            pd.DatetimeIndex(batches["window_dates"].reshape(-1))
        ).reshape(batches["window_dates"].shape)
        if (window_positions < 0).any():
            raise ValueError("a window date is absent from the calendar")
        keep &= ~blocked[window_positions].any(axis=1)

    indices = np.flatnonzero(keep)
    if not len(indices):
        raise ValueError("no date batches remain after applying date boundaries")
    return {
        **batches,
        "dates": batches["dates"][indices],
        "X": batches["X"][indices],
        "y": batches["y"][indices],
        "window_dates": batches["window_dates"][indices],
    }


def split_early_stopping_batches(batches, calendar, fraction=0.15, purge=5):
    """Reserve the latest date batches for early stopping with a trading-day gap."""
    dates = pd.DatetimeIndex(batches["dates"])
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1")
    if not isinstance(purge, int) or purge < 0:
        raise ValueError("purge must be a non-negative integer")
    if dates.empty:
        raise ValueError("no date batches are available for early stopping")

    n_validation = max(1, int(np.ceil(len(dates) * fraction)))
    validation_start = dates[-n_validation]
    start_position = pd.DatetimeIndex(calendar).get_indexer([validation_start])[0]
    if start_position < 0:
        raise ValueError("an early-stopping date is absent from the calendar")
    positions = pd.DatetimeIndex(calendar).get_indexer(dates)
    if (positions < 0).any():
        raise ValueError("a training date is absent from the calendar")

    fit_indices = np.flatnonzero(positions < start_position - purge)
    validation_indices = np.arange(len(dates) - n_validation, len(dates))
    if not len(fit_indices):
        raise ValueError("not enough training dates before the early-stopping slice")
    if not len(validation_indices):
        raise ValueError("early-stopping slice is empty")

    def subset(indices):
        return {
            **batches,
            "dates": batches["dates"][indices],
            "X": batches["X"][indices],
            "y": batches["y"][indices],
            "window_dates": batches["window_dates"][indices],
        }

    return subset(fit_indices), subset(validation_indices)
