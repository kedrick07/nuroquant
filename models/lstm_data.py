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


def make_date_batches(panel, tier, lookback, dates=None):
    """Return arrays shaped as dates × stocks × lookback × features."""
    if not isinstance(lookback, int) or lookback < 1:
        raise ValueError("lookback must be a positive integer")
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
        if input_dates[0] < MIN_INPUT_DATE:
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
    panel, tier, lookback, test_groups, horizon=5, embargo=20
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

    blocked = np.zeros(len(calendar), dtype=bool)
    for test_position in test_pos:
        blocked[
            max(0, test_position - horizon):
            test_position + embargo + 1
        ] = True

    safe_dates = []
    for end_position in train_pos:
        start_position = end_position - lookback + 1
        if start_position < 0:
            continue
        if calendar[start_position] < MIN_INPUT_DATE:
            continue
        if blocked[start_position:end_position + 1].any():
            continue
        safe_dates.append(calendar[end_position])

    return make_date_batches(
        frame,
        tier,
        lookback,
        dates=pd.DatetimeIndex(safe_dates),
    )
