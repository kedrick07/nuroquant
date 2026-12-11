import numpy as np
import pandas as pd
import pytest

from models.cpcv import make_groups, split_positions
from models.lstm_data import MIN_INPUT_DATE, make_date_batches, make_training_batches
from models.runner import tier_features


def synthetic_panel():
    dates = pd.bdate_range("2019-02-01", periods=170)
    tickers = ["AAA", "BBB", "CCC"]
    feature_names = tier_features("F1")
    rows = []
    for date_idx, date in enumerate(dates):
        is_model = date >= MIN_INPUT_DATE
        for ticker_idx, ticker in enumerate(tickers):
            row = {
                "date": date,
                "ticker": ticker,
                "model_row": is_model,
                "target_rank": (ticker_idx - 1) / 3 if is_model else np.nan,
            }
            row.update({
                feature: date_idx + ticker_idx / 10
                for feature in feature_names
            })
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("tier", ["F0", "F1"])
def test_date_batches_have_stock_lookback_feature_shape_and_no_nan(tier):
    batches = make_date_batches(synthetic_panel(), tier, lookback=20)

    assert batches["X"].shape == (
        len(batches["dates"]),
        3,
        20,
        len(tier_features(tier)),
    )
    assert batches["y"].shape == (len(batches["dates"]), 3)
    assert np.isfinite(batches["X"]).all()
    assert np.isfinite(batches["y"]).all()
    assert pd.Timestamp(batches["window_dates"].min()) >= MIN_INPUT_DATE
    assert pd.Timestamp(batches["window_dates"][0, 0]) == MIN_INPUT_DATE


def test_training_windows_exclude_test_purge_and_embargo_rows():
    panel = synthetic_panel()
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    model_pos = np.flatnonzero(
        panel.groupby("date")["model_row"].first().sort_index().to_numpy(dtype=bool)
    )
    groups = make_groups(model_pos)
    test_pos = groups[3]
    train_pos, _ = split_positions(
        model_pos, groups, (3,), len(dates), horizon=5, embargo=20
    )
    first_endpoint_after_embargo = test_pos[-1] + 21
    assert first_endpoint_after_embargo in train_pos

    batches = make_training_batches(
        panel,
        tier="F0",
        lookback=20,
        test_groups=(3,),
        horizon=5,
        embargo=20,
    )

    blocked = np.zeros(len(dates), dtype=bool)
    for test_position in test_pos:
        blocked[
            max(0, test_position - 5): test_position + 20 + 1
        ] = True
    blocked_dates = set(dates[blocked])
    assert pd.Timestamp(dates[first_endpoint_after_embargo]) not in {
        pd.Timestamp(date) for date in batches["dates"]
    }
    assert not blocked_dates.intersection({
        pd.Timestamp(date) for date in batches["window_dates"].ravel()
    })
    assert pd.Timestamp(batches["window_dates"].min()) >= MIN_INPUT_DATE


def test_non_finite_feature_values_are_rejected():
    panel = synthetic_panel()
    feature = tier_features("F0")[0]
    first_model_date = panel.loc[panel["model_row"], "date"].min()
    ticker = panel.loc[panel["model_row"], "ticker"].iloc[0]
    panel.loc[
        (panel["date"] == first_model_date) & (panel["ticker"] == ticker),
        feature,
    ] = np.nan

    with pytest.raises(ValueError, match="non-finite feature value"):
        make_date_batches(panel, "F0", lookback=20)


def test_missing_dates_are_rejected_before_window_indexing():
    panel = synthetic_panel()
    panel.loc[0, "date"] = pd.NaT

    with pytest.raises(ValueError, match="missing date"):
        make_date_batches(panel, "F0", lookback=20)
