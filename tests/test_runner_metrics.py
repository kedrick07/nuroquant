import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from models.runner import (
    F0, TARGET, TARGET_RET5_XS, RET, rank_ic_by_date, run_cpcv_experiment,
    validate_model_rows, weekly_eval_dates,
)
from models.cpcv import load_calendar, make_combos, make_groups
from models.tracking import file_sha256, splits_sha256


def test_weekly_schedule_uses_model_start():
    calendar = pd.bdate_range("2020-01-01", periods=30)
    model_pos = np.arange(3, 26)

    actual = weekly_eval_dates(calendar, model_pos)

    pd.testing.assert_index_equal(
        actual, calendar[[3, 8, 13, 18, 23]]
    )


def test_weekly_schedule_does_not_restart_in_test_blocks():
    calendar = pd.bdate_range("2020-01-01", periods=30)
    model_pos = np.arange(30)
    test_pos = np.r_[7:13, 22:29]

    global_dates = weekly_eval_dates(calendar, model_pos)
    selected = global_dates[
        global_dates.isin(calendar[test_pos])
    ]

    pd.testing.assert_index_equal(
        selected, calendar[[10, 25]]
    )


@pytest.mark.parametrize(
    "positions",
    [
        np.array([], dtype=int),
        np.array([0, 1, 3]),
        np.array([2, 1, 0]),
        np.array([-1, 0, 1]),
        np.array([28, 29, 30]),
        np.array([0.0, 1.0, 2.0]),
    ],
)
def test_weekly_schedule_rejects_invalid_positions(positions):
    calendar = pd.bdate_range("2020-01-01", periods=30)

    with pytest.raises(ValueError):
        weekly_eval_dates(calendar, positions)


def test_rank_ic_is_computed_separately_per_date():
    dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
    frame = pd.DataFrame({
        "date": np.repeat(dates, 4),
        "target_ret5": [1, 2, 3, 4, 1, 2, 3, 4],
        "pred": [1, 2, 3, 4, 4, 3, 2, 1],
    })

    actual = rank_ic_by_date(frame)

    assert actual.loc[dates[0]] == pytest.approx(1.0)
    assert actual.loc[dates[1]] == pytest.approx(-1.0)


def test_rank_ic_handles_ties():
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-02"] * 4),
        "target_ret5": [1, 2, 2, 4],
        "pred": [1, 1, 3, 4],
    })

    expected = frame["pred"].corr(
        frame["target_ret5"], method="spearman"
    )

    assert rank_ic_by_date(frame).iloc[0] == pytest.approx(expected)


def test_rank_ic_preserves_undefined_constant_prediction():
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-02"] * 4),
        "target_ret5": [1, 2, 3, 4],
        "pred": [0, 0, 0, 0],
    })

    with np.errstate(divide="ignore", invalid="ignore"):
        actual = rank_ic_by_date(frame)

    assert pd.isna(actual.iloc[0])


@pytest.mark.parametrize("column,value", [
    ("target_ret5", np.nan), ("target_ret5", np.inf), ("pred", np.nan),
])
def test_rank_ic_rejects_nonfinite_inputs(column, value):
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-02"] * 4),
        "target_ret5": [1., 2., 3., 4.],
        "pred": [1., 2., 3., 4.],
    })
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match="non-finite"):
        rank_ic_by_date(frame)


def test_runner_records_actual_panel_hash(tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=160)
    panel = pd.DataFrame({
        "date": np.repeat(dates, 3),
        "ticker": np.tile(["A", "B", "C"], len(dates)),
        "model_row": True,
        "target_rank": np.tile([-0.3, 0., 0.3], len(dates)),
        "target_ret5_xs": np.tile([-6., 0., 6.], len(dates)),
        "target_ret5": np.tile([-1., 0., 1.], len(dates)),
    })
    for feature in F0:
        panel[feature] = 0.0
    path = tmp_path / "variant-tone-panel.parquet"
    panel.to_parquet(path, index=False)
    macro = tmp_path / "macro.parquet"
    macro.write_bytes(b"synthetic macro")

    observed = {}

    def predict(s, combo, train_pos, test_pos, train, test, mr, calendar, features, weekly):
        observed["train_pos"] = train_pos
        observed["test_pos"] = test_pos
        return test["target_ret5"].to_numpy(), {}, {}, {}, "synthetic"

    run_id = run_cpcv_experiment(
        model_name="test", tier="F0", allowed_tiers=("F0",),
        family="smoke", variant="tone", splits=[0], seeds=(),
        parent_params={}, fit_predict_split=predict, panel_path=path,
        target=TARGET_RET5_XS, embargo=60,
        data_paths={"macro": macro},
        tracking_kwargs={"db_path": tmp_path / "test.db",
                         "artifact_dir": tmp_path / "art", "experiment": "test"},
    )
    run = MlflowClient().get_run(run_id)
    assert run.data.params["target"] == TARGET_RET5_XS
    assert run.data.params["embargo"] == "60"
    calendar, model_pos = load_calendar(path)
    expected_hash = splits_sha256(
        model_pos, make_groups(model_pos), make_combos(), len(calendar),
        embargo=60,
    )
    assert run.data.tags["splits_sha256"] == expected_hash
    for test_pos in observed["test_pos"]:
        assert not (
            (observed["train_pos"] >= test_pos - 5)
            & (observed["train_pos"] <= test_pos + 60)
        ).any()
    assert run.data.tags["data_sha256_panel"] == file_sha256(path)
    assert run.data.tags["data_sha256_macro"] == file_sha256(macro)
    children = MlflowClient().search_runs(
        [run.info.experiment_id],
        filter_string=f"tags.`mlflow.parentRunId` = '{run_id}'",
    )
    assert run.data.metrics["mean_split_weekly_ic"] == pytest.approx(
        children[0].data.metrics["mean_weekly_ic"]
    )


@pytest.mark.parametrize("defect", ["nan_feature", "inf_target", "duplicate", "ticker_change"])
def test_model_rows_reject_incomplete_or_nonfinite_input(defect):
    dates = pd.bdate_range("2020-01-01", periods=2)
    frame = pd.DataFrame({
        "date": np.repeat(dates, 2), "ticker": ["A", "B", "A", "B"],
        "feature": [0., 1., 2., 3.],
        TARGET: [0., 1., 2., 3.], RET: [0., 1., 2., 3.],
    })
    if defect == "nan_feature":
        frame.loc[0, "feature"] = np.nan
    elif defect == "inf_target":
        frame.loc[0, TARGET] = np.inf
    elif defect == "duplicate":
        frame.loc[1, "ticker"] = "A"
    else:
        frame.loc[3, "ticker"] = "C"
    with pytest.raises(ValueError):
        validate_model_rows(frame, ["feature"])