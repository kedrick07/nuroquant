import pickle

import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from features.nvda_gap import NVDA_GAP_MONTHS, nvda_gap_mask
from models.runner import (
    F0, F1_EXTRA, rank_ic_by_date, validate_model_rows, weekly_eval_dates,
)
from models.transform import FoldMacroTransformer
from models.tuning import add_macro, inner_splits
from models import run_xgb

from models.tuning import (
    RET, TARGET, TARGET_RET5_XS, XGB_GRID, XGB_SEEDS, select_xgb_config,
    xgb_complexity, xgb_training_target,
)
from models import tuning as tuning_module

FEATURES = ["x1", "x2"]
SMALL_GRID = [
    {"max_depth": 2, "n_estimators": 20, "min_child_weight": 5},
    {"max_depth": 3, "n_estimators": 40, "min_child_weight": 5},
]
OUTER = np.arange(50, 450)

RECIPE = {"macro_feats": ["m1", "m2"], "interactions": [["m1", "x2"]]}
F2_FEATURES = FEATURES + ["z_m1", "z_m2", "ix_m1__x2"]


def test_f2_runner_passes_actual_macro_and_recipe_paths(monkeypatch, tmp_path):
    macro_path = tmp_path / "macro.parquet"
    recipe_path = tmp_path / "recipe.json"
    monkeypatch.setattr(run_xgb, "load_recipe", lambda path: RECIPE)
    monkeypatch.setattr(
        run_xgb, "load_macro", lambda recipe, path: pd.DataFrame({"m1": [0.]})
    )
    captured = {}
    monkeypatch.setattr(
        run_xgb, "run_cpcv_experiment", lambda **kwargs: captured.update(kwargs)
    )
    run_xgb.run_xgb("F2", macro_path=macro_path, recipe_path=recipe_path)
    assert captured["data_paths"] == {"macro": macro_path, "recipe": recipe_path}


def test_f2_runner_rejects_nonfinite_raw_macro(monkeypatch):
    monkeypatch.setattr(run_xgb, "load_recipe", lambda path: RECIPE)
    monkeypatch.setattr(
        run_xgb, "load_macro", lambda recipe, path: pd.DataFrame({"m1": [np.inf]})
    )
    def unexpected_runner(**kwargs):
        raise AssertionError("runner must not start for invalid macro data")
    monkeypatch.setattr(run_xgb, "run_cpcv_experiment", unexpected_runner)
    with pytest.raises(ValueError, match="non-finite"):
        run_xgb.run_xgb("F2")


def test_cli_passes_variant_panel_path_to_xgb_runner(monkeypatch, tmp_path):
    panel_path = tmp_path / "panel_tone.parquet"
    captured = {}

    def fake_run_xgb(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return "synthetic-run-id"

    monkeypatch.setattr(run_xgb, "run_xgb", fake_run_xgb)
    run_xgb.main([
        "F1", "robustness", "tone", "0",
        "--panel-path", str(panel_path),
        "--target", TARGET_RET5_XS, "--embargo", "60", "--allow-nan-sentiment",
    ])

    assert captured["args"] == ("F1", "robustness", "tone", [0])
    assert captured["kwargs"]["panel_path"] == panel_path
    assert captured["kwargs"]["target"] == TARGET_RET5_XS
    assert captured["kwargs"]["embargo"] == 60
    assert captured["kwargs"]["allow_nan_sentiment"] is True


def test_xgb_cli_panel_path_defaults_to_existing_default():
    parsed = run_xgb.parse_xgb_args(["F1", "smoke", "main"])
    assert parsed[4] == run_xgb.PANEL_PATH
    assert parsed[5:] == (TARGET, 20, False)


@pytest.fixture
def nvda_gap_panel():
    dates = pd.bdate_range("2019-01-01", "2022-12-30")
    gap_dates = dates[dates.strftime("%Y-%m").isin(NVDA_GAP_MONTHS)]
    dates = dates[~dates.isin(gap_dates[232:])]
    tickers = ["NVDA", "A", "B", "C"]
    rng = np.random.default_rng(42)
    panel = pd.DataFrame({
        "date": np.repeat(dates, len(tickers)),
        "ticker": np.tile(tickers, len(dates)),
        "model_row": True,
    })
    for column in F0 + F1_EXTRA:
        panel[column] = rng.normal(size=len(panel))
    panel[RET] = panel[F0[0]] + rng.normal(scale=0.1, size=len(panel))
    panel[TARGET] = panel.groupby("date")[RET].rank() / len(tickers) - 0.5
    panel.loc[nvda_gap_mask(panel), F1_EXTRA] = np.nan
    return panel.sort_values(["date", "ticker"]).reset_index(drop=True)


def test_nvda_gap_requires_explicit_opt_in(nvda_gap_panel):
    features = F0 + F1_EXTRA
    with pytest.raises(ValueError, match="non-finite"):
        validate_model_rows(nvda_gap_panel, features)
    assert validate_model_rows(
        nvda_gap_panel, features, allow_nan_sentiment=True
    ) == 4


@pytest.mark.parametrize("defect", [
    "target", "return", "f0", "other_ticker", "other_month", "partial",
    "missing_gap_row", "missing_date", "infinity",
])
def test_nvda_gap_opt_in_rejects_other_nonfinite_or_incomplete_masks(
    nvda_gap_panel, defect,
):
    frame = nvda_gap_panel
    gap = nvda_gap_mask(frame)
    outside = frame["ticker"].eq("NVDA") & ~gap
    if defect == "target":
        frame.loc[gap, TARGET] = np.nan
    elif defect == "return":
        frame.loc[gap, RET] = np.nan
    elif defect == "f0":
        frame.loc[gap, F0[0]] = np.nan
    elif defect == "other_ticker":
        frame.loc[frame["ticker"].eq("A") & frame["date"].eq(
            frame.loc[gap, "date"].iloc[0]
        ), F1_EXTRA[0]] = np.nan
    elif defect == "other_month":
        frame.loc[outside.idxmax(), F1_EXTRA[0]] = np.nan
    elif defect == "partial":
        frame.loc[gap.idxmax(), F1_EXTRA[0]] = 0.0
    elif defect == "missing_gap_row":
        frame.loc[gap.idxmax(), F1_EXTRA] = 0.0
    elif defect == "missing_date":
        frame.drop(frame[frame["date"].eq(frame.loc[gap, "date"].iloc[0])].index,
                   inplace=True)
    else:
        frame.loc[outside.idxmax(), F1_EXTRA[0]] = np.inf
    with pytest.raises(ValueError):
        validate_model_rows(frame, F0 + F1_EXTRA, allow_nan_sentiment=True)


def test_nvda_gap_rejected_for_other_tiers():
    for tier in ("F0", "F2"):
        with pytest.raises(ValueError, match="only supported for F1"):
            run_xgb.run_xgb(tier, allow_nan_sentiment=True)


def test_nvda_gap_xgb_inner_outer_and_weekly_predictions(
    nvda_gap_panel, monkeypatch, tmp_path,
):
    panel_path = tmp_path / "panel.parquet"
    nvda_gap_panel.to_parquet(panel_path, index=False)
    observed = {"inner_fit": [], "inner_predict": [],
                "outer_fit": [], "outer_predict": []}
    original_model = tuning_module.xgb_model
    original_select = tuning_module.select_xgb_config

    def recorder(phase):
        def make_model(config, seed):
            model = original_model(config, seed)

            class RecordingModel:
                def fit(self, features, target):
                    observed[f"{phase}_fit"].append(features.copy())
                    model.fit(features, target)
                    return self

                def predict(self, features):
                    observed[f"{phase}_predict"].append(features.copy())
                    return model.predict(features)

                def __reduce__(self):
                    return pickle.loads, (pickle.dumps(model),)

            return RecordingModel()
        return make_model

    def select_small_grid(*args, **kwargs):
        result = original_select(
            *args, **kwargs,
            grid=[{"max_depth": 2, "n_estimators": 20, "min_child_weight": 1}],
            seeds=(42,),
        )
        return result

    monkeypatch.setattr(tuning_module, "xgb_model", recorder("inner"))
    monkeypatch.setattr(run_xgb, "xgb_model", recorder("outer"))
    monkeypatch.setattr(run_xgb, "select_xgb_config", select_small_grid)
    monkeypatch.setattr(run_xgb, "SEEDS", (42,))
    monkeypatch.setattr(run_xgb, "XGB_GRID", [
        {"max_depth": 2, "n_estimators": 20, "min_child_weight": 1},
    ])
    run_id = run_xgb.run_xgb(
        "F1", family="smoke", variant="nvda_gap", splits=[3],
        panel_path=panel_path, allow_nan_sentiment=True,
        tracking_kwargs={"db_path": tmp_path / "test.db",
                         "artifact_dir": tmp_path / "art", "experiment": "test"},
    )
    for frames in observed.values():
        assert frames
        assert any(frame[F1_EXTRA].isna().any().any() for frame in frames)
        for frame in frames:
            pd.testing.assert_frame_equal(
                frame, nvda_gap_panel.loc[frame.index, F0 + F1_EXTRA]
            )
    client = MlflowClient()
    parent = client.get_run(run_id)
    assert parent.data.params["allow_nan_sentiment"] == "True"
    children = client.search_runs(
        [parent.info.experiment_id],
        filter_string=f"tags.`mlflow.parentRunId` = '{run_id}'",
    )
    assert len(children) == 1
    child = children[0]
    predictions = pd.read_parquet(client.download_artifacts(
        child.info.run_id, "predictions/predictions.parquet"
    ))
    expected_test = observed["outer_predict"][0]
    assert len(predictions) == len(expected_test)
    assert np.isfinite(predictions["pred"]).all()
    assert nvda_gap_mask(predictions).any()
    expected_rows = nvda_gap_panel.loc[expected_test.index, ["date", "ticker"]]
    pd.testing.assert_frame_equal(
        predictions[["date", "ticker"]], expected_rows.reset_index(drop=True)
    )
    calendar = pd.DatetimeIndex(nvda_gap_panel["date"].drop_duplicates())
    weekly = weekly_eval_dates(calendar, np.arange(len(calendar)))
    weekly_predictions = predictions[predictions["date"].isin(weekly)]
    assert nvda_gap_mask(weekly_predictions).any()
    assert weekly_predictions.groupby("date").size().eq(4).all()
    assert child.data.metrics["mean_weekly_ic"] == pytest.approx(
        rank_ic_by_date(weekly_predictions).mean()
    )


def test_xgb_runner_passes_target_and_embargo(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        run_xgb, "run_cpcv_experiment", lambda **kwargs: captured.update(kwargs)
    )

    run_xgb.run_xgb("F1", target=TARGET_RET5_XS, embargo=60)

    assert captured["target"] == TARGET_RET5_XS
    assert captured["embargo"] == 60


def test_xgb_cli_rejects_negative_embargo():
    with pytest.raises(SystemExit):
        run_xgb.parse_xgb_args(["F1", "smoke", "main", "--embargo", "-1"])


@pytest.fixture(scope="module")
def macro(synth):
    _, calendar = synth
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        rng.normal(size=(len(calendar), 2)),
        index=pd.Index(calendar, name="date"), columns=["m1", "m2"],
    )


def run_f2(df, calendar, macro, cls=FoldMacroTransformer):
    return select_xgb_config(
        df, calendar, OUTER, F2_FEATURES, calendar[::5],
        grid=SMALL_GRID, seeds=(42,),
        macro_factory=lambda: cls(macro, RECIPE),
    )


def test_add_macro_aligns_rows(synth, macro):
    df, calendar = synth
    frame = df.sample(300, random_state=0)
    tf = FoldMacroTransformer(macro, RECIPE).fit(calendar[OUTER])
    out = add_macro(frame, tf)
    assert out.index.equals(frame.index)
    z = tf.transform_macro()["m1"].reindex(frame["date"]).to_numpy()
    np.testing.assert_allclose(out["z_m1"].to_numpy(), z)
    np.testing.assert_allclose(
        out["ix_m1__x2"].to_numpy(), z * frame["x2"].to_numpy()
    )


def test_f2_ignores_macro_outside_outer_train(synth, macro):
    df, calendar = synth
    config, ic_a = run_f2(df, calendar, macro)
    assert config in SMALL_GRID
    macro2 = macro.copy()
    macro2.loc[~macro2.index.isin(calendar[OUTER])] = 1e6
    _, ic_b = run_f2(df, calendar, macro2)
    pd.testing.assert_series_equal(ic_a, ic_b)


def test_f2_scaler_fit_on_inner_training_dates_only(synth, macro):
    df, calendar = synth
    fits = []

    class Recorder(FoldMacroTransformer):
        def fit(self, train_dates):
            fits.append(pd.DatetimeIndex(train_dates))
            return super().fit(train_dates)

    run_f2(df, calendar, macro, cls=Recorder)
    folds = list(inner_splits(OUTER, len(calendar)))
    assert len(fits) == len(folds)
    for got, (tr_pos, va_pos) in zip(fits, folds):
        assert set(got) == set(calendar[tr_pos])
        assert not set(got) & set(calendar[va_pos])
        
@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(0)
    calendar = pd.bdate_range("2019-01-01", periods=600)
    n = 30
    df = pd.DataFrame({
        "date": np.repeat(calendar.values, n),
        "ticker": np.tile(np.arange(n), len(calendar)),
    })
    df["x1"] = rng.normal(size=len(df))
    df["x2"] = rng.normal(size=len(df))
    df[RET] = 0.5 * df["x1"] + rng.normal(size=len(df))
    rank = df.groupby("date")[RET].rank()
    df[TARGET] = (rank - 0.5) / n - 0.5
    return df, calendar


def run(df, calendar):
    return select_xgb_config(
        df, calendar, OUTER, FEATURES, calendar[::5],
        grid=SMALL_GRID, seeds=(42,),
    )


def test_returns_grid_member_and_detects_signal(synth):
    df, calendar = synth
    config, mean_ic = run(df, calendar)
    assert config in SMALL_GRID
    assert list(mean_ic.index) == [0, 1]
    assert mean_ic.max() > 0.2


def test_xgb_training_target_clips_only_target_ret5_xs():
    frame = pd.DataFrame({
        TARGET: [-8., -1., 0., 1., 8.],
        TARGET_RET5_XS: [-8., -1., 0., 1., 8.],
    })

    np.testing.assert_array_equal(
        xgb_training_target(frame, TARGET_RET5_XS), [-5., -1., 0., 1., 5.]
    )
    np.testing.assert_array_equal(
        xgb_training_target(frame, TARGET), frame[TARGET].to_numpy()
    )


def test_xgb_tuning_uses_clipped_target_and_selected_embargo(
    synth, monkeypatch,
):
    df, calendar = synth
    df[TARGET_RET5_XS] = df["x1"] * 20
    seen_targets = []
    seen_embargoes = []
    original_inner_splits = tuning_module.inner_splits

    class SyntheticModel:
        def fit(self, features, target):
            seen_targets.append(np.asarray(target).copy())
            return self

        def predict(self, features):
            return features["x1"].to_numpy()

    def record_inner_splits(*args, **kwargs):
        seen_embargoes.append(kwargs["embargo"])
        return original_inner_splits(*args, **kwargs)

    monkeypatch.setattr(
        tuning_module, "xgb_model", lambda config, seed: SyntheticModel()
    )
    monkeypatch.setattr(tuning_module, "inner_splits", record_inner_splits)
    select_xgb_config(
        df, calendar, OUTER, FEATURES, calendar[::5], grid=SMALL_GRID,
        seeds=(42,), target=TARGET_RET5_XS, embargo=60,
    )

    assert seen_embargoes == [60]
    assert seen_targets
    assert all(np.max(np.abs(target)) <= 5 for target in seen_targets)


def test_ignores_rows_outside_outer_train(synth):
    df, calendar = synth
    _, ic_a = run(df, calendar)
    df2 = df.copy()
    outside = ~df2["date"].isin(calendar[OUTER])
    df2.loc[outside, [RET, TARGET]] = -df2.loc[outside, [RET, TARGET]]
    _, ic_b = run(df2, calendar)
    pd.testing.assert_series_equal(ic_a, ic_b)


def test_deterministic(synth):
    df, calendar = synth
    _, ic_a = run(df, calendar)
    _, ic_b = run(df, calendar)
    pd.testing.assert_series_equal(ic_a, ic_b)


def test_tie_break_prefers_simpler():
    grid = [
        {"max_depth": 3, "n_estimators": 300, "min_child_weight": 50},
        {"max_depth": 2, "n_estimators": 300, "min_child_weight": 200},
        {"max_depth": 2, "n_estimators": 300, "min_child_weight": 50},
        {"max_depth": 3, "n_estimators": 100, "min_child_weight": 50},
    ]
    assert min(grid, key=xgb_complexity) == grid[3]
    assert min(grid[:3], key=xgb_complexity) == grid[1]


def test_preregistered_grid_and_seeds():
    assert len(XGB_GRID) == 8
    assert len({tuple(sorted(c.items())) for c in XGB_GRID}) == 8
    assert XGB_SEEDS == (42, 43, 44)