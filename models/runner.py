# models/runner.py
import argparse
import pickle
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from features.nvda_gap import nvda_gap_mask
from models.cpcv import load_calendar, make_combos, make_groups, split_positions
from models.tracking import (
    FAMILY_COUNTS, child_run, file_sha256, parent_run, setup, splits_sha256,
)

PANEL_PATH = Path("data/features/panel_phase2.parquet")

F0 = ["ret_1", "ret_5", "ret_10", "ret_20", "ret_60", "sma20_ratio",
      "sma50_ratio", "macd_norm", "rsi14", "vol20", "logvol_ratio", "beta60"]
F1_EXTRA = ["sent_mean", "sent_ewm5", "sent_mom", "abn_count",
            "days_since_news", "has_news"]
TARGET, RET = "target_rank", "target_ret5"
TARGET_RET5_XS = "target_ret5_xs"


def tier_features(tier, recipe=None):
    if tier == "F0":
        return list(F0)
    f1 = F0 + F1_EXTRA
    if tier == "F1":
        return f1
    if tier == "F2":
        if recipe is None:
            raise ValueError("recipe is required for tier 'F2'")
        z = [f"z_{c}" for c in recipe["macro_feats"]]
        ix = [f"ix_{m}__{s}" for m, s in recipe["interactions"]]
        return f1 + z + ix
    raise ValueError(f"unknown tier {tier!r}")


def load_panel(path=PANEL_PATH):
    panel = pd.read_parquet(path)
    panel["date"] = pd.to_datetime(panel["date"])
    return panel.sort_values(["date", "ticker"]).reset_index(drop=True)


def split_frames(panel, calendar, train_pos, test_pos):
    """Model rows for the training and test dates of one CPCV split."""
    mr = panel[panel["model_row"]]
    tr = mr[mr["date"].isin(calendar[train_pos])]
    te = mr[mr["date"].isin(calendar[test_pos])]
    return tr, te


def validate_model_rows(mr, features, target=TARGET, allow_nan_sentiment=False):
    """Reject incomplete cross-sections and non-finite model inputs."""
    if mr.empty or mr[["date", "ticker"]].isna().any().any():
        raise ValueError("model rows must have dates and tickers")
    if mr.duplicated(["date", "ticker"]).any():
        raise ValueError("model rows contain duplicate date/ticker pairs")
    tickers = mr.groupby("date")["ticker"].agg(frozenset)
    if not tickers.map(lambda group: group == tickers.iloc[0]).all():
        raise ValueError("model dates must have the same ticker universe")
    if allow_nan_sentiment:
        if not set(F1_EXTRA).issubset(features):
            raise ValueError("the NVDA gap mask requires all six sentiment features")
        gap = nvda_gap_mask(mr)
        if gap.sum() != 232 or not mr[F1_EXTRA].isna().eq(gap, axis=0).all().all():
            raise ValueError("sentiment NaNs must match exactly the 232 NVDA gap rows")
        finite_columns = [c for c in features if c not in F1_EXTRA] + [target, RET]
        finite = (np.isfinite(mr[finite_columns].to_numpy()).all()
                  and not np.isinf(mr[F1_EXTRA].to_numpy()).any())
    else:
        finite = np.isfinite(mr[features + [target, RET]].to_numpy()).all()
    if not finite:
        raise ValueError("model rows contain non-finite features or targets")
    return len(tickers.iloc[0])


def rank_ic_by_date(df, pred="pred", y=RET):
    """Spearman correlation between predictions and realised return, per date."""
    if df["date"].isna().any() or not np.isfinite(df[[pred, y]].to_numpy()).all():
        raise ValueError("rank IC inputs contain missing dates or non-finite values")
    out = {}
    for d, g in df.groupby("date"):
        out[d] = g[pred].rank().corr(g[y].rank())
    return pd.Series(out, name="rank_ic")


def weekly_eval_dates(calendar, model_pos):
    """Global 5-trading-day schedule, anchored at the first model date."""
    calendar = pd.DatetimeIndex(calendar)
    positions = np.asarray(model_pos)

    if positions.ndim != 1 or len(positions) == 0:
        raise ValueError("model_pos must be a non-empty 1D array")
    if not np.issubdtype(positions.dtype, np.integer):
        raise ValueError("model_pos must contain integer positions")
    if positions[0] < 0 or positions[-1] >= len(calendar):
        raise ValueError("model_pos is outside the calendar")
    if not calendar.is_monotonic_increasing or not calendar.is_unique:
        raise ValueError("calendar must be sorted and unique")
    if not np.all(np.diff(positions) == 1):
        raise ValueError("model dates must be consecutive trading days")

    return calendar[positions[::5]]


def _validate_splits(splits, n_combos, family):
    if family not in FAMILY_COUNTS:
        raise ValueError(f"unknown trial_family {family!r}; use {list(FAMILY_COUNTS)}")
    indices = list(range(n_combos)) if splits is None else list(splits)
    if not indices:
        raise ValueError("splits must be non-empty")
    if len(set(indices)) != len(indices) or any(s < 0 or s >= n_combos for s in indices):
        raise ValueError(f"splits must contain unique indices in 0..{n_combos - 1}")
    if FAMILY_COUNTS[family] and sorted(indices) != list(range(n_combos)):
        raise ValueError(
            f"family={family!r} counts toward N and must run all {n_combos} splits, "
            f"got {len(indices)}"
        )
    return indices


def run_cpcv_experiment(
    *,
    model_name,
    tier,
    allowed_tiers,
    family,
    variant,
    splits,
    seeds,
    parent_params,
    fit_predict_split,
    recipe=None,
    panel_path=PANEL_PATH,
    tracking_kwargs=None,
    data_paths=None,
    target=TARGET,
    embargo=20,
    allow_nan_sentiment=False,
):
    """Shared CPCV outer-loop runner with validation and MLflow logging."""
    if tier not in allowed_tiers:
        raise ValueError(f"{model_name} supports tiers {sorted(allowed_tiers)}, got {tier!r}")

    panel = load_panel(panel_path)
    mr = panel[panel["model_row"]]
    calendar, model_pos = load_calendar(panel_path)
    groups = make_groups(model_pos)
    combos = make_combos()
    weekly = weekly_eval_dates(calendar, model_pos)
    features = tier_features(tier, recipe)
    split_indices = _validate_splits(splits, len(combos), family)
    panel_features = tier_features("F1" if tier == "F2" else tier)
    n_stocks = validate_model_rows(
        mr, panel_features, target=target, allow_nan_sentiment=allow_nan_sentiment
    )
    splits_hash = splits_sha256(
        model_pos, groups, combos, len(calendar), embargo=embargo
    )
    input_hashes = {"data_sha256_panel": file_sha256(panel_path)}
    input_hashes.update({
        f"data_sha256_{name}": file_sha256(path)
        for name, path in (data_paths or {}).items()
    })

    setup(**(tracking_kwargs or {}))
    split_ics = []
    with parent_run(model_name, tier, variant, family,
                    splits_hash=splits_hash, seeds=seeds,
                    extra_tags=input_hashes) as parent:
        mlflow.log_params({
            **parent_params,
            "target": target,
            "embargo": embargo,
            "n_features": len(features),
            "n_splits": len(split_indices),
        })
        mlflow.log_dict({"features": features}, "features.json")

        for s in split_indices:
            combo = combos[s]
            train_pos, test_pos = split_positions(
                model_pos, groups, combo, len(calendar), embargo=embargo
            )
            train, test = split_frames(panel, calendar, train_pos, test_pos)

            with child_run(s, combo, n_train=len(train), n_test=len(test)):
                fitted = fit_predict_split(
                    s, combo, train_pos, test_pos, train, test, mr, calendar, features, weekly
                )
                if len(fitted) == 5:
                    pred_vals, child_params, child_metrics, inner_ic, summary = fitted
                    fitted_model = None
                elif len(fitted) == 6:
                    (pred_vals, child_params, child_metrics, inner_ic,
                     summary, fitted_model) = fitted
                else:
                    raise RuntimeError(
                        "fit_predict_split must return 5 or 6 values"
                    )

                preds = test[["date", "ticker", target, RET]].copy()
                preds["pred"] = pred_vals
                preds["split_idx"] = s
                if len(preds) != len(test):
                    raise RuntimeError(
                        f"split {s} produced {len(preds)} predictions for {len(test)} test rows"
                    )
                if not np.isfinite(preds["pred"].to_numpy()).all():
                    raise RuntimeError(f"split {s} produced non-finite predictions")
                if preds.duplicated(["date", "ticker"]).any():
                    raise RuntimeError(
                        f"split {s} produced duplicate date/ticker prediction rows"
                    )

                expected = weekly[weekly.isin(calendar[test_pos])]
                wk = preds[preds["date"].isin(expected)]
                counts = wk.groupby("date").size()
                if not counts.reindex(expected, fill_value=0).eq(n_stocks).all():
                    raise RuntimeError(
                        f"split {s}: every weekly test date must have {n_stocks} tickers"
                    )
                ic = rank_ic_by_date(wk)
                if ic.empty or not np.isfinite(ic.to_numpy()).all():
                    raise RuntimeError(f"split {s} produced undefined weekly rank IC")
                split_ics.append(float(ic.mean()))

                if child_params:
                    mlflow.log_params(child_params)
                mlflow.log_metrics({
                    "mean_weekly_ic": float(ic.mean()),
                    "n_weekly_dates": int(len(ic)),
                    **child_metrics,
                })
                mlflow.log_dict(inner_ic, "inner_ic.json")
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "predictions.parquet"
                    preds.to_parquet(path, index=False)
                    mlflow.log_artifact(str(path), artifact_path="predictions")
                    if fitted_model is not None:
                        model_path = Path(tmp) / "model.pkl"
                        with model_path.open("wb") as f:
                            pickle.dump(fitted_model, f)
                        mlflow.log_artifact(str(model_path), artifact_path="model")

            print(
                f"{tier} split {s:02d} {combo}: {summary}, "
                f"weekly dates={len(ic)}, weekly IC={ic.mean():+.4f}"
            )

        mlflow.log_metric("mean_split_weekly_ic", float(np.mean(split_ics)))
    return parent.info.run_id


def parse_runner_args(description, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("tier", help="Feature tier (e.g. F0, F1, F2)")
    parser.add_argument("family", help="Trial family (core, robustness, tuning, cost_grid, smoke)")
    parser.add_argument("variant", help="Trial variant label (e.g. main, dry)")
    parser.add_argument("splits", nargs="?", default=None,
                        help="Optional comma-separated split indices for non-core runs")
    args = parser.parse_args(argv)
    subset = [int(x) for x in args.splits.split(",")] if args.splits else None
    return args.tier, args.family, args.variant, subset
