"""Inner purged folds for nested model selection."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from models.cpcv import split_positions
from models.runner import RET, TARGET, rank_ic_by_date
from models.tracking import SEEDS

RIDGE_GRID = (1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0)

RF_FIXED = dict(
    criterion="squared_error",
    bootstrap=True,
    max_depth=None,
    max_samples=None,
    min_samples_split=2,
    n_estimators=200,
    n_jobs=-1,
)
RF_SEEDS = SEEDS
RF_GRID = [
    {"min_samples_leaf": leaf, "max_features": features}
    for leaf, features in product((5, 20), ("sqrt", 0.5))
]

XGB_FIXED = dict(
    objective="reg:squarederror",
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=10.0,
    tree_method="hist",
)
XGB_SEEDS = SEEDS
XGB_GRID = [
    {"max_depth": d, "n_estimators": n, "min_child_weight": w}
    for d, n, w in product((2, 3), (100, 300), (50, 200))
]


def _fold_mean_ic(scored):
    """Mean weekly rank IC for one fold; returns NaN if any date IC is undefined."""
    ic = rank_ic_by_date(scored)
    if ic.empty or not np.isfinite(ic.to_numpy()).all():
        return np.nan
    return float(ic.mean())


def _aggregate_ic(rows, key_col):
    """Mean IC per candidate; any non-finite fold invalidates the candidate."""
    mean_ic = pd.DataFrame(rows).groupby(key_col)["ic"].apply(
        lambda s: float(s.mean()) if np.isfinite(s.to_numpy()).all() else np.nan
    )
    valid = mean_ic.dropna()
    if valid.empty:
        raise ValueError("All hyperparameter candidates produced non-finite inner IC")
    return mean_ic, valid


def _inner_fold_frames(mr, calendar, outer_train_pos, weekly_dates, n_splits=4):
    """Yield (fold_idx, tr_pos, tr_df, va_df) for inner purged CV."""
    folds = inner_splits(outer_train_pos, len(calendar), n_splits=n_splits)
    weekly_dates = pd.DatetimeIndex(weekly_dates)
    for k, (tr_pos, va_pos) in enumerate(folds):
        tr = mr[mr["date"].isin(calendar[tr_pos])]
        va = mr[
            mr["date"].isin(calendar[va_pos])
            & mr["date"].isin(weekly_dates)
        ]
        yield k, tr_pos, tr, va


def select_ridge_alpha(mr, calendar, outer_train_pos, features,
                       weekly_dates, grid=RIDGE_GRID):
    """Pick alpha by mean weekly rank IC over the inner validation folds."""
    rows = []
    for k, _, tr, va in _inner_fold_frames(mr, calendar, outer_train_pos, weekly_dates):
        for alpha in grid:
            model = Ridge(alpha=alpha, solver="svd")
            model.fit(tr[features], tr[TARGET])
            scored = va[["date", RET]].copy()
            scored["pred"] = model.predict(va[features])
            rows.append({
                "fold": k,
                "alpha": alpha,
                "ic": _fold_mean_ic(scored),
            })

    mean_ic, valid = _aggregate_ic(rows, "alpha")
    best = valid.index[valid >= valid.max() - 1e-12].max()
    return float(best), mean_ic


def rf_model(config, seed):
    return RandomForestRegressor(**RF_FIXED, **config, random_state=seed)


def rf_complexity(config):
    """Prefer a larger leaf, then fewer candidate features per split."""
    feature_rank = 0 if config["max_features"] == "sqrt" else 1
    return -config["min_samples_leaf"], feature_rank


def select_rf_config(mr, calendar, outer_train_pos, features,
                     weekly_dates, grid=RF_GRID, seeds=RF_SEEDS):
    """Pick the RF config by mean weekly rank IC over inner folds and seeds."""
    rows = []
    for k, _, tr, va in _inner_fold_frames(
        mr, calendar, outer_train_pos, weekly_dates
    ):
        for i, config in enumerate(grid):
            for seed in seeds:
                model = rf_model(config, seed)
                model.fit(tr[features], tr[TARGET])
                scored = va[["date", RET]].copy()
                scored["pred"] = model.predict(va[features])
                rows.append({
                    "fold": k,
                    "config": i,
                    "seed": seed,
                    "ic": _fold_mean_ic(scored),
                })

    mean_ic, valid = _aggregate_ic(rows, "config")
    tied = valid.index[valid >= valid.max() - 1e-12]
    best = min(tied, key=lambda i: rf_complexity(grid[i]))
    return grid[best], mean_ic


def inner_splits(
    outer_train_pos,
    n_calendar,
    n_splits=4,
    horizon=5,
    embargo=20,
):
    """Return inner train/validation pairs as original calendar positions."""
    positions = np.asarray(outer_train_pos)

    if positions.ndim != 1 or len(positions) == 0:
        raise ValueError("outer_train_pos must be a non-empty 1D array")
    if not np.issubdtype(positions.dtype, np.integer):
        raise ValueError("outer_train_pos must contain integer positions")
    if not isinstance(n_calendar, (int, np.integer)) or n_calendar <= 0:
        raise ValueError("n_calendar must be a positive integer")
    if not isinstance(n_splits, (int, np.integer)):
        raise ValueError("n_splits must be an integer")
    if n_splits < 2 or n_splits > len(positions):
        raise ValueError("n_splits must be between 2 and the number of dates")
    if positions[0] < 0 or positions[-1] >= n_calendar:
        raise ValueError("positions are outside the calendar")
    if not np.all(np.diff(positions) > 0):
        raise ValueError("positions must be sorted and unique")
    for name, value in (("horizon", horizon), ("embargo", embargo)):
        if not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    groups = np.array_split(positions, n_splits)
    folds = []

    for fold_id in range(n_splits):
        train_pos, valid_pos = split_positions(
            positions,
            groups,
            (fold_id,),
            n_calendar,
            horizon=horizon,
            embargo=embargo,
        )
        if len(train_pos) == 0:
            raise ValueError(f"inner fold {fold_id} has no training dates")
        folds.append((train_pos, valid_pos))

    return folds


def xgb_model(config, seed):
    return XGBRegressor(**XGB_FIXED, **config, random_state=seed)


def xgb_complexity(config):
    """Sort key for ties: fewer trees, then shallower, then larger min_child_weight."""
    return (config["n_estimators"], config["max_depth"],
            -config["min_child_weight"])


def add_macro(frame, tf):
    """Append the z_ and ix_ columns from a fitted FoldMacroTransformer."""
    m = tf.transform(frame)
    cols = [c for c in m.columns if c not in ("date", "ticker")]
    out = frame.copy()
    out[cols] = m[cols].to_numpy()
    return out


def select_xgb_config(mr, calendar, outer_train_pos, features,
                      weekly_dates, grid=XGB_GRID, seeds=XGB_SEEDS,
                      macro_factory=None):
    """Pick the config with the best mean weekly rank IC over inner folds and seeds.

    macro_factory (F2 only): callable returning a fresh FoldMacroTransformer,
    fit on each inner training fold's dates.
    """
    rows = []
    for k, tr_pos, tr, va in _inner_fold_frames(mr, calendar, outer_train_pos, weekly_dates):
        if macro_factory is not None:
            tf = macro_factory().fit(calendar[tr_pos])
            tr, va = add_macro(tr, tf), add_macro(va, tf)
        for i, config in enumerate(grid):
            for seed in seeds:
                model = xgb_model(config, seed)
                model.fit(tr[features], tr[TARGET])
                scored = va[["date", RET]].copy()
                scored["pred"] = model.predict(va[features])
                rows.append({
                    "fold": k, "config": i, "seed": seed,
                    "ic": _fold_mean_ic(scored),
                })

    mean_ic, valid = _aggregate_ic(rows, "config")
    tied = valid.index[valid >= valid.max() - 1e-12]
    best = min(tied, key=lambda i: xgb_complexity(grid[i]))
    return grid[best], mean_ic
