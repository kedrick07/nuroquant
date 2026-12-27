"""Tuned XGBoost over CPCV splits, logged to MLflow."""
import argparse
import numpy as np
from pathlib import Path
import xgboost

from models.runner import (
    PANEL_PATH, TARGET, TARGET_RET5_XS, run_cpcv_experiment,
)
from models.tracking import SEEDS
from models.transform import (
    MACRO_PATH, RECIPE_PATH, FoldMacroTransformer, load_macro, load_recipe,
)
from models.tuning import (
    XGB_FIXED, XGB_GRID, add_macro, select_xgb_config, xgb_model,
    xgb_training_target,
)


def config_name(c):
    return f"d{c['max_depth']}_n{c['n_estimators']}_w{c['min_child_weight']}"


def parse_xgb_args(argv=None):
    parser = argparse.ArgumentParser(description="Run tuned XGBoost over CPCV splits")
    parser.add_argument("tier", help="Feature tier (e.g. F0, F1, F2)")
    parser.add_argument("family", help="Trial family (core, robustness, tuning, cost_grid, smoke)")
    parser.add_argument("variant", help="Trial variant label (e.g. main, dry)")
    parser.add_argument(
        "splits", nargs="?", default=None,
        help="Optional comma-separated split indices for non-core runs",
    )
    parser.add_argument("--panel-path", type=Path, default=PANEL_PATH)
    parser.add_argument(
        "--target", choices=(TARGET, TARGET_RET5_XS), default=TARGET,
        help="Training target",
    )
    parser.add_argument(
        "--embargo", type=int, default=20,
        help="CPCV and inner-fold embargo in trading days",
    )
    parser.add_argument(
        "--allow-nan-sentiment", action="store_true",
        help="Allow the registered 232-row NVDA gap sentiment mask (F1 only)",
    )
    args = parser.parse_args(argv)
    subset = [int(x) for x in args.splits.split(",")] if args.splits else None
    if args.embargo < 0:
        parser.error("--embargo must be a non-negative integer")
    return (
        args.tier, args.family, args.variant, subset, args.panel_path,
        args.target, args.embargo, args.allow_nan_sentiment,
    )


def run_xgb(tier, family="core", variant="main", splits=None,
            panel_path=PANEL_PATH, macro_path=MACRO_PATH,
            recipe_path=RECIPE_PATH, tracking_kwargs=None, target=TARGET,
            embargo=20, allow_nan_sentiment=False):
    if target not in (TARGET, TARGET_RET5_XS):
        raise ValueError(f"unsupported XGBoost target {target!r}")
    if not isinstance(embargo, int) or embargo < 0:
        raise ValueError("embargo must be a non-negative integer")
    if allow_nan_sentiment and tier != "F1":
        raise ValueError("allow_nan_sentiment is only supported for F1")
    recipe = factory = None
    if tier == "F2":
        recipe = load_recipe(recipe_path)
        macro = load_macro(recipe, macro_path)
        if not np.isfinite(macro.to_numpy()).all():
            raise ValueError("macro data contains non-finite values")

        def factory():
            return FoldMacroTransformer(macro, recipe)

    def fit_predict_split(s, combo, train_pos, test_pos, train, test,
                          mr, calendar, features, weekly):
        if factory is not None:
            tf = factory().fit(calendar[train_pos])
            train = add_macro(train, tf)
            test = add_macro(test, tf)

        config, inner = select_xgb_config(
            mr, calendar, train_pos, features, weekly,
            macro_factory=factory, target=target, embargo=embargo,
        )
        seed_preds = []
        models = []
        for seed in SEEDS:
            model = xgb_model(config, seed)
            model.fit(train[features], xgb_training_target(train, target))
            seed_preds.append(model.predict(test[features]))
            models.append(model)

        pred = np.mean(seed_preds, axis=0)
        cname = config_name(config)
        return (
            pred,
            {
                "selected_config": cname,
                "selected_max_depth": config["max_depth"],
                "selected_n_estimators": config["n_estimators"],
                "selected_min_child_weight": config["min_child_weight"],
            },
            {"inner_best_ic": float(inner.max())},
            {config_name(XGB_GRID[i]): float(v) for i, v in inner.items()},
            cname,
            models,
        )

    return run_cpcv_experiment(
        model_name="xgboost",
        tier=tier,
        allowed_tiers=("F0", "F1", "F2"),
        family=family,
        variant=variant,
        splits=splits,
        seeds=SEEDS,
        parent_params={
            "xgboost_version": xgboost.__version__,
            "fixed_params": str(XGB_FIXED),
            "grid": str([config_name(c) for c in XGB_GRID]),
            "inner_folds": 4,
            "selection_metric": "mean_weekly_rank_ic",
            "allow_nan_sentiment": allow_nan_sentiment,
        },
        fit_predict_split=fit_predict_split,
        recipe=recipe,
        panel_path=panel_path,
        tracking_kwargs=tracking_kwargs,
        data_paths={"macro": macro_path, "recipe": recipe_path} if tier == "F2" else None,
        target=target,
        embargo=embargo,
        allow_nan_sentiment=allow_nan_sentiment,
    )


def main(argv=None):
    (tier, family, variant, subset, panel_path, target, embargo,
     allow_nan_sentiment) = parse_xgb_args(argv)
    print("parent run:", run_xgb(
        tier, family, variant, subset, panel_path=panel_path, target=target,
        embargo=embargo, allow_nan_sentiment=allow_nan_sentiment,
    ))


if __name__ == "__main__":
    main()
