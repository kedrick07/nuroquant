"""Tuned XGBoost over CPCV splits, logged to MLflow."""
import numpy as np
import xgboost

from models.runner import PANEL_PATH, TARGET, parse_runner_args, run_cpcv_experiment
from models.tracking import SEEDS
from models.transform import (
    MACRO_PATH, RECIPE_PATH, FoldMacroTransformer, load_macro, load_recipe,
)
from models.tuning import (
    XGB_FIXED, XGB_GRID, add_macro, select_xgb_config, xgb_model,
)


def config_name(c):
    return f"d{c['max_depth']}_n{c['n_estimators']}_w{c['min_child_weight']}"


def run_xgb(tier, family="core", variant="main", splits=None,
            panel_path=PANEL_PATH, macro_path=MACRO_PATH,
            recipe_path=RECIPE_PATH, tracking_kwargs=None):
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
            macro_factory=factory,
        )
        seed_preds = []
        models = []
        for seed in SEEDS:
            model = xgb_model(config, seed)
            model.fit(train[features], train[TARGET])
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
        },
        fit_predict_split=fit_predict_split,
        recipe=recipe,
        panel_path=panel_path,
        tracking_kwargs=tracking_kwargs,
        data_paths={"macro": macro_path, "recipe": recipe_path} if tier == "F2" else None,
    )


if __name__ == "__main__":
    tier, family, variant, subset = parse_runner_args("Run tuned XGBoost over CPCV splits")
    print("parent run:", run_xgb(tier, family, variant, subset))
