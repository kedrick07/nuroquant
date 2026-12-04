"""Tuned Random Forest over CPCV splits, logged to MLflow."""
import numpy as np

from models.runner import PANEL_PATH, TARGET, parse_runner_args, run_cpcv_experiment
from models.tracking import SEEDS
from models.tuning import (
    RF_FIXED, RF_GRID, RF_SEEDS, rf_model, select_rf_config,
)


def config_name(config):
    max_features = str(config["max_features"]).replace(".", "p")
    return f"leaf{config['min_samples_leaf']}_mf{max_features}"


def run_rf(tier, family="core", variant="main", splits=None,
           panel_path=PANEL_PATH, tracking_kwargs=None):
    def fit_predict_split(s, combo, train_pos, test_pos, train, test,
                          mr, calendar, features, weekly):
        config, inner = select_rf_config(
            mr, calendar, train_pos, features, weekly
        )
        seed_preds = []
        models = []
        for seed in RF_SEEDS:
            model = rf_model(config, seed)
            model.fit(train[features], train[TARGET])
            seed_preds.append(model.predict(test[features]))
            models.append(model)

        name = config_name(config)
        return (
            np.mean(seed_preds, axis=0),
            {
                "selected_config": name,
                "selected_min_samples_leaf": config["min_samples_leaf"],
                "selected_max_features": config["max_features"],
            },
            {"inner_best_ic": float(inner.max())},
            {config_name(RF_GRID[i]): float(value)
             for i, value in inner.items()},
            name,
            models,
        )

    return run_cpcv_experiment(
        model_name="random_forest",
        tier=tier,
        allowed_tiers=("F0", "F1"),
        family=family,
        variant=variant,
        splits=splits,
        seeds=SEEDS,
        parent_params={
            "fixed_params": str(RF_FIXED),
            "grid": str([config_name(config) for config in RF_GRID]),
            "inner_folds": 4,
            "selection_metric": "mean_weekly_rank_ic",
        },
        fit_predict_split=fit_predict_split,
        panel_path=panel_path,
        tracking_kwargs=tracking_kwargs,
    )


if __name__ == "__main__":
    tier, family, variant, subset = parse_runner_args(
        "Run tuned Random Forest over CPCV splits"
    )
    print("parent run:", run_rf(tier, family, variant, subset))
