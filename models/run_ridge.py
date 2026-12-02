"""Tuned Ridge over CPCV splits, logged to MLflow."""
from sklearn.linear_model import Ridge

from models.runner import PANEL_PATH, TARGET, parse_runner_args, run_cpcv_experiment
from models.tuning import RIDGE_GRID, select_ridge_alpha


def run_ridge(tier, family="core", variant="main", splits=None,
              panel_path=PANEL_PATH, tracking_kwargs=None):
    def fit_predict_split(s, combo, train_pos, test_pos, train, test,
                          mr, calendar, features, weekly):
        alpha, inner = select_ridge_alpha(
            mr, calendar, train_pos, features, weekly
        )
        model = Ridge(alpha=alpha, solver="svd")
        model.fit(train[features], train[TARGET])
        pred = model.predict(test[features])
        return (
            pred,
            {"alpha_selected": alpha},
            {"inner_best_ic": float(inner.max())},
            {str(a): float(v) for a, v in inner.items()},
            f"alpha={alpha:g}",
            model,
        )

    return run_cpcv_experiment(
        model_name="ridge",
        tier=tier,
        allowed_tiers=("F0", "F1"),
        family=family,
        variant=variant,
        splits=splits,
        seeds=(),
        parent_params={
            "alpha_grid": str(RIDGE_GRID),
            "inner_folds": 4,
            "selection_metric": "mean_weekly_rank_ic",
        },
        fit_predict_split=fit_predict_split,
        panel_path=panel_path,
        tracking_kwargs=tracking_kwargs,
    )


if __name__ == "__main__":
    tier, family, variant, subset = parse_runner_args("Run tuned Ridge over CPCV splits")
    print("parent run:", run_ridge(tier, family, variant, subset))
