"""Read-only checks for the expected Phase 3 core MLflow trials."""
import argparse
import math
import sqlite3
from pathlib import Path

from models.tracking import current_splits_hash


CORE_TRIALS = {
    "ridge": {"F0", "F1"},
    "xgboost": {"F0", "F1", "F2"},
    "random_forest": {"F0", "F1"},
    "lstm": {"F0", "F1"},
}
EXPECTED_FEATURES = {"F0": 12, "F1": 18, "F2": 36}
EXPECTED_SEEDS = {"ridge": "", "xgboost": "42,43,44",
                  "random_forest": "42,43,44", "lstm": "42,43,44"}


def _expected_trials():
    return {
        f"{model}_{tier}_main": (model, tier)
        for model, tiers in CORE_TRIALS.items()
        for tier in sorted(tiers)
    }


def _failed_trial():
    return {
        "checks": {
            "one_parent": False,
            "parent_finished": False,
            "exactly_28_children": False,
            "28_children_finished": False,
            "counts_toward_N": False,
            "git_dirty_false": False,
            "splits_sha256": False,
            "seeds": False,
            "n_features": False,
            "mean_weekly_ic": False,
        },
        "details": {},
    }


def _read_trial_rows(db_path, experiment):
    uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row
        experiment_row = connection.execute(
            "SELECT experiment_id FROM experiments WHERE name = ?",
            (experiment,),
        ).fetchone()
        if experiment_row is None:
            return None

        rows = connection.execute(
            "SELECT run_uuid, status FROM runs WHERE experiment_id = ?",
            (experiment_row["experiment_id"],),
        ).fetchall()
        run_ids = {row["run_uuid"] for row in rows}
        tags = {run_id: {} for run_id in run_ids}
        params = {run_id: {} for run_id in run_ids}
        metrics = {run_id: {} for run_id in run_ids}
        for row in connection.execute("SELECT run_uuid, key, value FROM tags"):
            if row["run_uuid"] in run_ids:
                tags[row["run_uuid"]][row["key"]] = row["value"]
        for row in connection.execute("SELECT run_uuid, key, value FROM params"):
            if row["run_uuid"] in run_ids:
                params[row["run_uuid"]][row["key"]] = row["value"]
        for row in connection.execute(
            "SELECT run_uuid, key, value, timestamp, step FROM metrics"
        ):
            if row["run_uuid"] in run_ids:
                metrics[row["run_uuid"]].setdefault(row["key"], []).append(
                    (row["timestamp"], row["step"], row["value"])
                )
        return [
            {
                "run_id": row["run_uuid"],
                "status": row["status"],
                "tags": tags[row["run_uuid"]],
                "params": params[row["run_uuid"]],
                "metrics": metrics[row["run_uuid"]],
            }
            for row in rows
        ]


def _latest_metric(run, key):
    values = run["metrics"].get(key, [])
    if not values:
        return None
    return max(values, key=lambda value: (value[0], value[1]))[2]


def _check_trial(runs, trial_id, model, tier, splits_hash):
    parents = [
        run for run in runs
        if run["tags"].get("trial_id") == trial_id
    ]
    parent = parents[0] if len(parents) == 1 else None
    parent_ids = {run["run_id"] for run in parents}
    children = [
        run for run in runs
        if run["tags"].get("mlflow.parentRunId") in parent_ids
    ]
    finished_children = [
        child for child in children if child["status"] == "FINISHED"
    ]

    parent_metric = _latest_metric(parent, "mean_split_weekly_ic") if parent else None
    child_metrics = [
        _latest_metric(child, "mean_weekly_ic")
        for child in finished_children
    ]
    child_metrics_complete = (
        len(child_metrics) == 28
        and all(value is not None and math.isfinite(value) for value in child_metrics)
    )
    child_mean = (
        sum(child_metrics) / len(child_metrics)
        if child_metrics_complete
        else None
    )

    checks = {
        "one_parent": len(parents) == 1,
        "parent_finished": parent is not None and parent["status"] == "FINISHED",
        "exactly_28_children": len(children) == 28,
        "28_children_finished": len(finished_children) == 28,
        "counts_toward_N": (
            parent is not None
            and parent["tags"].get("counts_toward_N") == "true"
        ),
        "git_dirty_false": (
            parent is not None and parent["tags"].get("git_dirty") == "false"
        ),
        "splits_sha256": (
            parent is not None
            and parent["tags"].get("splits_sha256") == splits_hash
        ),
        "seeds": (
            parent is not None
            and parent["tags"].get("seeds") == EXPECTED_SEEDS[model]
        ),
        "n_features": (
            parent is not None
            and parent["params"].get("n_features") == str(EXPECTED_FEATURES[tier])
        ),
        "mean_weekly_ic": (
            parent is not None
            and parent_metric is not None
            and child_metrics_complete
            and math.isclose(parent_metric, child_mean, rel_tol=0.0, abs_tol=1e-12)
        ),
    }
    return {
        "checks": checks,
        "details": {
            "parent_count": len(parents),
            "children": len(children),
            "finished_children": len(finished_children),
            "parent_mean_split_weekly_ic": parent_metric,
            "mean_child_mean_weekly_ic": child_mean,
        },
    }


def phase3_status(db_path="mlflow.db", experiment="nuroquant", trial=None,
                  splits_hash=None):
    """Return each expected trial's checks without modifying the MLflow store."""
    expected = _expected_trials()
    if trial is not None and trial not in expected:
        raise ValueError(f"unknown core trial_id {trial!r}")

    selected = [trial] if trial is not None else list(expected)
    result = {trial_id: _failed_trial() for trial_id in selected}
    db_path = Path(db_path)
    if not db_path.is_file():
        return result

    current_hash = splits_hash or current_splits_hash()
    runs = _read_trial_rows(db_path, experiment)
    if runs is None:
        return result

    for trial_id in selected:
        model, tier = expected[trial_id]
        result[trial_id] = _check_trial(
            runs, trial_id, model, tier, current_hash
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check existing Phase 3 core MLflow trial completeness"
    )
    parser.add_argument("--db", default="mlflow.db")
    parser.add_argument("--experiment", default="nuroquant")
    parser.add_argument(
        "--trial",
        choices=sorted(_expected_trials()),
        help="check one trial_id; by default check every expected core trial",
    )
    args = parser.parse_args(argv)

    status = phase3_status(args.db, args.experiment, trial=args.trial)
    failures = []
    for trial_id, values in status.items():
        failed_checks = [
            name for name, passed in values["checks"].items() if not passed
        ]
        for name, passed in values["checks"].items():
            print(f"{trial_id} {name}: {'PASS' if passed else 'FAIL'}")
        if failed_checks:
            failures.append(f"{trial_id} ({', '.join(failed_checks)})")

    if failures:
        raise SystemExit("Phase 3 QA failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
