"""Verify completeness of the existing Phase 3 MLflow runs."""
import argparse

import mlflow
from mlflow.tracking import MlflowClient

from models.tracking import setup


CORE_TRIALS = {
    "ridge": {"F0", "F1"},
    "xgboost": {"F0", "F1", "F2"},
}


def phase3_status(db_path="mlflow.db", experiment="nuroquant"):
    setup(db_path=db_path, experiment=experiment)
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        return {}

    client = MlflowClient()
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string="tags.trial_family = 'core'",
    )
    status = {}
    for model, tiers in CORE_TRIALS.items():
        for tier in sorted(tiers):
            matching = [
                run for run in runs
                if run.data.tags.get("model") == model
                and run.data.tags.get("tier") == tier
                and run.data.tags.get("variant") == "main"
            ]
            status[f"{model}_{tier}_main"] = {
                "present": bool(matching),
                "finished": sum(run.info.status == "FINISHED" for run in matching),
                "children": sum(
                    len(client.search_runs(
                        [exp.experiment_id],
                        filter_string=(
                            "tags.mlflow.parentRunId = "
                            f"'{run.info.run_id}'"
                        ),
                    ))
                    for run in matching
                ),
            }
    return status


def main():
    parser = argparse.ArgumentParser(
        description="Check existing Phase 3 core MLflow trial completeness"
    )
    parser.add_argument("--db", default="mlflow.db")
    parser.add_argument("--experiment", default="nuroquant")
    args = parser.parse_args()

    status = phase3_status(args.db, args.experiment)
    failures = []
    for trial, values in status.items():
        ok = values["present"] and values["finished"] == 1 and values["children"] == 28
        if not ok:
            failures.append(trial)
        print(
            f"{trial}: present={values['present']} "
            f"finished={values['finished']} children={values['children']} "
            f"{'PASS' if ok else 'FAIL'}"
        )

    if failures:
        raise SystemExit(
            "Phase 3 incomplete: " + ", ".join(failures)
        )


if __name__ == "__main__":
    main()
