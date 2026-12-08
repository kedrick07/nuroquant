"""Export verified Phase 3 weekly path IC and trial metadata from MLflow."""
import argparse
import math
import tempfile
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from models.cpcv import assign_paths, load_calendar, make_combos, make_groups
from models.runner import rank_ic_by_date, weekly_eval_dates


EXPECTED_WEEKLY_DATES = 239
EXPECTED_CHILDREN = 28
EXPECTED_PATHS = 7
WEEKLY_COLUMNS = ["date", "trial_id", "mean_path_ic"]
TRIAL_COLUMNS = [
    "trial_id", "family", "model", "tier", "variant", "parent_run_id",
    "git_commit", "n_children", "mean_split_weekly_ic", "mean_path_ic",
]


def _read_only_tracking_uri(db_path):
    database = Path(db_path).expanduser().resolve()
    if not database.is_file():
        raise FileNotFoundError(f"MLflow database does not exist: {database}")
    encoded_path = quote(str(database), safe="/")
    return f"sqlite:///file:{encoded_path}?mode=ro&uri=true"


def _latest_predictions(client, run_id, destination):
    artifact = client.download_artifacts(
        run_id,
        "predictions/predictions.parquet",
        dst_path=str(destination),
    )
    return pd.read_parquet(artifact)


def _check_weekly_rows(
    frame, expected_test_dates, expected_weekly_dates, trial_id, split_idx
):
    required = {"date", "ticker", "target_ret5", "pred"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise RuntimeError(
            f"{trial_id} split {split_idx}: prediction artifact lacks "
            f"columns {sorted(missing_columns)}"
        )

    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame.duplicated(["date", "ticker"]).any():
        raise RuntimeError(
            f"{trial_id} split {split_idx}: duplicate (date, ticker) rows"
        )
    unexpected_dates = set(frame["date"]) - set(expected_test_dates)
    if unexpected_dates:
        raise RuntimeError(
            f"{trial_id} split {split_idx}: artifact contains dates outside "
            "its CPCV test groups"
        )

    weekly = frame[frame["date"].isin(expected_weekly_dates)]
    counts = weekly.groupby("date")["ticker"].nunique()
    if not counts.index.equals(expected_weekly_dates):
        missing = expected_weekly_dates.difference(counts.index)
        raise RuntimeError(
            f"{trial_id} split {split_idx}: missing weekly date(s) "
            f"{[date.strftime('%Y-%m-%d') for date in missing]}"
        )
    if weekly.groupby("date").size().ne(counts).any():
        raise RuntimeError(
            f"{trial_id} split {split_idx}: duplicate ticker rows on a weekly date"
        )
    return weekly, counts


def compute_trial_outputs(
    trial_id,
    split_predictions,
    split_metrics,
    calendar,
    model_pos,
    parent_mean_split_weekly_ic,
):
    """Validate split artifacts and return per-date path IC plus trial mean."""
    calendar = pd.DatetimeIndex(calendar)
    combos = make_combos()
    groups = make_groups(model_pos)
    paths = assign_paths(combos)
    weekly_dates = weekly_eval_dates(calendar, model_pos)
    if len(weekly_dates) != EXPECTED_WEEKLY_DATES:
        raise RuntimeError(
            f"expected {EXPECTED_WEEKLY_DATES} weekly dates, found {len(weekly_dates)}"
        )
    if len(paths) != EXPECTED_PATHS:
        raise RuntimeError(f"expected {EXPECTED_PATHS} CPCV paths, found {len(paths)}")
    if set(split_predictions) != set(range(len(combos))):
        raise RuntimeError(
            f"{trial_id}: expected prediction artifacts for all {len(combos)} "
            "splits"
        )
    if set(split_metrics) != set(range(len(combos))):
        raise RuntimeError(
            f"{trial_id}: expected logged mean_weekly_ic for all "
            f"{len(combos)} splits"
        )

    prepared = {}
    stock_counts = set()
    child_metrics = []
    for split_idx, combo in enumerate(combos):
        split_positions = np.concatenate([groups[group] for group in combo])
        split_dates = pd.DatetimeIndex(calendar[split_positions]).sort_values()
        expected_weekly = weekly_dates[weekly_dates.isin(split_dates)]
        weekly, counts = _check_weekly_rows(
            split_predictions[split_idx],
            split_dates,
            expected_weekly,
            trial_id,
            split_idx,
        )
        stock_counts.update(int(value) for value in counts.unique())

        split_ic = rank_ic_by_date(weekly).sort_index()
        if not split_ic.index.equals(expected_weekly):
            raise RuntimeError(
                f"{trial_id} split {split_idx}: recomputed IC does not cover "
                "every expected weekly date"
            )
        if not np.isfinite(split_ic.to_numpy()).all():
            raise RuntimeError(
                f"{trial_id} split {split_idx}: recomputed weekly IC is non-finite"
            )
        recomputed_mean = float(split_ic.mean())
        logged_mean = float(split_metrics[split_idx])
        if not math.isclose(
            recomputed_mean, logged_mean, rel_tol=0.0, abs_tol=1e-12
        ):
            raise RuntimeError(
                f"{trial_id} split {split_idx}: artifact mean weekly IC "
                f"{recomputed_mean:.17g} does not match logged child metric "
                f"{logged_mean:.17g}"
            )
        child_metrics.append(logged_mean)
        prepared[split_idx] = split_predictions[split_idx].copy()
        prepared[split_idx]["date"] = pd.to_datetime(
            prepared[split_idx]["date"], errors="raise"
        )

    if len(stock_counts) != 1:
        raise RuntimeError(
            f"{trial_id}: stock count is inconsistent across weekly dates: "
            f"{sorted(stock_counts)}"
        )
    if not math.isclose(
        float(np.mean(child_metrics)),
        float(parent_mean_split_weekly_ic),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            f"{trial_id}: mean child weekly IC does not match parent "
            "mean_split_weekly_ic"
        )

    path_ics = []
    for path_idx, path in enumerate(paths):
        path_frames = []
        for group_idx, split_idx in path.items():
            group_dates = pd.DatetimeIndex(calendar[groups[group_idx]])
            expected_group_weekly = weekly_dates[
                weekly_dates.isin(group_dates)
            ]
            path_frames.append(
                prepared[split_idx][
                    prepared[split_idx]["date"].isin(expected_group_weekly)
                ]
            )
        path_frame = pd.concat(path_frames, ignore_index=True)
        if path_frame.duplicated(["date", "ticker"]).any():
            raise RuntimeError(
                f"{trial_id} path {path_idx}: duplicate (date, ticker) rows"
            )
        date_counts = path_frame.groupby("date").size().sort_index()
        if not date_counts.index.equals(weekly_dates):
            missing = weekly_dates.difference(date_counts.index)
            extra = date_counts.index.difference(weekly_dates)
            raise RuntimeError(
                f"{trial_id} path {path_idx}: weekly-date coverage mismatch; "
                f"missing={[d.strftime('%Y-%m-%d') for d in missing]}, "
                f"extra={[d.strftime('%Y-%m-%d') for d in extra]}"
            )
        if not date_counts.eq(next(iter(stock_counts))).all():
            raise RuntimeError(
                f"{trial_id} path {path_idx}: stock count varies by date"
            )
        path_ic = rank_ic_by_date(path_frame).sort_index()
        if not path_ic.index.equals(weekly_dates):
            raise RuntimeError(
                f"{trial_id} path {path_idx}: IC does not cover all weekly dates"
            )
        if not np.isfinite(path_ic.to_numpy()).all():
            raise RuntimeError(
                f"{trial_id} path {path_idx}: weekly IC is non-finite"
            )
        path_ics.append(path_ic.rename(f"path_{path_idx}"))

    path_matrix = pd.concat(path_ics, axis=1)
    if path_matrix.shape != (EXPECTED_WEEKLY_DATES, EXPECTED_PATHS):
        raise RuntimeError(
            f"{trial_id}: path IC matrix has unexpected shape {path_matrix.shape}"
        )
    mean_path_ic = path_matrix.mean(axis=1)
    weekly_output = pd.DataFrame({
        "date": weekly_dates,
        "trial_id": trial_id,
        "mean_path_ic": mean_path_ic.to_numpy(),
    })
    return weekly_output, float(mean_path_ic.mean())


def _parent_runs(client, experiment_id):
    runs = client.search_runs(
        [experiment_id],
        max_results=10000,
    )
    parents = [
        run for run in runs
        if run.data.tags.get("trial_family") in {"core", "robustness"}
        and not run.data.tags.get("mlflow.parentRunId")
    ]
    if not parents:
        raise RuntimeError("no core or robustness parent runs found")

    by_trial = {}
    for run in parents:
        trial_id = run.data.tags.get("trial_id")
        if not trial_id:
            raise RuntimeError(f"parent run {run.info.run_id} has no trial_id tag")
        by_trial.setdefault(trial_id, []).append(run)
    duplicates = {
        trial_id: [
            run.info.run_id for run in trial_group
            if run.info.status == "FINISHED"
            and run.data.tags.get("counts_toward_N") == "true"
        ]
        for trial_id, trial_group in by_trial.items()
    }
    duplicates = {
        trial_id: run_ids for trial_id, run_ids in duplicates.items()
        if len(run_ids) > 1
    }
    if duplicates:
        details = "; ".join(
            f"{trial_id}: {', '.join(run_ids)}"
            for trial_id, run_ids in sorted(duplicates.items())
        )
        raise RuntimeError(
            "multiple FINISHED parents count toward N for a trial_id: " + details
        )

    return sorted(parents, key=lambda run: (run.data.tags["trial_id"], run.info.run_id))


def _validate_output_location(db_path, out_dir):
    database = Path(db_path).expanduser().resolve()
    output_dir = Path(out_dir).expanduser().resolve()
    mlruns_dir = Path("mlruns").resolve()
    try:
        output_dir.relative_to(mlruns_dir)
    except ValueError:
        pass
    else:
        raise ValueError(f"output directory must not be inside {mlruns_dir}")

    output_files = {
        output_dir / "phase3_weekly_ic.csv",
        output_dir / "phase3_trials.csv",
    }
    if database in output_files:
        raise ValueError("CSV output path must not overwrite the MLflow database")
    return output_dir


def _export_parent(client, parent, calendar, model_pos, temp_dir):
    tags = parent.data.tags
    trial_id = tags["trial_id"]
    if parent.info.status != "FINISHED":
        raise RuntimeError(
            f"{trial_id}: parent run {parent.info.run_id} is "
            f"{parent.info.status}, not FINISHED"
        )
    if tags.get("counts_toward_N") != "true":
        raise RuntimeError(f"{trial_id}: parent does not count toward N")
    if "mean_split_weekly_ic" not in parent.data.metrics:
        raise RuntimeError(f"{trial_id}: parent lacks mean_split_weekly_ic")

    all_runs = client.search_runs(
        [parent.info.experiment_id],
        max_results=10000,
    )
    children = [
        run for run in all_runs
        if run.data.tags.get("mlflow.parentRunId") == parent.info.run_id
    ]
    if len(children) != EXPECTED_CHILDREN:
        raise RuntimeError(
            f"{trial_id}: expected {EXPECTED_CHILDREN} children, found {len(children)}"
        )
    if any(child.info.status != "FINISHED" for child in children):
        failed = [
            f"{child.data.tags.get('split_idx', '?')}={child.info.status}"
            for child in children if child.info.status != "FINISHED"
        ]
        raise RuntimeError(f"{trial_id}: non-FINISHED children: {', '.join(failed)}")

    children_by_split = {}
    combos = make_combos()
    for child in children:
        split_text = child.data.tags.get("split_idx")
        if split_text is None:
            raise RuntimeError(f"{trial_id}: child {child.info.run_id} has no split_idx")
        split_idx = int(split_text)
        if split_idx < 0 or split_idx >= EXPECTED_CHILDREN:
            raise RuntimeError(f"{trial_id}: invalid child split_idx {split_idx}")
        if split_idx in children_by_split:
            raise RuntimeError(f"{trial_id}: duplicate child for split {split_idx}")
        expected_groups = "-".join(map(str, combos[split_idx]))
        if child.data.tags.get("test_groups") != expected_groups:
            raise RuntimeError(
                f"{trial_id} split {split_idx}: test_groups tag does not match "
                f"the pinned CPCV split ({expected_groups})"
            )
        if "mean_weekly_ic" not in child.data.metrics:
            raise RuntimeError(
                f"{trial_id} split {split_idx}: child lacks mean_weekly_ic"
            )
        children_by_split[split_idx] = child
    if set(children_by_split) != set(range(EXPECTED_CHILDREN)):
        raise RuntimeError(f"{trial_id}: children do not cover split indices 0..27")

    predictions = {}
    metrics = {}
    for split_idx, child in sorted(children_by_split.items()):
        destination = Path(temp_dir) / child.info.run_id
        destination.mkdir(parents=True, exist_ok=True)
        predictions[split_idx] = _latest_predictions(
            client, child.info.run_id, destination
        )
        metrics[split_idx] = child.data.metrics["mean_weekly_ic"]

    weekly_output, mean_path_ic = compute_trial_outputs(
        trial_id=trial_id,
        split_predictions=predictions,
        split_metrics=metrics,
        calendar=calendar,
        model_pos=model_pos,
        parent_mean_split_weekly_ic=parent.data.metrics["mean_split_weekly_ic"],
    )
    trial_output = {
        "trial_id": trial_id,
        "family": tags.get("trial_family", ""),
        "model": tags.get("model", ""),
        "tier": tags.get("tier", ""),
        "variant": tags.get("variant", ""),
        "parent_run_id": parent.info.run_id,
        "git_commit": tags.get("git_commit", ""),
        "n_children": len(children),
        "mean_split_weekly_ic": parent.data.metrics["mean_split_weekly_ic"],
        "mean_path_ic": mean_path_ic,
    }
    return weekly_output, trial_output


def export_results(db_path="mlflow.db", out_dir="results", experiment="nuroquant"):
    """Verify all tracked core/robustness parents and write sorted CSV exports."""
    output_dir = _validate_output_location(db_path, out_dir)
    client = MlflowClient(tracking_uri=_read_only_tracking_uri(db_path))
    experiments = client.search_experiments(max_results=10000)
    experiment_ids = [
        item.experiment_id for item in experiments if item.name == experiment
    ]
    if len(experiment_ids) != 1:
        raise RuntimeError(
            f"expected one MLflow experiment named {experiment!r}, "
            f"found {len(experiment_ids)}"
        )

    parents = _parent_runs(client, experiment_ids[0])
    calendar, model_pos = load_calendar()
    weekly_tables = []
    trial_rows = []
    with tempfile.TemporaryDirectory(prefix="nuroquant-phase3-export-") as temp_dir:
        for parent in parents:
            weekly, trial = _export_parent(
                client, parent, calendar, model_pos, temp_dir
            )
            weekly_tables.append(weekly)
            trial_rows.append(trial)

    weekly_output = pd.concat(weekly_tables, ignore_index=True)
    weekly_output["date"] = pd.to_datetime(weekly_output["date"]).dt.strftime(
        "%Y-%m-%d"
    )
    weekly_output = weekly_output[WEEKLY_COLUMNS].sort_values(
        ["trial_id", "date"], kind="mergesort"
    )
    trials_output = pd.DataFrame(trial_rows, columns=TRIAL_COLUMNS).sort_values(
        "trial_id", kind="mergesort"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    weekly_output.to_csv(
        output_dir / "phase3_weekly_ic.csv",
        index=False,
        float_format="%.17g",
    )
    trials_output.to_csv(
        output_dir / "phase3_trials.csv",
        index=False,
        float_format="%.17g",
    )
    return weekly_output, trials_output


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export verified Phase 3 MLflow results to CSV"
    )
    parser.add_argument("--db", default="mlflow.db")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args(argv)
    export_results(db_path=args.db, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
