import mlflow
import pytest

from models.phase3_qa import CORE_TRIALS, phase3_status
from models.tracking import setup


EXPECTED_HASH = "synthetic-splits-hash"


def _create_trial(db_path, model="xgboost", tier="F1", children=28,
                  parent_ic=0.25, child_ic=0.25, tags_override=None,
                  n_features=None):
    experiment = f"qa_{model}_{tier}"
    setup(
        db_path=db_path,
        artifact_dir=db_path.parent / "artifacts",
        experiment=experiment,
    )
    tags = {
        "trial_id": f"{model}_{tier}_main",
        "trial_family": "core",
        "model": model,
        "tier": tier,
        "variant": "main",
        "counts_toward_N": "true",
        "git_dirty": "false",
        "splits_sha256": EXPECTED_HASH,
        "seeds": "" if model == "ridge" else "42,43,44",
    }
    tags.update(tags_override or {})
    with mlflow.start_run(run_name=tags["trial_id"]) as parent:
        mlflow.set_tags(tags)
        mlflow.log_param(
            "n_features",
            n_features if n_features is not None else {"F0": 12, "F1": 18, "F2": 36}[tier],
        )
        mlflow.log_metric("mean_split_weekly_ic", parent_ic)
        for _ in range(children):
            with mlflow.start_run(nested=True):
                mlflow.log_metric("mean_weekly_ic", child_ic)
    return experiment


def test_phase3_trial_matrix_includes_expected_core_families():
    assert CORE_TRIALS == {
        "ridge": {"F0", "F1"},
        "xgboost": {"F0", "F1", "F2"},
        "random_forest": {"F0", "F1"},
        "lstm": {"F0", "F1"},
    }


def test_phase3_status_checks_trial_without_writing_database(tmp_path):
    db_path = tmp_path / "synthetic.db"
    experiment = _create_trial(db_path)
    before = db_path.read_bytes()

    status = phase3_status(
        db_path=db_path,
        experiment=experiment,
        trial="xgboost_F1_main",
        splits_hash=EXPECTED_HASH,
    )

    assert status["xgboost_F1_main"]["checks"] == {
        "one_parent": True,
        "parent_finished": True,
        "exactly_28_children": True,
        "28_children_finished": True,
        "counts_toward_N": True,
        "git_dirty_false": True,
        "splits_sha256": True,
        "seeds": True,
        "n_features": True,
        "mean_weekly_ic": True,
    }
    assert db_path.read_bytes() == before


def test_phase3_status_flags_bad_metadata_child_count_and_metric(tmp_path):
    db_path = tmp_path / "invalid.db"
    experiment = _create_trial(
        db_path,
        model="random_forest",
        tier="F0",
        children=27,
        parent_ic=0.5,
        child_ic=0.25,
        tags_override={
            "counts_toward_N": "false",
            "git_dirty": "true",
            "splits_sha256": "wrong-hash",
            "seeds": "42",
        },
        n_features=18,
    )

    checks = phase3_status(
        db_path=db_path,
        experiment=experiment,
        trial="random_forest_F0_main",
        splits_hash=EXPECTED_HASH,
    )["random_forest_F0_main"]["checks"]

    assert checks["one_parent"]
    assert checks["parent_finished"]
    assert not checks["exactly_28_children"]
    assert not checks["28_children_finished"]
    assert not checks["counts_toward_N"]
    assert not checks["git_dirty_false"]
    assert not checks["splits_sha256"]
    assert not checks["seeds"]
    assert not checks["n_features"]
    assert not checks["mean_weekly_ic"]


def test_missing_database_is_not_created_and_all_expected_trials_fail(tmp_path):
    db_path = tmp_path / "does-not-exist.db"
    status = phase3_status(db_path=db_path, splits_hash=EXPECTED_HASH)

    assert len(status) == 9
    assert all(not any(value["checks"].values()) for value in status.values())
    assert not db_path.exists()


def test_ridge_requires_an_empty_seeds_tag(tmp_path):
    db_path = tmp_path / "ridge.db"
    experiment = _create_trial(db_path, model="ridge", tier="F0")

    checks = phase3_status(
        db_path=db_path,
        experiment=experiment,
        trial="ridge_F0_main",
        splits_hash=EXPECTED_HASH,
    )["ridge_F0_main"]["checks"]

    assert checks["seeds"]


def test_unknown_trial_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown core trial_id"):
        phase3_status(
            db_path=tmp_path / "synthetic.db",
            trial="not_a_trial",
            splits_hash=EXPECTED_HASH,
        )
