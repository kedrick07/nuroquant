import mlflow
import pytest
import numpy as np
from datetime import datetime
from mlflow.tracking import MlflowClient
from models.cpcv import make_groups, make_combos
from models import tracking as tracking_module
from models.tracking import setup, parent_run, child_run, count_trials
from models.tracking import SEEDS, splits_sha256


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "git_info", lambda: ("a" * 40, False))
    setup(db_path=tmp_path / "t.db", artifact_dir=tmp_path / "art", experiment="t")
    return "t"


def run_one(model, tier, variant, family):
    with parent_run(model, tier, variant, family, splits_hash="abc123") as p:
        for i, combo in enumerate([(0, 1), (0, 2)]):
            with child_run(i, combo, n_train=870, n_test=299):
                mlflow.log_metrics({"dummy": float(i)})
    return p.info.run_id


@pytest.mark.parametrize("family,expected", [
    ("core", "true"), ("robustness", "true"),
    ("tuning", "false"), ("cost_grid", "false"), ("smoke", "false")])
def test_parent_tags(tracking, family, expected):
    pid = run_one("xgb", "F1", "base", family)
    tags = MlflowClient().get_run(pid).data.tags
    assert tags["trial_id"] == "xgb_F1_base"
    assert tags["trial_family"] == family
    assert tags["counts_toward_N"] == expected
    assert len(tags["git_commit"]) == 40
    assert tags["splits_sha256"] == "abc123"
    assert tags["seeds"] == "42,43,44"
    assert "data_sha_ohlcv_daily" in tags


def test_children_and_artifact(tracking):
    pid = run_one("ridge", "F0", "base", "core")
    client = MlflowClient()
    exp = mlflow.get_experiment_by_name(tracking)
    kids = client.search_runs(
        [exp.experiment_id], filter_string=f"tags.`mlflow.parentRunId` = '{pid}'")
    assert len(kids) == 2
    assert sorted(k.data.tags["test_groups"] for k in kids) == ["0-1", "0-2"]
    assert "phase2_snapshot.json" in [a.path for a in client.list_artifacts(pid)]


def test_parent_and_child_names_and_labels(tracking, monkeypatch):
    class FixedDatetime(datetime):
        calls = 0

        @classmethod
        def now(cls, tz=None):
            cls.calls += 1
            return cls(2026, 12, 10, 11, 45, tzinfo=tz)

    monkeypatch.setattr(tracking_module, "datetime", FixedDatetime)
    pid = run_one("xgb", "F1", "base", "core")
    client = MlflowClient()
    parent = client.get_run(pid)
    name = "xgb_F1_base_core_20261210-1145"
    assert FixedDatetime.calls == 1
    assert parent.info.run_name == name
    assert parent.data.tags["run_label"] == name
    assert parent.data.tags["trial_id"] == "xgb_F1_base"

    exp = mlflow.get_experiment_by_name(tracking)
    children = client.search_runs(
        [exp.experiment_id], filter_string=f"tags.`mlflow.parentRunId` = '{pid}'")
    assert len(children) == 2
    for child in children:
        expected = f"{name}_s{int(child.data.tags['split_idx']):02d}"
        assert child.info.run_name == expected
        assert child.data.tags["run_label"] == expected


@pytest.mark.parametrize("key", ["trial_id", "run_label", "mlflow.runName"])
def test_extra_tags_cannot_override_run_identity(tracking, key):
    with pytest.raises(ValueError, match="extra_tags cannot override"):
        with parent_run("xgb", "F1", "base", "core", splits_hash="abc123",
                        extra_tags={key: "wrong"}):
            pass


def test_child_requires_active_parent(tracking):
    with pytest.raises(RuntimeError, match="requires an active parent"):
        with child_run(0, (0, 1)):
            pass


def test_invalid_family_raises(tracking):
    with pytest.raises(ValueError):
        with parent_run("xgb", "F1", "base", "typo", splits_hash="abc"):
            pass


def test_dirty_tree_rejects_core_before_creating_run(tracking, monkeypatch):
    monkeypatch.setattr(tracking_module, "git_info", lambda: ("a" * 40, True))
    with pytest.raises(RuntimeError, match="clean git tree"):
        with parent_run("ridge", "F0", "main", "core", splits_hash="abc"):
            pass
    experiment = mlflow.get_experiment_by_name(tracking)
    assert not MlflowClient().search_runs([experiment.experiment_id])
    assert run_one("ridge", "F0", "dry", "smoke")


def test_count_trials_uses_distinct_trial_ids(tracking):
    run_one("xgb", "F1", "base", "core")
    run_one("xgb", "F1", "base", "core")
    run_one("ridge", "F0", "base", "robustness")
    run_one("xgb", "F1", "tune", "tuning")
    assert count_trials("t") == 2


def test_count_trials_missing_experiment_and_unfinished(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "git_info", lambda: ("a" * 40, False))
    setup(db_path=tmp_path / "empty.db", artifact_dir=tmp_path / "art", experiment="empty_exp")
    assert count_trials("nonexistent_exp") == 0
    try:
        with parent_run("xgb", "F0", "broken", "core", splits_hash="abc"):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert count_trials("empty_exp") == 0
    assert count_trials("empty_exp", finished_only=False) == 1
    
def test_seeds_are_fixed():
    assert SEEDS == (42, 43, 44)
    
def test_splits_hash_is_pinned():
    model_pos = np.arange(19, 1212)
    h = splits_sha256(model_pos, make_groups(model_pos), make_combos(), 1217)
    assert h == "b53636f3906a1f9136788a6e989b1d75d6d50aa46e095b6741f331a8089786e4"


def test_splits_hash_uses_selected_embargo():
    model_pos = np.arange(19, 1212)
    groups, combos = make_groups(model_pos), make_combos()

    default_hash = splits_sha256(model_pos, groups, combos, 1217)
    explicit_default_hash = splits_sha256(
        model_pos, groups, combos, 1217, embargo=20
    )
    long_embargo_hash = splits_sha256(
        model_pos, groups, combos, 1217, embargo=60
    )

    assert default_hash == explicit_default_hash
    assert long_embargo_hash == (
        "69eec147bb8d5fdd5010cf1c16d0197d0d2395948c43ff6e15adfa1e4c859420"
    )
    assert long_embargo_hash != default_hash