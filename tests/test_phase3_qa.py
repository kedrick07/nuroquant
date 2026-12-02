import pytest

from models.phase3_qa import CORE_TRIALS, phase3_status


def test_phase3_trial_matrix_is_existing_scope_only():
    assert CORE_TRIALS == {
        "ridge": {"F0", "F1"},
        "xgboost": {"F0", "F1", "F2"},
    }


def test_phase3_status_missing_experiment(tmp_path):
    status = phase3_status(
        db_path=tmp_path / "missing.db",
        experiment="missing_exp",
    )
    assert len(status) == 5
    assert all(values["present"] is False for values in status.values())
