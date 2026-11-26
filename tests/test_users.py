import pandas as pd

from owcc import users
from owcc.download import ROOT


def test_every_requirement_names_a_known_check():
    table = pd.read_csv(ROOT / "config" / "user_requirements.csv", dtype=str)
    assert set(table["check"]) <= set(users.CHECKS)
    assert table["id"].is_unique
    assert set(table["priority"]) <= {"must", "should", "could"}


def test_missing_results_are_reported_as_not_met(monkeypatch, tmp_path):
    monkeypatch.setattr(users, "OUTPUTS", tmp_path)
    status, evidence, action = users.check_indicators("4")
    assert status == "not met" and "missing" in evidence and "service" in action
