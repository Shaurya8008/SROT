import pandas as pd

from src.action.actions import action_for, confidence_ok
from src.models.cv import leave_one_group_out, summarize_cv


def test_confidence_gate():
    assert confidence_ok(90, 110, 100) is True
    assert confidence_ok(78, 124, 100) is False  # wide range


def test_action_low_confidence():
    row = {"dominant": "Traffic", "Traffic": 0.6, "lo": 70, "hi": 130, "pm25": 100}
    out = action_for(row)
    assert "Low confidence" in out


def test_action_dominant():
    row = {"dominant": "Dust", "Dust": 0.6, "lo": 95, "hi": 105, "pm25": 100}
    assert "Dust" in action_for(row)


def test_leave_one_group_out():
    df = pd.DataFrame({"g": ["a", "a", "b", "b"], "v": [1, 2, 3, 4]})
    folds = list(leave_one_group_out(df, "g"))
    assert len(folds) == 2
    for tr, te, g in folds:
        assert len(te) == 2 and len(tr) == 2


def test_summarize_cv():
    f = pd.DataFrame({"group": ["a", "b"], "rmse": [1.0, 2.0]})
    s = summarize_cv(f)
    assert abs(s["rmse_mean"] - 1.5) < 1e-9
