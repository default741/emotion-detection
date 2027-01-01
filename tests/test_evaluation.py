import numpy as np
import pytest

from emotion_detection.data import LABELS
from emotion_detection.evaluation import bootstrap_intervals, error_slices, evaluate


def test_evaluate_matches_hand_calculation():
    actual = np.array(["joy", "joy", "neutral", "neutral"])
    predicted = np.array(["joy", "neutral", "neutral", "neutral"])
    report = evaluate(actual, predicted)
    assert report["metrics"]["accuracy"] == 0.75
    assert report["always_neutral"]["accuracy"] == 0.5
    assert report["per_class"]["joy"]["recall"] == 0.5
    assert report["per_class"]["neutral"]["precision"] == pytest.approx(2 / 3)
    assert np.sum(report["confusion_matrix"]["rows_actual"]) == 4


def test_bootstrap_brackets_the_score_and_is_repeatable():
    rng = np.random.default_rng(0)
    actual = rng.choice(LABELS, 800)
    predicted = np.where(rng.random(800) < 0.6, actual, rng.choice(LABELS, 800))
    groups = np.repeat(np.arange(80), 10)
    first = bootstrap_intervals(actual, predicted, groups, 42)
    low, high = first["accuracy"]
    assert low < (actual == predicted).mean() < high
    assert first == bootstrap_intervals(actual, predicted, groups, 42)


def test_bootstrap_difference_of_identical_models_is_zero():
    labels = np.array(list(LABELS) * 3)
    groups = np.repeat([0, 1, 2], len(LABELS))
    result = bootstrap_intervals(labels, labels, groups, 42, other=labels)
    assert result == {"accuracy": [0.0, 0.0], "macro_f1": [0.0, 0.0]}


def test_error_slices_cover_every_row(frame):
    report = error_slices(frame, frame["emotion"].to_numpy(), frame)
    for group in report.values():
        assert sum(item["rows"] for item in group.values()) == len(frame)
        assert all(item["accuracy"] == 1.0 for item in group.values())
