"""Score predictions and analyse errors."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from emotion_detection.data import LABELS, MAIN_CHARACTERS, normalise


def headline_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute the summary scores reported for every model."""
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, average="macro")),
        "weighted_f1": float(f1_score(actual, predicted, average="weighted")),
    }


def evaluate(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    """Compute headline scores, per-class scores and the confusion matrix.

    The baseline always predicts ``neutral``, the most common training label.
    """
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=LABELS, average=None, zero_division=0
    )
    return {
        "rows": len(actual),
        "metrics": headline_metrics(actual, predicted),
        "always_neutral": headline_metrics(actual, np.full(len(actual), "neutral")),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(LABELS)
        },
        "confusion_matrix": {
            "labels": list(LABELS),
            "rows_actual": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
        },
    }


def bootstrap_intervals(
    actual: np.ndarray,
    predicted: np.ndarray,
    dialogue_ids: np.ndarray,
    seed: int,
    samples: int = 2000,
    other: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """Estimate 95% intervals by resampling whole dialogues.

    Resampling dialogues rather than utterances respects the fact that lines in one
    conversation are related.

    Args:
        actual: Gold labels.
        predicted: Predictions to score.
        dialogue_ids: Dialogue of each row.
        seed: Random seed.
        samples: Number of bootstrap samples.
        other: If given, intervals describe ``predicted`` minus ``other``.

    """
    index = {label: i for i, label in enumerate(LABELS)}
    size = len(LABELS)
    gold = np.array([index[label] for label in actual])
    _, group = np.unique(dialogue_ids, return_inverse=True)
    groups = int(group.max()) + 1

    def tables(values: np.ndarray) -> np.ndarray:
        guess = np.array([index[label] for label in values])
        counts = np.zeros((groups, size, size))
        np.add.at(counts, (group, gold, guess), 1)
        return counts

    def scores(matrix: np.ndarray) -> np.ndarray:
        hits = np.diagonal(matrix, axis1=1, axis2=2)
        totals = matrix.sum(axis=1) + matrix.sum(axis=2)
        # A class absent from both gold and predictions scores zero.
        f1 = np.divide(2 * hits, totals, out=np.zeros_like(hits), where=totals > 0)
        return np.stack([hits.sum(1) / matrix.sum((1, 2)), f1.mean(1)], axis=1)

    draws = np.random.default_rng(seed).multinomial(
        groups, np.full(groups, 1 / groups), size=samples
    )
    result = scores(np.einsum("sg,gij->sij", draws, tables(predicted)))
    if other is not None:
        result -= scores(np.einsum("sg,gij->sij", draws, tables(other)))
    low, high = np.percentile(result, [2.5, 97.5], axis=0)
    return {
        "accuracy": [float(low[0]), float(high[0])],
        "macro_f1": [float(low[1]), float(high[1])],
    }


def error_slices(
    rows: pd.DataFrame, predicted: np.ndarray, train_frame: pd.DataFrame
) -> dict[str, dict[str, dict[str, float]]]:
    """Score subsets of the data to show where the model struggles."""
    actual = rows["emotion"].to_numpy()
    text = rows["utterance"].map(normalise)
    words = text.str.split().str.len()
    votes = rows["annotation"].map(lambda a: max(int(d) for d in a))
    seen = text.isin(set(train_frame["utterance"].map(normalise)))
    main = rows["speaker"].isin(MAIN_CHARACTERS)
    groups = {
        "annotator_agreement": {
            "no majority (1-2 votes)": votes <= 2,
            "3 of 5 votes": votes == 3,
            "4 of 5 votes": votes == 4,
            "5 of 5 votes": votes == 5,
        },
        "utterance_length": {
            "1-3 words": words <= 3,
            "4-8 words": words.between(4, 8),
            "9-15 words": words.between(9, 15),
            "16+ words": words >= 16,
        },
        "text_seen_in_training": {"seen": seen, "unseen": ~seen},
        "speaker": {"main characters": main, "other speakers": ~main},
    }
    report: dict[str, dict[str, dict[str, float]]] = {}
    for name, slices in groups.items():
        report[name] = {}
        for label, mask in slices.items():
            chosen = mask.to_numpy()
            if chosen.any():
                report[name][label] = {
                    "rows": int(chosen.sum()),
                    "accuracy": float((actual[chosen] == predicted[chosen]).mean()),
                    "neutral_share": float((actual[chosen] == "neutral").mean()),
                }
    return report
