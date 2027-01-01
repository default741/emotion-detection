"""Train, tune and cross-validate the SVM classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import SVC

from emotion_detection.config import (
    ExperimentConfig,
    ModelConfig,
    PreprocessingConfig,
    TuningConfig,
)
from emotion_detection.evaluation import headline_metrics
from emotion_detection.models import build_svc, build_vectorizer
from emotion_detection.preprocessing import preprocess_all


@dataclass
class TrainedModel:
    """A fitted classifier with everything needed to use it later."""

    config: ExperimentConfig
    vectorizer: TfidfVectorizer
    classifier: SVC
    sklearn_version: str = sklearn.__version__

    def predict_tokens(self, tokens: list[list[str]]) -> np.ndarray:
        """Predict labels for utterances that are already preprocessed."""
        return self.classifier.predict(self.vectorizer.transform(tokens))

    def save(self, path: Path) -> None:
        """Write the model to disk, creating the folder if needed."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)


def prepare(
    frame: pd.DataFrame, config: PreprocessingConfig
) -> tuple[list[list[str]], pd.DataFrame]:
    """Preprocess a split and return its tokens with the matching rows."""
    tokens = preprocess_all(frame["utterance"], config)
    if not config.drop_empty:
        return tokens, frame
    keep = [bool(item) for item in tokens]
    kept_tokens = [item for item in tokens if item]
    return kept_tokens, frame.loc[keep].reset_index(drop=True)


def train(frame: pd.DataFrame, config: ExperimentConfig) -> TrainedModel:
    """Fit the vectoriser and classifier on one split."""
    tokens, rows = prepare(frame, config.preprocessing)
    labels = rows["emotion"].to_numpy()
    vectorizer = build_vectorizer()
    features = vectorizer.fit_transform(tokens)
    classifier = build_svc(config.model, labels, config.seed).fit(features, labels)
    return TrainedModel(config, vectorizer, classifier)


def _score_candidate(
    train_x: csr_matrix,
    train_y: np.ndarray,
    dev_x: csr_matrix,
    dev_y: np.ndarray,
    model: ModelConfig,
    remove_stop_words: bool,
    seed: int,
) -> dict[str, Any]:
    classifier = build_svc(model, train_y, seed).fit(train_x, train_y)
    predicted = classifier.predict(dev_x)
    return {
        "remove_stop_words": remove_stop_words,
        "kernel": model.kernel,
        "C": model.C,
        "class_weight": model.class_weight,
        "dev_accuracy": float(accuracy_score(dev_y, predicted)),
        "dev_macro_f1": float(f1_score(dev_y, predicted, average="macro")),
    }


def tune(
    train_frame: pd.DataFrame, dev_frame: pd.DataFrame, config: TuningConfig, jobs: int
) -> list[dict[str, Any]]:
    """Score every grid candidate on the development split, best first.

    The test split is not an argument, so it cannot influence the choice.
    """
    tasks = []
    for remove in config.remove_stop_words:
        options = PreprocessingConfig(config.encoding_fix, remove, drop_empty=False)
        train_tokens, train_rows = prepare(train_frame, options)
        dev_tokens, dev_rows = prepare(dev_frame, options)
        vectorizer = build_vectorizer()
        train_x = vectorizer.fit_transform(train_tokens)
        dev_x = vectorizer.transform(dev_tokens)
        for kernel, strengths in config.grid.items():
            for strength in strengths:
                for weight in config.class_weight:
                    tasks.append(
                        delayed(_score_candidate)(
                            train_x,
                            train_rows["emotion"].to_numpy(),
                            dev_x,
                            dev_rows["emotion"].to_numpy(),
                            ModelConfig(kernel, strength, weight),
                            remove,
                            config.seed,
                        )
                    )
    results = Parallel(n_jobs=jobs)(tasks)
    return sorted(results, key=lambda row: row["dev_macro_f1"], reverse=True)


def _fit_and_score_fold(
    tokens: list[list[str]],
    labels: np.ndarray,
    config: ExperimentConfig,
    fit_index: np.ndarray,
    score_index: np.ndarray,
) -> dict[str, float]:
    vectorizer = build_vectorizer()
    features = vectorizer.fit_transform([tokens[i] for i in fit_index])
    classifier = build_svc(config.model, labels[fit_index], config.seed)
    classifier.fit(features, labels[fit_index])
    predicted = classifier.predict(
        vectorizer.transform([tokens[i] for i in score_index])
    )
    return headline_metrics(labels[score_index], predicted)


def cross_validate(
    frame: pd.DataFrame, config: ExperimentConfig, jobs: int, folds: int = 5
) -> dict[str, Any]:
    """Cross-validate without leakage between folds.

    TF-IDF is refitted inside each fold, and all utterances from one dialogue stay
    in the same fold.
    """
    tokens, rows = prepare(frame, config.preprocessing)
    labels = rows["emotion"].to_numpy()
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=config.seed)
    scores = Parallel(n_jobs=min(jobs, folds))(
        delayed(_fit_and_score_fold)(tokens, labels, config, fit, score)
        for fit, score in splitter.split(tokens, labels, rows["dialogue_id"])
    )
    table = pd.DataFrame(scores)
    return {
        "folds": folds,
        "mean": table.mean().to_dict(),
        "std": table.std(ddof=1).to_dict(),
    }


def _learning_point(
    train_x: csr_matrix,
    train_y: np.ndarray,
    dev_x: csr_matrix,
    dev_y: np.ndarray,
    config: ExperimentConfig,
    rows: int,
) -> dict[str, float]:
    # Class weights come from the full split, as in the original notebook.
    classifier = build_svc(config.model, train_y, config.seed)
    classifier.fit(train_x[:rows], train_y[:rows])
    return {
        "rows": rows,
        "train_accuracy": float(
            accuracy_score(train_y[:rows], classifier.predict(train_x[:rows]))
        ),
        "dev_accuracy": float(accuracy_score(dev_y, classifier.predict(dev_x))),
    }


def learning_curve(
    train_frame: pd.DataFrame,
    dev_frame: pd.DataFrame,
    config: ExperimentConfig,
    jobs: int,
    points: int = 20,
) -> list[dict[str, float]]:
    """Measure accuracy as the amount of training data grows."""
    train_tokens, train_rows = prepare(train_frame, config.preprocessing)
    dev_tokens, dev_rows = prepare(dev_frame, config.preprocessing)
    vectorizer = build_vectorizer()
    train_x = vectorizer.fit_transform(train_tokens)
    dev_x = vectorizer.transform(dev_tokens)
    sizes = [int(size * len(train_rows)) for size in np.linspace(0.1, 1.0, points)]
    return Parallel(n_jobs=jobs)(
        delayed(_learning_point)(
            train_x,
            train_rows["emotion"].to_numpy(),
            dev_x,
            dev_rows["emotion"].to_numpy(),
            config,
            rows,
        )
        for rows in sizes
    )


def _original_fold(
    features: csr_matrix,
    labels: np.ndarray,
    config: ExperimentConfig,
    fit_index: np.ndarray,
    score_index: np.ndarray,
) -> dict[str, float]:
    # Class weights come from the full split, as in the original notebook.
    classifier = build_svc(config.model, labels, config.seed)
    classifier.fit(features[fit_index], labels[fit_index])
    return {
        "train_accuracy": float(
            accuracy_score(labels[fit_index], classifier.predict(features[fit_index]))
        ),
        "accuracy": float(
            accuracy_score(
                labels[score_index], classifier.predict(features[score_index])
            )
        ),
    }


def cross_validate_original(
    frame: pd.DataFrame, config: ExperimentConfig, jobs: int
) -> dict[str, Any]:
    """Repeat the original notebook's cross-validation, including its leakage.

    TF-IDF is fitted on every row before splitting, and folds ignore dialogue
    boundaries. Use :func:`cross_validate` for a fair estimate.
    """
    tokens, rows = prepare(frame, config.preprocessing)
    labels = rows["emotion"].to_numpy()
    features = build_vectorizer().fit_transform(tokens)
    scores = Parallel(n_jobs=min(jobs, 5))(
        delayed(_original_fold)(features, labels, config, fit, score)
        for fit, score in StratifiedKFold(5).split(features, labels)
    )
    return {"folds": 5, "mean": pd.DataFrame(scores).mean().to_dict()}
