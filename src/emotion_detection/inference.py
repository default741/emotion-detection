"""Predict labels for new text with a saved model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import sklearn

from emotion_detection.preprocessing import preprocess_all
from emotion_detection.training import TrainedModel


class ModelError(RuntimeError):
    """Raised when a saved model cannot be used."""


@dataclass(frozen=True)
class Prediction:
    """One prediction.

    Attributes:
        text: The input.
        label: The predicted emotion label.
        known_tokens: How many tokens the model saw in training. With none, the
            prediction carries no information about the text.

    """

    text: str
    label: str
    known_tokens: int


def load_model(path: Path) -> TrainedModel:
    """Load a model saved by this project.

    Model files use pickle, which can run code when opened. Only load files you
    created yourself.

    Raises:
        ModelError: If the file is missing or needs another scikit-learn version.

    """
    if not path.exists():
        raise ModelError(f"{path} not found. Run 'emotion-detection train' first.")
    model = joblib.load(path)
    if not isinstance(model, TrainedModel):
        raise ModelError(f"{path} was not created by this project")
    if model.sklearn_version != sklearn.__version__:
        raise ModelError(
            f"{path} was trained with scikit-learn {model.sklearn_version}, but "
            f"{sklearn.__version__} is installed. Train it again."
        )
    return model


def predict(model: TrainedModel, texts: Sequence[str]) -> list[Prediction]:
    """Predict the label of each text.

    Raises:
        ValueError: If any text is blank.

    """
    if any(not text.strip() for text in texts):
        raise ValueError("Every text must contain at least one visible character")
    tokens = preprocess_all(texts, model.config.preprocessing)
    vocabulary = model.vectorizer.vocabulary_
    return [
        Prediction(text, str(label), sum(token in vocabulary for token in row))
        for text, row, label in zip(
            texts, tokens, model.predict_tokens(tokens), strict=True
        )
    ]
