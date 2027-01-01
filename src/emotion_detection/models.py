"""Build the vectoriser, classifier and clustering models."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

from emotion_detection.config import ModelConfig


def identity(tokens: list[str]) -> list[str]:
    """Return tokens unchanged, because text is tokenised before vectorising."""
    return tokens


def build_vectorizer() -> TfidfVectorizer:
    """Create a TF-IDF vectoriser that accepts ready-made token lists."""
    return TfidfVectorizer(tokenizer=identity, lowercase=False, token_pattern=None)


def class_weights(labels: Iterable[str], scheme: str) -> dict[str, float] | str | None:
    """Translate a weighting scheme into scikit-learn's ``class_weight`` value.

    ``raw_counts`` uses each class's frequency as its weight. That favours common
    classes, the opposite of balancing. It is kept only to reproduce the original
    notebook.
    """
    if scheme == "raw_counts":
        return {label: float(count) for label, count in Counter(labels).items()}
    return "balanced" if scheme == "balanced" else None


def build_svc(config: ModelConfig, labels: Iterable[str], seed: int) -> SVC:
    """Create an untrained support vector classifier."""
    return SVC(
        kernel=config.kernel,
        C=config.C,
        class_weight=class_weights(labels, config.class_weight),
        random_state=seed,
        cache_size=500,
    )


def build_kmeans(clusters: int, seed: int, restarts: int) -> KMeans:
    """Create a K-Means model with an explicit number of restarts.

    scikit-learn 1.4 changed the default from ten restarts to one, so the value is
    always passed in.
    """
    return KMeans(n_clusters=clusters, random_state=seed, n_init=restarts)
