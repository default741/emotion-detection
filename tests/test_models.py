import numpy as np
import pytest
from scipy.sparse import csr_matrix

from emotion_detection import clustering, inference, training
from emotion_detection.config import (
    ExperimentConfig,
    ModelConfig,
    PreprocessingConfig,
    TuningConfig,
)
from emotion_detection.models import class_weights

pytestmark = pytest.mark.usefixtures("nltk_data")
CONFIG = ExperimentConfig("t", PreprocessingConfig(), ModelConfig())


def test_class_weight_schemes():
    labels = ["a", "a", "a", "b"]
    assert class_weights(labels, "raw_counts") == {"a": 3.0, "b": 1.0}
    assert class_weights(labels, "balanced") == "balanced"
    assert class_weights(labels, "none") is None


def test_training_is_deterministic(frame):
    tokens, _ = training.prepare(frame, CONFIG.preprocessing)
    first = training.train(frame, CONFIG).predict_tokens(tokens)
    second = training.train(frame, CONFIG).predict_tokens(tokens)
    assert (first == second).all()
    assert (first == frame["emotion"]).mean() > 0.9


def test_save_load_predict(frame, tmp_path):
    path = tmp_path / "models" / "t.joblib"
    training.train(frame, CONFIG).save(path)
    model = inference.load_model(path)
    happy, odd = inference.predict(model, ["I love this wonderful day!", "zzqx"])
    assert happy.label == "joy" and happy.known_tokens > 0
    assert odd.known_tokens == 0
    with pytest.raises(ValueError, match="visible"):
        inference.predict(model, ["  "])


def test_model_from_other_version_is_rejected(frame, tmp_path):
    model = training.train(frame, CONFIG)
    model.sklearn_version = "0.0"
    model.save(tmp_path / "old.joblib")
    with pytest.raises(inference.ModelError, match="Train it again"):
        inference.load_model(tmp_path / "old.joblib")
    with pytest.raises(inference.ModelError, match="not found"):
        inference.load_model(tmp_path / "none.joblib")


def test_drop_empty_keeps_rows_aligned(frame):
    frame = frame.copy()
    frame.loc[0, "utterance"] = "You and me"
    options = PreprocessingConfig(remove_stop_words=True, drop_empty=True)
    tokens, rows = training.prepare(frame, options)
    assert len(tokens) == len(rows) == len(frame) - 1


def test_tune_sorts_by_macro_f1(frame):
    grid = TuningConfig("cp1252", (False,), ("none", "balanced"), {"rbf": (0.01, 1.0)})
    rows = training.tune(frame, frame, grid, jobs=1)
    scores = [row["dev_macro_f1"] for row in rows]
    assert len(rows) == 4 and scores == sorted(scores, reverse=True)


def test_cross_validation_keeps_dialogues_together(frame, monkeypatch):
    seen = []

    def record(tokens, labels, config, fit, score):
        seen.append((fit, score))
        return {"accuracy": 1.0}

    monkeypatch.setattr(training, "_fit_and_score_fold", record)
    training.cross_validate(frame, CONFIG, jobs=1, folds=3)
    groups = frame["dialogue_id"].to_numpy()
    assert all(not set(groups[fit]) & set(groups[score]) for fit, score in seen)


def test_clustering_outputs(frame):
    tokens, _ = training.prepare(frame, CONFIG.preprocessing)
    features = training.build_vectorizer().fit_transform(tokens)
    labels = frame["emotion"].to_numpy()
    points, assigned, centres, kept = clustering.project_and_cluster(features, 3, 42, 1)
    assert points.shape == (36, 2) and centres.shape == (3, 2) and 0 < kept <= 1
    assert sum(c["rows"] for c in clustering.composition(labels, assigned)) == 36
    sweep = clustering.sweep(features, labels, 42, 2, 1, 3, silhouette_rows=30)
    assert [row["k"] for row in sweep] == [1, 2, 3]
    assert np.diff([row["inertia"] for row in sweep]).max() < 0


def test_top_terms_rank_by_mean_weight():
    features = csr_matrix([[0.9, 0.1], [0.7, 0.2], [0.0, 1.0]])
    terms = clustering.top_terms(features, np.array([0, 0, 1]), np.array(["a", "b"]), 1)
    assert terms == [["a"], ["b"]]
