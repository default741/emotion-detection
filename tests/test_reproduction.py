"""Check the published baseline against the real dataset, when it is available."""

import json
from pathlib import Path

import pytest

from emotion_detection import data, training
from emotion_detection.config import load_experiment
from emotion_detection.evaluation import headline_metrics

ROOT = Path(__file__).parents[1]
DATA = ROOT / "data/raw/EmotionLines/Friends"

pytestmark = [
    pytest.mark.dataset,
    pytest.mark.skipif(not DATA.exists(), reason="EmotionLines is not installed"),
]


def test_dataset_is_the_published_version():
    assert all(data.checksum_matches(DATA, split) for split in data.SPLITS)


@pytest.mark.usefixtures("nltk_data")
@pytest.mark.parametrize("name", ["baseline", "corrected"])
def test_dev_scores_match_saved_results(name):
    config = load_experiment(ROOT / f"configs/{name}.toml")
    model = training.train(data.load_split(DATA, "train"), config)
    tokens, rows = training.prepare(data.load_split(DATA, "dev"), config.preprocessing)
    scores = headline_metrics(rows["emotion"].to_numpy(), model.predict_tokens(tokens))
    saved = json.loads((ROOT / f"results/{name}/dev.json").read_text())["metrics"]
    assert scores == pytest.approx(saved, abs=1e-3)
