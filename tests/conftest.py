"""Shared fixtures. All sentences here were written for the tests."""

import json
from pathlib import Path

import pandas as pd
import pytest

from emotion_detection.preprocessing import missing_resources

VOTES = {"joy": "0500000", "anger": "0000500", "neutral": "5000000"}
SENTENCES = {
    "joy": ["What a wonderful happy day!", "I love this great news!"],
    "anger": ["I hate this awful mess!", "Stop shouting, I am furious!"],
    "neutral": ["The bus leaves at noon.", "The box is on the table."],
}


def _rows() -> list[list[dict[str, str]]]:
    return [
        [
            {
                "speaker": "Speaker A" if turn else "Speaker B",
                "utterance": f"{SENTENCES[label][turn]} {number}",
                "emotion": label,
                "annotation": VOTES[label],
            }
            for label in SENTENCES
            for turn in (0, 1)
        ]
        for number in ("one", "two", "three", "four", "five", "six")
    ]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    for split in ("train", "dev", "test"):
        (tmp_path / f"friends_{split}.json").write_text(json.dumps(_rows()))
    return tmp_path


@pytest.fixture
def frame(data_dir: Path) -> pd.DataFrame:
    from emotion_detection.data import load_split

    return load_split(data_dir, "train")


@pytest.fixture
def nltk_data() -> None:
    if missing_resources():
        pytest.skip("NLTK data missing: run 'emotion-detection setup'")
