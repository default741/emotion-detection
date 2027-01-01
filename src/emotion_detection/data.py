"""Load, validate and describe the EmotionLines *Friends* splits."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

SPLITS = ("train", "dev", "test")
LABELS = (
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "non-neutral",
    "sadness",
    "surprise",
)
ANNOTATION_ORDER = (
    "neutral",
    "joy",
    "sadness",
    "fear",
    "anger",
    "surprise",
    "disgust",
)
MAIN_CHARACTERS = frozenset({"Chandler", "Joey", "Monica", "Phoebe", "Rachel", "Ross"})
SHA256 = {
    "train": "0c679b3be5992f43998528a99c57a06dcef0da00819621828780e73142457f71",
    "dev": "3ec4fd13e5a7d68c291675e5c650f39b2b3e049862eebc465329195e71ea767f",
    "test": "1f2f335d1742aeb2682c1fd10b7688f2d78ffa043ea0e982a4266e89f76ba51a",
}
_FIELDS = {"speaker", "utterance", "emotion", "annotation"}


class DatasetError(RuntimeError):
    """Raised when the dataset is missing or not in the expected format."""


def split_path(data_dir: Path, split: str) -> Path:
    """Return the path of one split, rejecting unknown split names."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    return data_dir / f"friends_{split}.json"


def load_split(data_dir: Path, split: str) -> pd.DataFrame:
    """Load one split with a row per utterance.

    Args:
        data_dir: Folder holding ``friends_{train,dev,test}.json``.
        split: ``train``, ``dev`` or ``test``.

    Returns:
        A frame with the four original fields plus ``dialogue_id``.

    Raises:
        DatasetError: If the file is missing, malformed or has unknown labels.

    """
    path = split_path(data_dir, split)
    try:
        dialogues = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise DatasetError(
            f"{path} not found. The dataset is not distributed with this project; "
            "see 'Get the data' in README.md."
        ) from error
    except json.JSONDecodeError as error:
        raise DatasetError(f"{path} is not valid JSON: {error}") from error

    rows = [
        {**utterance, "dialogue_id": index}
        for index, dialogue in enumerate(dialogues)
        for utterance in dialogue
    ]
    frame = pd.DataFrame(rows)
    missing = _FIELDS - set(frame.columns)
    if missing:
        raise DatasetError(f"{path} lacks the fields {sorted(missing)}")
    unknown = set(frame["emotion"]) - set(LABELS)
    if unknown:
        raise DatasetError(f"{path} has unknown labels {sorted(unknown)}")
    return frame


def checksum_matches(data_dir: Path, split: str) -> bool:
    """Check whether a split is byte-identical to the one used for the results."""
    digest = hashlib.sha256(split_path(data_dir, split).read_bytes()).hexdigest()
    return digest == SHA256[split]


def normalise(text: str) -> str:
    """Lower-case text and drop punctuation so near-identical lines match."""
    return re.sub(r"\W+", " ", text.lower()).strip()


def label_from_annotation(annotation: str) -> str:
    """Derive the gold label from the five raw votes.

    Each digit counts the votes for one emotion. An emotion needs at least three of
    the five votes; otherwise the utterance is ``non-neutral``.
    """
    votes = [int(digit) for digit in annotation]
    top = max(votes)
    return ANNOTATION_ORDER[votes.index(top)] if top >= 3 else "non-neutral"


def describe(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Summarise size, balance, annotator agreement and train/test overlap."""
    train = frames["train"]
    train_text = train["utterance"].map(normalise)
    seen_text, seen_speakers = set(train_text), set(train["speaker"])
    labels_per_text = train.groupby(train_text)["emotion"].nunique()
    train_dialogues = set(
        train_text.groupby(train["dialogue_id"]).agg(tuple)  # one tuple per dialogue
    )

    summary: dict[str, Any] = {
        "train_repeated_rows": int(len(train_text) - len(seen_text)),
        "train_texts_with_conflicting_labels": int((labels_per_text > 1).sum()),
        "splits": {},
    }
    for split, frame in frames.items():
        text = frame["utterance"].map(normalise)
        counts = Counter(frame["emotion"])
        votes = frame["annotation"].map(lambda a: max(int(d) for d in a))
        entry: dict[str, Any] = {
            "dialogues": int(frame["dialogue_id"].nunique()),
            "utterances": len(frame),
            "speakers": int(frame["speaker"].nunique()),
            "main_character_share": float(
                frame["speaker"].isin(MAIN_CHARACTERS).mean()
            ),
            "labels": {label: counts[label] for label in LABELS},
            "majority_votes": {
                str(k): int(v) for k, v in sorted(Counter(votes).items())
            },
            "label_rule_mismatches": int(
                (
                    frame["annotation"].map(label_from_annotation) != frame["emotion"]
                ).sum()
            ),
        }
        if split != "train":
            seen = text.isin(seen_text)
            long = text.str.split().str.len() >= 5
            dialogues = text.groupby(frame["dialogue_id"]).agg(tuple)
            entry["overlap_with_train"] = {
                "text_rows": int(seen.sum()),
                "text_share": float(seen.mean()),
                "text_rows_5_or_more_words": int((seen & long).sum()),
                "speaker_share": float(frame["speaker"].isin(seen_speakers).mean()),
                "identical_dialogues": int(dialogues.isin(train_dialogues).sum()),
            }
        summary["splits"][split] = entry
    return summary
