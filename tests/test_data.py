import json

import pytest

from emotion_detection import data


def test_load_split_adds_dialogue_ids(frame):
    assert len(frame) == 36
    assert frame["dialogue_id"].nunique() == 6


def test_missing_file_explains_what_to_do(tmp_path):
    with pytest.raises(data.DatasetError, match="README"):
        data.load_split(tmp_path, "train")


def test_unknown_split_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown split"):
        data.load_split(tmp_path, "validation")


@pytest.mark.parametrize(
    "content",
    [
        "{broken",
        json.dumps([[{"speaker": "A", "utterance": "Hi"}]]),
        json.dumps(
            [[{"speaker": "A", "utterance": "", "emotion": "x", "annotation": "5"}]]
        ),
    ],
)
def test_malformed_files_are_rejected(tmp_path, content):
    (tmp_path / "friends_dev.json").write_text(content)
    with pytest.raises(data.DatasetError):
        data.load_split(tmp_path, "dev")


@pytest.mark.parametrize(
    ("annotation", "label"),
    [
        ("2003000", "fear"),
        ("0500000", "joy"),
        ("2011010", "non-neutral"),
        ("2200010", "non-neutral"),
    ],
)
def test_label_rule(annotation, label):
    assert data.label_from_annotation(annotation) == label


def test_describe_finds_overlap(data_dir):
    frames = {split: data.load_split(data_dir, split) for split in data.SPLITS}
    summary = data.describe(frames)
    overlap = summary["splits"]["test"]["overlap_with_train"]
    assert overlap["text_share"] == 1.0
    assert overlap["identical_dialogues"] == 6
    assert summary["splits"]["train"]["label_rule_mismatches"] == 0
