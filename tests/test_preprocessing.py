import pytest

from emotion_detection.config import PreprocessingConfig
from emotion_detection.preprocessing import preprocess, repair_encoding


def test_apostrophe_mode_repairs_only_0x92():
    assert repair_encoding("it\x92s \x85", "apostrophe") == "it's \x85"


def test_cp1252_mode_repairs_all_punctuation():
    text = "\x91it\x92s\x92 \x93ok\x94 \x97 \x85"
    assert repair_encoding(text, "cp1252") == "'it's' \"ok\" — …"


@pytest.mark.usefixtures("nltk_data")
def test_contractions_and_lemmas():
    tokens = preprocess("She\x92s running; the dogs didn't.", PreprocessingConfig())
    assert tokens == ["she", "be", "run", ";", "the", "dog", "do", "not", "."]


@pytest.mark.usefixtures("nltk_data")
def test_stop_word_removal_can_empty_an_utterance():
    assert preprocess("You and me", PreprocessingConfig(remove_stop_words=True)) == []
