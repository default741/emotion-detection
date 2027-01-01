"""Turn raw utterances into lists of lemmas."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

import contractions
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from emotion_detection.config import PreprocessingConfig

NLTK_RESOURCES = {
    "punkt_tab": "tokenizers/punkt_tab",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
}
# First letter of a Penn Treebank tag -> WordNet tag. Literal values avoid loading
# WordNet on import, which would fail before its data has been downloaded.
_WORDNET_TAGS = {"J": "a", "V": "v", "N": "n", "R": "r"}
# Bytes 0x80-0x9F are control characters in Latin-1 but punctuation in Windows-1252.
_CP1252 = {
    code: bytes([code]).decode("cp1252")
    for code in range(0x80, 0xA0)
    if code not in {0x81, 0x8D, 0x8F, 0x90, 0x9D}
}
_STRAIGHT_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


class ResourceError(RuntimeError):
    """Raised when a required NLTK resource is not installed."""


def missing_resources() -> list[str]:
    """Return the names of NLTK resources that still need downloading."""
    missing = []
    for name, path in NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            try:  # Corpora may be left zipped by the downloader.
                nltk.data.find(f"{path}.zip")
            except LookupError:
                missing.append(name)
    return missing


def download_resources() -> None:
    """Download every NLTK resource the pipeline needs."""
    for name in missing_resources():
        if not nltk.download(name, quiet=True):
            raise ResourceError(f"Could not download the NLTK resource {name!r}")


def repair_encoding(text: str, mode: str) -> str:
    """Repair Windows-1252 punctuation that was read as control characters.

    Args:
        text: Raw utterance.
        mode: ``apostrophe`` fixes only 0x92. ``cp1252`` fixes every such character
            and straightens curly quotes so that contractions expand.

    """
    if mode == "apostrophe":
        return text.replace("\x92", "'")
    return text.translate(_CP1252).translate(_STRAIGHT_QUOTES)


@lru_cache(maxsize=1)
def _stop_words() -> frozenset[str]:
    return frozenset(stopwords.words("english"))


@lru_cache(maxsize=1)
def _lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


def lemmatise(tokens: list[str]) -> list[str]:
    """Reduce tokens to dictionary form, guided by their part of speech."""
    lemmas = []
    for word, tag in nltk.pos_tag(tokens):
        wordnet_tag = _WORDNET_TAGS.get(tag[0])
        lemmas.append(
            _lemmatizer().lemmatize(word, wordnet_tag) if wordnet_tag else word
        )
    return lemmas


def preprocess(text: str, config: PreprocessingConfig) -> list[str]:
    """Clean, tokenise and lemmatise one utterance.

    The order matches the original notebook: repair encoding, lower-case, expand
    contractions, tokenise, optionally remove stop words, then lemmatise.
    """
    cleaned = contractions.fix(repair_encoding(text, config.encoding_fix).lower())
    tokens = word_tokenize(cleaned)
    if config.remove_stop_words:
        tokens = [token for token in tokens if token not in _stop_words()]
    return lemmatise(tokens) if tokens else []


def preprocess_all(
    texts: Iterable[str], config: PreprocessingConfig
) -> list[list[str]]:
    """Preprocess many utterances.

    Raises:
        ResourceError: If NLTK data has not been downloaded.

    """
    missing = missing_resources()
    if missing:
        raise ResourceError(
            f"Missing NLTK data: {', '.join(missing)}. "
            "Run 'emotion-detection setup' first."
        )
    return [preprocess(text, config) for text in texts]
