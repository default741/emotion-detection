"""Typed experiment settings loaded from TOML files."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ENCODING_FIXES = ("apostrophe", "cp1252")
CLASS_WEIGHTS = ("raw_counts", "balanced", "none")
KERNELS = ("linear", "rbf", "poly", "sigmoid")


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or invalid."""


@dataclass(frozen=True)
class PreprocessingConfig:
    """Text-cleaning choices.

    Attributes:
        encoding_fix: ``apostrophe`` repairs only the stray 0x92 character, as the
            original notebook did. ``cp1252`` repairs every stray Windows-1252 byte.
        remove_stop_words: Whether to drop NLTK's English stop words.
        drop_empty: Whether to discard utterances left with no tokens. Discarding
            them changes which rows are scored, so the corrected setup keeps them.

    """

    encoding_fix: str = "cp1252"
    remove_stop_words: bool = False
    drop_empty: bool = False

    def __post_init__(self) -> None:
        """Reject unknown encoding options."""
        if self.encoding_fix not in ENCODING_FIXES:
            raise ConfigError(f"encoding_fix must be one of {ENCODING_FIXES}")


@dataclass(frozen=True)
class ModelConfig:
    """Support vector classifier settings.

    Attributes:
        kernel: scikit-learn kernel name.
        C: Regularisation strength (larger fits the training data more closely).
        class_weight: ``raw_counts`` reproduces the original notebook, ``balanced``
            weights classes inversely to frequency, ``none`` applies no weights.

    """

    kernel: str = "rbf"
    C: float = 1.0
    class_weight: str = "balanced"

    def __post_init__(self) -> None:
        """Reject settings that scikit-learn would not accept."""
        if self.kernel not in KERNELS:
            raise ConfigError(f"kernel must be one of {KERNELS}")
        if self.class_weight not in CLASS_WEIGHTS:
            raise ConfigError(f"class_weight must be one of {CLASS_WEIGHTS}")
        if self.C <= 0:
            raise ConfigError("C must be positive")


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything needed to train one classifier."""

    name: str
    preprocessing: PreprocessingConfig
    model: ModelConfig
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as plain data for logging."""
        return asdict(self)


@dataclass(frozen=True)
class TuningConfig:
    """Grid searched on the development split."""

    encoding_fix: str
    remove_stop_words: tuple[bool, ...]
    class_weight: tuple[str, ...]
    grid: dict[str, tuple[float, ...]]
    seed: int = 42


def _read(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"Configuration file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path} is not valid TOML: {error}") from error


def load_experiment(path: Path) -> ExperimentConfig:
    """Load a training configuration.

    Args:
        path: TOML file with ``name``, ``[preprocessing]`` and ``[model]``.

    Raises:
        ConfigError: If the file is missing or contains invalid settings.

    """
    raw = _read(path)
    try:
        return ExperimentConfig(
            name=raw["name"],
            seed=raw.get("seed", 42),
            preprocessing=PreprocessingConfig(**raw.get("preprocessing", {})),
            model=ModelConfig(**raw.get("model", {})),
        )
    except (KeyError, TypeError) as error:
        raise ConfigError(f"Invalid settings in {path}: {error}") from error


def load_tuning(path: Path) -> TuningConfig:
    """Load the hyperparameter grid."""
    raw = _read(path)
    try:
        return TuningConfig(
            encoding_fix=raw["encoding_fix"],
            remove_stop_words=tuple(raw["remove_stop_words"]),
            class_weight=tuple(raw["class_weight"]),
            grid={kernel: tuple(values) for kernel, values in raw["grid"].items()},
            seed=raw.get("seed", 42),
        )
    except (KeyError, TypeError, AttributeError) as error:
        raise ConfigError(f"Invalid settings in {path}: {error}") from error
