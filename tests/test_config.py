from pathlib import Path

import pytest

from emotion_detection.config import ConfigError, load_experiment, load_tuning

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.mark.parametrize(
    "name", ["baseline.toml", "baseline_no_stop_words.toml", "corrected.toml"]
)
def test_shipped_experiments_load(name):
    assert load_experiment(CONFIGS / name).seed == 42


def test_shipped_tuning_grid_loads():
    assert load_tuning(CONFIGS / "tuning.toml").grid["rbf"]


@pytest.mark.parametrize(
    "text",
    [
        "not toml [",
        "seed = 1",
        'name = "x"\n[model]\nkernel = "magic"',
        'name = "x"\n[model]\nC = 0.0',
        'name = "x"\n[model]\nunknown = 1',
        'name = "x"\n[preprocessing]\nencoding_fix = "guess"',
    ],
)
def test_bad_files_are_rejected(tmp_path, text):
    path = tmp_path / "bad.toml"
    path.write_text(text)
    with pytest.raises(ConfigError):
        load_experiment(path)


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_experiment(tmp_path / "none.toml")
