import os
import subprocess
import sys

from emotion_detection.cli import main


def test_missing_data_gives_exit_code_1(tmp_path, caplog):
    assert main(["--data-dir", str(tmp_path), "check-data"]) == 1
    assert "not found" in caplog.text


def test_invalid_jobs_gives_exit_code_2():
    assert main(["--jobs", "0", "setup"]) == 2


def test_missing_model_is_reported(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    assert main(["predict", "Hello there"]) == 1
    assert "train" in caplog.text


def test_cli_starts_without_nltk_data(tmp_path):
    """The setup command must run on a machine that has no NLTK data yet."""
    code = (
        "import nltk; nltk.data.path[:] = []\n"
        "from emotion_detection.cli import main\n"
        "from emotion_detection.preprocessing import missing_resources\n"
        "assert len(missing_resources()) == 4\n"
        "main(['--help'])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "NLTK_DATA": str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr
