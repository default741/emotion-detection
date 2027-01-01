"""Command-line interface for the whole pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from emotion_detection import clustering, data, evaluation, inference, training
from emotion_detection.config import (
    ConfigError,
    ExperimentConfig,
    PreprocessingConfig,
    load_experiment,
    load_tuning,
)
from emotion_detection.models import build_vectorizer
from emotion_detection.preprocessing import ResourceError, download_resources

log = logging.getLogger("emotion_detection")

DATA = Path("data/raw/EmotionLines/Friends")
RESULTS, MODELS, FIGURES = Path("results"), Path("models"), Path("docs/figures")
CONFIGS = Path("configs")
SEED = 42


def _write(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    log.info("Wrote %s", path)


def _model_path(name: str) -> Path:
    return MODELS / f"{name}.joblib"


def cmd_setup(_: argparse.Namespace) -> None:
    """Download the NLTK resources."""
    download_resources()
    log.info("NLTK resources are ready")


def cmd_check_data(args: argparse.Namespace) -> None:
    """Validate the dataset and save summary statistics."""
    frames = {split: data.load_split(args.data_dir, split) for split in data.SPLITS}
    for split in data.SPLITS:
        if data.checksum_matches(args.data_dir, split):
            log.info("%s: %d utterances, checksum OK", split, len(frames[split]))
        else:
            log.warning("%s differs from the published results' data", split)
    _write(RESULTS / "data_summary.json", data.describe(frames))


def cmd_tune(args: argparse.Namespace) -> None:
    """Search the grid on the development split."""
    rows = training.tune(
        data.load_split(args.data_dir, "train"),
        data.load_split(args.data_dir, "dev"),
        load_tuning(args.config),
        args.jobs,
    )
    _write(args.output, rows)
    log.info("Best candidate: %s", rows[0])


def cmd_train(args: argparse.Namespace) -> None:
    """Train one configuration and save the model."""
    config = load_experiment(args.config)
    model = training.train(data.load_split(args.data_dir, "train"), config)
    model.save(_model_path(config.name))
    log.info("Saved %s", _model_path(config.name))


def _load_for(config: ExperimentConfig) -> training.TrainedModel:
    model = inference.load_model(_model_path(config.name))
    if model.config != config:
        raise inference.ModelError(
            f"{_model_path(config.name)} was trained with other settings. Train again."
        )
    return model


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Score a trained model on one split."""
    config = load_experiment(args.config)
    model = _load_for(config)
    frame = data.load_split(args.data_dir, args.split)
    tokens, rows = training.prepare(frame, config.preprocessing)
    actual = rows["emotion"].to_numpy()
    predicted = model.predict_tokens(tokens)
    report: dict[str, Any] = {
        "config": config.to_dict(),
        "split": args.split,
        **evaluation.evaluate(actual, predicted),
    }
    if args.split != "train":
        dialogues = rows["dialogue_id"].to_numpy()
        report["intervals_95"] = evaluation.bootstrap_intervals(
            actual, predicted, dialogues, config.seed
        )
        train_frame = data.load_split(args.data_dir, "train")
        report["slices"] = evaluation.error_slices(rows, predicted, train_frame)
        if args.compare:
            other_config = load_experiment(args.compare)
            other_tokens, other_rows = training.prepare(
                frame, other_config.preprocessing
            )
            if len(other_rows) != len(rows):
                raise ConfigError("Compared models must score the same rows")
            report["difference_from"] = {
                "name": other_config.name,
                "intervals_95": evaluation.bootstrap_intervals(
                    actual,
                    predicted,
                    dialogues,
                    config.seed,
                    other=_load_for(other_config).predict_tokens(other_tokens),
                ),
            }
    _write(RESULTS / config.name / f"{args.split}.json", report)
    log.info("%s %s: %s", config.name, args.split, report["metrics"])


def cmd_cross_validate(args: argparse.Namespace) -> None:
    """Cross-validate one configuration on the training split."""
    config = load_experiment(args.config)
    frame = data.load_split(args.data_dir, "train")
    if args.original_protocol:
        report = training.cross_validate_original(frame, config, args.jobs)
        name = "cross_validation_original_protocol.json"
    else:
        report = training.cross_validate(frame, config, args.jobs)
        name = "cross_validation.json"
    _write(RESULTS / config.name / name, report)
    log.info("%s: %s", config.name, report["mean"])


def cmd_learning_curve(args: argparse.Namespace) -> None:
    """Measure accuracy against the number of training utterances."""
    config = load_experiment(args.config)
    points = training.learning_curve(
        data.load_split(args.data_dir, "train"),
        data.load_split(args.data_dir, "dev"),
        config,
        args.jobs,
    )
    _write(RESULTS / config.name / "learning_curve.json", points)


def cmd_cluster(args: argparse.Namespace) -> None:
    """Repeat the original clustering and compare clusters with the labels."""
    frame = data.load_split(args.data_dir, "train")
    report: dict[str, Any] = {"original": {}}
    for name, remove, clusters in (
        ("stop_words_kept", False, 7),
        ("stop_words_removed", True, 10),
    ):
        options = PreprocessingConfig("apostrophe", remove, drop_empty=True)
        tokens, rows = training.prepare(frame, options)
        labels = rows["emotion"].to_numpy()
        vectorizer = build_vectorizer()
        features = vectorizer.fit_transform(tokens)
        _, assigned, _, kept = clustering.project_and_cluster(
            features, clusters, SEED, restarts=1
        )
        report["original"][name] = {
            "k": clusters,
            "variance_kept_by_2d_projection": kept,
            "agreement": clustering.agreement(labels, assigned),
            "composition": clustering.composition(labels, assigned),
            "top_terms": clustering.top_terms(
                features, assigned, vectorizer.get_feature_names_out()
            ),
            "elbow": clustering.sweep(features, labels, SEED, 1, args.jobs),
        }
    tokens, rows = training.prepare(frame, PreprocessingConfig())
    report["sweep"] = clustering.sweep(
        build_vectorizer().fit_transform(tokens),
        rows["emotion"].to_numpy(),
        SEED,
        restarts=10,
        jobs=args.jobs,
        silhouette_rows=3000,
    )
    _write(RESULTS / "clustering.json", report)


def cmd_predict(args: argparse.Namespace) -> None:
    """Predict labels for text given on the command line."""
    model = inference.load_model(_model_path(args.model))
    for item in inference.predict(model, args.text):
        note = "" if item.known_tokens else "  (no known words: not meaningful)"
        print(f"{item.label:<12} {item.text}{note}")


def cmd_figures(_: argparse.Namespace) -> None:
    """Redraw all figures from saved results."""
    from emotion_detection import plots

    for path in plots.draw_all(RESULTS, FIGURES):
        log.info("Drew %s", path)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(prog="emotion-detection", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA, help="dataset folder")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler: Any) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=handler.__doc__.splitlines()[0])
        command.set_defaults(handler=handler)
        return command

    corrected = CONFIGS / "corrected.toml"
    add("setup", cmd_setup)
    add("check-data", cmd_check_data)
    tune = add("tune", cmd_tune)
    tune.add_argument("--config", type=Path, default=CONFIGS / "tuning.toml")
    tune.add_argument("--output", type=Path, default=RESULTS / "tuning.json")
    add("train", cmd_train).add_argument("--config", type=Path, default=corrected)
    evaluate = add("evaluate", cmd_evaluate)
    evaluate.add_argument("--config", type=Path, default=corrected)
    evaluate.add_argument("--split", choices=data.SPLITS, default="dev")
    evaluate.add_argument("--compare", type=Path, help="config of a second model")
    validate = add("cross-validate", cmd_cross_validate)
    validate.add_argument("--config", type=Path, default=corrected)
    validate.add_argument(
        "--original-protocol",
        action="store_true",
        help="repeat the original notebook's leaky protocol",
    )
    add("learning-curve", cmd_learning_curve).add_argument(
        "--config", type=Path, default=CONFIGS / "baseline.toml"
    )
    add("cluster", cmd_cluster)
    predict = add("predict", cmd_predict)
    predict.add_argument("text", nargs="+", help="one or more quoted sentences")
    predict.add_argument("--model", default="corrected", help="saved model name")
    add("figures", cmd_figures)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command and return a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    if args.jobs < 1:
        log.error("--jobs must be at least 1")
        return 2
    try:
        args.handler(args)
    except (
        ConfigError,
        data.DatasetError,
        inference.ModelError,
        ResourceError,
        ValueError,
        FileNotFoundError,
    ) as error:
        log.error("Error: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
