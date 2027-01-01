"""Draw the project's figures from saved results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

from emotion_detection.data import LABELS

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]
)
STYLE = {
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.axisbelow": True,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
}


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, metadata={"Software": None})
    plt.close(figure)


def _heatmap(
    axes: Axes, values: np.ndarray, columns: list[str], rows: list[str]
) -> None:
    axes.imshow(values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    axes.set_xticks(range(len(columns)), columns, rotation=40, ha="right")
    axes.set_yticks(range(len(rows)), rows)
    axes.tick_params(length=0)
    axes.spines[:].set_visible(False)
    for (row, column), value in np.ndenumerate(values):
        axes.text(
            column,
            row,
            f"{value:.0%}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if value > 0.45 else INK,
        )


def label_distribution(summary: dict[str, Any], path: Path) -> None:
    """Show how unevenly the training labels are distributed."""
    split = summary["splits"]["train"]
    items = sorted(split["labels"].items(), key=lambda item: item[1])
    names = [name for name, _ in items]
    shares = [count / split["utterances"] for _, count in items]
    figure, axes = plt.subplots(figsize=(7, 3.2))
    axes.barh(names, shares, height=0.6, color=BLUE)
    for index, share in enumerate(shares):
        axes.text(share + 0.005, index, f"{share:.1%}", va="center")
    axes.set_title("Share of training utterances by label")
    axes.set_xticks([])
    axes.spines["bottom"].set_visible(False)
    axes.tick_params(length=0)
    _save(figure, path)


def confusion_matrices(
    baseline: dict[str, Any], corrected: dict[str, Any], path: Path
) -> None:
    """Compare where each model sends the utterances of every true label."""
    figure, panels = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for axes, result, title in zip(
        panels, (baseline, corrected), ("Baseline", "Corrected"), strict=True
    ):
        counts = np.array(result["confusion_matrix"]["rows_actual"], dtype=float)
        _heatmap(
            axes, counts / counts.sum(1, keepdims=True), list(LABELS), list(LABELS)
        )
        axes.set_title(f"{title} (test split)")
        axes.set_xlabel("Predicted label")
    panels[0].set_ylabel("True label")
    figure.tight_layout()
    _save(figure, path)


def per_class_f1(
    baseline: dict[str, Any], corrected: dict[str, Any], path: Path
) -> None:
    """Compare F1 per label, ordered by how common the label is."""
    names = sorted(LABELS, key=lambda n: -baseline["per_class"][n]["support"])
    positions = np.arange(len(names))
    figure, axes = plt.subplots(figsize=(8.5, 3.6))
    for offset, result, colour, label in (
        (-0.19, baseline, BLUE, "Baseline"),
        (0.19, corrected, ORANGE, "Corrected"),
    ):
        scores = [result["per_class"][name]["f1"] for name in names]
        axes.bar(positions + offset, scores, width=0.35, color=colour, label=label)
        for x, score in zip(positions + offset, scores, strict=True):
            axes.text(x, score + 0.012, f"{score:.2f}", ha="center", fontsize=8)
    axes.set_xticks(
        positions, [f"{n}\n(n={baseline['per_class'][n]['support']:,})" for n in names]
    )
    axes.set_ylim(0, 0.9)
    axes.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.tick_params(length=0)
    axes.set_ylabel("F1 score")
    axes.set_title("F1 by label (test split)")
    axes.legend(frameon=False, ncols=2, loc="upper right")
    _save(figure, path)


def learning_curve(points: list[dict[str, float]], path: Path) -> None:
    """Show the baseline's gap between training and development accuracy."""
    rows = [point["rows"] for point in points]
    figure, axes = plt.subplots(figsize=(7, 3.4))
    for key, colour, label in (
        ("train_accuracy", BLUE, "Training"),
        ("dev_accuracy", ORANGE, "Development"),
    ):
        values = [point[key] for point in points]
        axes.plot(rows, values, color=colour, linewidth=2)
        axes.plot(rows[-1], values[-1], "o", color=colour, markersize=7)
        axes.annotate(
            f"{label} {values[-1]:.2f}",
            (rows[-1], values[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
        )
    axes.set_ylim(0, 1.05)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    axes.set_xlabel("Training utterances")
    axes.set_ylabel("Accuracy")
    axes.set_title("Baseline learning curve")
    axes.tick_params(length=0)
    _save(figure, path)


def cluster_sweep(rows: list[dict[str, float]], path: Path) -> None:
    """Show inertia, silhouette and label agreement for each cluster count."""
    figure, panels = plt.subplots(1, 3, figsize=(12, 3.2))
    for axes, key, title in zip(
        panels,
        ("inertia", "silhouette", "adjusted_rand_index"),
        ("Inertia", "Silhouette score", "Agreement with emotion labels (ARI)"),
        strict=True,
    ):
        shown = [row for row in rows if key in row]
        axes.plot(
            [row["k"] for row in shown],
            [row[key] for row in shown],
            color=BLUE,
            linewidth=2,
            marker="o",
            markersize=5,
        )
        axes.set_title(title)
        axes.set_xlabel("Number of clusters (k)")
        axes.set_xticks(range(2, 15, 2))
        axes.grid(axis="y", color=GRID, linewidth=0.8)
        axes.tick_params(length=0)
        if key != "inertia":
            axes.set_ylim(0, 0.2)
    panels[0].yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    figure.tight_layout()
    _save(figure, path)


def cluster_composition(clusters: list[dict[str, Any]], path: Path) -> None:
    """Show the emotion mix inside each original cluster."""
    values = np.array([[c["shares"][label] for label in LABELS] for c in clusters])
    names = [f"Cluster {c['cluster']} (n={c['rows']:,})" for c in clusters]
    figure, axes = plt.subplots(figsize=(8, 3.6))
    _heatmap(axes, values, list(LABELS), names)
    axes.set_title(
        "Emotion mix inside each of the 7 original clusters (training split)"
    )
    _save(figure, path)


def agreement_accuracy(slices: dict[str, dict[str, float]], path: Path) -> None:
    """Show accuracy by how strongly the human annotators agreed."""
    figure, axes = plt.subplots(figsize=(7, 2.6))
    names = list(slices)[::-1]
    values = [slices[name]["accuracy"] for name in names]
    axes.barh(names, values, height=0.55, color=ORANGE)
    for index, value in enumerate(values):
        axes.text(value + 0.01, index, f"{value:.2f}", va="center")
    axes.set_xticks([])
    axes.spines["bottom"].set_visible(False)
    axes.tick_params(length=0)
    axes.set_title("Corrected model: test accuracy by annotator agreement")
    _save(figure, path)


def draw_all(results_dir: Path, figures_dir: Path) -> list[Path]:
    """Redraw every figure from the JSON files in ``results_dir``."""

    def read(name: str) -> Any:
        return json.loads((results_dir / name).read_text(encoding="utf-8"))

    baseline = read("baseline/test.json")
    corrected = read("corrected/test.json")
    clustering = read("clustering.json")
    with plt.rc_context(STYLE):  # type: ignore[arg-type]
        label_distribution(
            read("data_summary.json"), figures_dir / "label_distribution.png"
        )
        confusion_matrices(baseline, corrected, figures_dir / "confusion_matrices.png")
        per_class_f1(baseline, corrected, figures_dir / "per_class_f1.png")
        learning_curve(
            read("baseline/learning_curve.json"), figures_dir / "learning_curve.png"
        )
        cluster_sweep(clustering["sweep"], figures_dir / "cluster_sweep.png")
        cluster_composition(
            clustering["original"]["stop_words_kept"]["composition"],
            figures_dir / "cluster_composition.png",
        )
        agreement_accuracy(
            corrected["slices"]["annotator_agreement"],
            figures_dir / "accuracy_by_agreement.png",
        )
    return sorted(figures_dir.glob("*.png"))
