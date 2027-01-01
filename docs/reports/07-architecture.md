# 7. Architecture

## Pipeline

```mermaid
flowchart LR
    A[EmotionLines JSON] --> B[data.py<br>load and validate]
    B --> C[preprocessing.py<br>clean, tokenise, lemmatise]
    C --> D[models.py<br>TF-IDF]
    D --> E[training.py<br>SVM]
    D --> F[clustering.py<br>K-Means]
    E --> G[evaluation.py<br>scores and error slices]
    E --> H[inference.py<br>predict new text]
    G --> I[results/*.json]
    F --> I
    I --> J[plots.py<br>docs/figures]
```

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | Reads TOML settings into typed, validated objects |
| `data.py` | Loads splits, checks fields, labels and checksums, and summarises the data |
| `preprocessing.py` | Turns text into lemmas and manages NLTK resources |
| `models.py` | Creates the TF-IDF vectoriser, SVM and K-Means objects |
| `training.py` | Trains, tunes, cross-validates and draws learning curves |
| `evaluation.py` | Computes metrics, bootstrap intervals and error slices |
| `clustering.py` | Fits clusters and compares them with labels |
| `inference.py` | Loads a saved model and predicts labels for new text |
| `plots.py` | Draws figures from saved results only |
| `cli.py` | Connects everything to the `emotion-detection` command |

## Design decisions

- **One preprocessing function.** Training, evaluation and inference share it, so new text is always treated like the training text.
- **Settings travel with the model.** A saved model includes its configuration. Evaluation refuses a model that was trained with other settings.
- **The test split is kept apart.** The tuning function has no test-data argument, so it cannot use the test split by accident.
- **Figures come from saved JSON.** Plots and documents share one source of numbers and can be redrawn without the dataset.
- **Known flaws are named.** The original class weighting is available as `raw_counts`, so the baseline can be reproduced without hiding the problem.

## Error handling

Expected problems, such as missing data, missing NLTK resources, invalid settings or an incompatible model, produce a short message and exit code 1. Unexpected errors still show a full traceback.

Saved models use `joblib`, which can run code when a file is opened. Load only models you trained yourself.
