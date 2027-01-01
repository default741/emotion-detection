# Emotion detection in TV dialogue

This project predicts which emotion label human readers gave to a line of *Friends* dialogue. It compares a supervised model (SVM) with unsupervised clustering (K-Means), using TF-IDF text features.

It began as a project for CSCI 6364 Machine Learning, in the second semester of my Master's in Computer Science at George Washington University. I later rebuilt it as a tested Python package, reproduced the original results and corrected several mistakes.

**Read more:** [Whitepaper](docs/whitepaper.md) ([PDF](docs/whitepaper.pdf)) · [Reports](docs/reports/README.md) · [Learning guide](docs/learning-guide.md) · [Notebook](notebooks/results_walkthrough.ipynb)

## Key results

Scores on 2,764 test lines:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Always predict "neutral" | 0.466 | 0.079 |
| Baseline (course version) | **0.567** | 0.323 |
| Corrected model | 0.525 | **0.351** |

Macro-F1 counts all eight labels equally, so it shows how well rare emotions are handled.

- **Fixing the class weights was a trade-off.** The original weights favoured common labels by mistake. Balancing them raised anger recall from 17% to 45%, but lowered overall accuracy.
- **The task is hard.** Annotators often disagreed. The corrected model's accuracy is 0.80 when all five agreed and 0.47 when only three did.
- **Clusters do not match emotions.** K-Means mostly separated lines by punctuation (adjusted Rand index 0.086, where 1 is a perfect match).

![F1 score by label for both models](docs/figures/per_class_f1.png)

## Example predictions

I wrote these sentences; they are not from the dataset.

| Sentence | Baseline | Corrected |
|---|---|---|
| That is wonderful news, I love it! | joy | joy |
| Get out of my house right now! | non-neutral | anger |
| The meeting starts at nine. | neutral | neutral |
| I am so sorry, I miss her. | sadness | sadness |
| Wow, you really painted the whole boat yourself? | surprise | surprise |
| I am not happy about this. | non-neutral | sadness |

These examples are an illustration. On the test split, the corrected model is wrong on almost half of the lines.

## Data

The project uses the *Friends* part of [EmotionLines](https://aclanthology.org/L18-1252/): 14,503 utterances in 1,000 dialogues. Five crowd workers voted on each line. The labels are neutral, joy, sadness, fear, anger, surprise, disgust and non-neutral (no majority).

**The dataset is not included**, because its [licence](https://sites.google.com/view/emotionx2019/datasets) (CC BY-NC-ND 4.0) and the underlying script rights limit sharing. Trained models are not included either. See the [data report](docs/reports/01-data.md).

## Approach

1. Repair broken punctuation, lower-case, expand contractions, tokenise and lemmatise.
2. Convert text to TF-IDF features.
3. Train a support vector machine, choosing settings by macro-F1 on the development split.
4. Score on the test split, with intervals from resampling whole dialogues.
5. Cluster the same features with K-Means and compare the clusters with the labels.

## Setup

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the locked packages.

```bash
uv sync
uv run emotion-detection setup
```

The second command downloads four NLTK language resources.

### Get the data

Request EmotionLines from its authors or the [EmotionX 2019 organisers](https://sites.google.com/view/emotionx2019/datasets). Place the three *Friends* files here:

```
data/raw/EmotionLines/Friends/friends_train.json
data/raw/EmotionLines/Friends/friends_dev.json
data/raw/EmotionLines/Friends/friends_test.json
```

Then check them against the versions used here:

```bash
uv run emotion-detection check-data
```

## Usage

Train the corrected model, score it on the development split and try your own text:

```bash
uv run emotion-detection train
uv run emotion-detection evaluate --split dev
uv run emotion-detection predict "That is wonderful news, I love it!"
```

### Reproduce the results

```bash
# Baselines
uv run emotion-detection train --config configs/baseline.toml
uv run emotion-detection train --config configs/baseline_no_stop_words.toml
uv run emotion-detection evaluate --config configs/baseline.toml --split test
uv run emotion-detection evaluate --config configs/baseline_no_stop_words.toml --split test
uv run emotion-detection learning-curve
uv run emotion-detection cross-validate --config configs/baseline.toml
uv run emotion-detection cross-validate --config configs/baseline.toml --original-protocol

# Corrected model
uv run emotion-detection tune
uv run emotion-detection tune --config configs/ablation.toml --output results/ablation.json
uv run emotion-detection evaluate --split test --compare configs/baseline.toml
uv run emotion-detection cross-validate

# Clustering, figures and whitepaper PDF
uv run emotion-detection cluster
uv run emotion-detection figures
uv run python scripts/build_pdf.py
```

Use `--split train` or `--split dev` for the other scores. Add `--jobs N` before the command name to change the number of parallel processes (default 4), for example `uv run emotion-detection --jobs 2 tune`. The PDF script needs Edge, Chrome or Chromium.

### Tests and code style

```bash
uv run pytest
uv run black --check .
uv run ruff check .
uv run mypy
```

Tests that need the dataset are skipped if it is missing.

## Project structure

```
configs/                  settings for each model and search
data/raw/                 dataset location (not in Git)
docs/                     whitepaper, reports, learning guide, figures
notebooks/                presentation notebook
results/                  saved scores as JSON
scripts/build_pdf.py      whitepaper PDF builder
src/emotion_detection/    data, preprocessing, models, training,
                          evaluation, clustering, inference, plots, CLI
tests/                    unit and reproduction tests
```

## Limitations

- The model predicts how annotators labelled scripted lines. It **does not detect real feelings**, and is not suitable for decisions about people.
- It was trained on one sitcom and may fail on other text.
- It reads one line at a time, while annotators saw the whole dialogue.
- Scores for fear, disgust and sadness are low and rest on few examples.

More detail is in [Ethics and limitations](docs/reports/08-ethics-and-limitations.md).

## Credits

- **Author:** Abde Manaaf Ghadiali (individual project)
- **Assignment design:** CSCI 6364 course staff, George Washington University. The assignment text is not included.
- **Dataset:** Hsu, Chen, Kuo, Huang and Ku (2018), [EmotionLines](https://aclanthology.org/L18-1252/).
- **Software:** scikit-learn, NLTK (with WordNet), contractions, pandas, NumPy, SciPy and Matplotlib.
- **Assistance:** the later restructuring, tests and documents were prepared with Claude Code.

## Licence

The code is available under the [MIT licence](LICENSE). The dataset is not included and has its own terms.
