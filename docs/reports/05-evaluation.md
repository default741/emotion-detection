# 5. Evaluation and error analysis

## Main results on the test split

| Model | Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 |
|---|---|---|---|---|
| Always predict neutral | 0.466 | 0.125 | 0.079 | 0.296 |
| Baseline | **0.567** | 0.296 | 0.323 | **0.529** |
| Baseline, stop words removed* | 0.560 | 0.296 | 0.320 | 0.527 |
| Corrected | 0.525 | **0.382** | **0.351** | 0.512 |

*Scored on 2,751 rows instead of 2,764, because the original code drops lines that become empty.

95% intervals come from resampling the 200 test dialogues 2,000 times:

| | Accuracy | Macro-F1 |
|---|---|---|
| Baseline | 0.544 to 0.589 | 0.296 to 0.348 |
| Corrected | 0.503 to 0.545 | 0.326 to 0.373 |
| Corrected minus baseline | -0.060 to -0.024 | +0.004 to +0.054 |

**The corrected model is a trade-off, not a clear win.** It is fairer across emotions and less accurate overall. Which model is preferable depends on whether rare emotions matter more than total correct answers. The macro-F1 gain is modest, and its interval only just excludes zero.

## Results by label

| Label | Test rows | Baseline P / R / F1 | Corrected P / R / F1 |
|---|---|---|---|
| neutral | 1,287 | 0.65 / 0.88 / 0.74 | 0.69 / 0.71 / 0.70 |
| non-neutral | 541 | 0.31 / 0.27 / 0.29 | 0.31 / 0.15 / 0.20 |
| joy | 304 | 0.55 / 0.45 / 0.49 | 0.50 / 0.58 / 0.54 |
| surprise | 286 | 0.57 / 0.39 / 0.47 | 0.45 / 0.55 / 0.49 |
| anger | 161 | 0.42 / 0.17 / 0.25 | 0.34 / 0.45 / 0.39 |
| sadness | 85 | 0.43 / 0.11 / 0.17 | 0.17 / 0.40 / 0.24 |
| disgust | 68 | 0.38 / 0.07 / 0.12 | 0.21 / 0.12 / 0.15 |
| fear | 32 | 0.12 / 0.03 / 0.05 | 0.09 / 0.09 / 0.09 |

P is precision and R is recall. F1 improves for all six specific emotions and falls for neutral and non-neutral.

![F1 by label](../figures/per_class_f1.png)

## Confusion matrices

Each row shows where the lines with one true label ended up.

![Confusion matrices](../figures/confusion_matrices.png)

- **Baseline:** most errors are emotional lines called neutral, including 67% of sadness and half of fear and disgust.
- **Corrected:** anger recall rises from 17% to 45% and sadness recall from 11% to 40%.
- **The cost:** the corrected model wrongly gives neutral lines an emotion more often. It labels 107 neutral lines as sadness, so only 17% of its sadness predictions are right.

## Overfitting

| Model | Training | Development | Test |
|---|---|---|---|
| Baseline accuracy | 0.960 | 0.527 | 0.567 |
| Corrected accuracy | 0.725 | 0.514 | 0.525 |
| Baseline macro-F1 | 0.961 | 0.308 | 0.323 |
| Corrected macro-F1 | 0.717 | 0.365 | 0.351 |

The corrected model fits the training data less tightly, but still overfits. For the baseline, development accuracy rises only from 0.49 to 0.53 as training data grows tenfold. More data of the same kind would therefore probably help little with this approach.

![Baseline learning curve](../figures/learning_curve.png)

## Cross-validation

Five folds on the training split, refitting TF-IDF in each fold and keeping dialogues whole:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Baseline | 0.562 ± 0.012 | 0.321 ± 0.011 |
| Corrected | 0.522 ± 0.011 | 0.341 ± 0.011 |

The same trade-off appears here, which supports the test result. The ± values are standard deviations across folds.

## Where the corrected model fails

![Accuracy by annotator agreement](../figures/accuracy_by_agreement.png)

| Group of test lines | Rows | Baseline accuracy | Corrected accuracy |
|---|---|---|---|
| No majority among annotators | 541 | 0.272 | 0.146 |
| 3 of 5 votes agree | 922 | 0.464 | 0.470 |
| 4 of 5 votes agree | 722 | 0.722 | 0.661 |
| 5 of 5 votes agree | 579 | 0.812 | 0.796 |
| 1–3 words | 734 | 0.636 | 0.623 |
| 4–8 words | 875 | 0.582 | 0.525 |
| 9–15 words | 682 | 0.537 | 0.494 |
| 16 or more words | 473 | 0.474 | 0.416 |
| Text also in training | 480 | 0.708 | 0.652 |
| Text not in training | 2,284 | 0.537 | 0.498 |
| Main characters | 2,288 | 0.557 | 0.519 |
| Other speakers | 476 | 0.613 | 0.550 |

- **The model struggles where people do.** Accuracy climbs with annotator agreement. Lines with no majority are exactly the non-neutral ones.
- **Longer lines are harder.** They may mix several emotions, and they are less often neutral.
- **Repeated short phrases are easier.** Accuracy on text not seen in training is the better guide to new lines.
- **Main characters are not easier.** The difference runs the other way, and other speakers have more neutral lines (55% against 45%).

These groups overlap, so the table describes patterns and does not prove causes.

## Comparison with published results

The dataset paper reports weighted accuracy of 59.2% for a CNN and 63.9% for a CNN-BiLSTM on the *Friends* data. Its results table covers seven emotions without non-neutral, and uses text from before the names were anonymised. Those numbers are therefore not directly comparable with the eight-label scores here.
