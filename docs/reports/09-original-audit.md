# 9. Audit of the original submission

This project began as one question of a graduate machine learning assignment in spring 2024. This report lists the problems found when it was revisited, and what was done about each.

## Problems that affect conclusions

| Problem | Effect | Action |
|---|---|---|
| Class weights were set to raw class counts, described as balancing | Favours common labels and encourages overfitting | Kept as the baseline; the corrected model uses balanced weights |
| Only accuracy was reported | Hid very low scores on rare emotions | Added macro-F1, per-label scores and confusion matrices |
| No comparison with always predicting neutral | 0.567 looked stronger than it is (the simple rule scores 0.466) | Added |
| The report described a grid search that is not in the notebook | The claim cannot be checked | Ran a real search on the development split |
| The report said K-Means outperformed the SVM and found the emotions | Not supported: ARI is 0.086 | Measured and corrected |
| The report described 7 emotions | The data has 8 labels, including non-neutral | Corrected |

## Smaller problems

| Problem | Effect | Action |
|---|---|---|
| TF-IDF was fitted before cross-validation, and dialogues were split across folds | Leakage between folds | Refits per fold and keeps dialogues whole. The baseline score barely moved: 0.559 to 0.562 |
| Empty lines were dropped after stop-word removal | The two models were scored on different rows | The corrected setup keeps every row |
| K-Means ran from a single start | An unstable elbow plot | The new sweep uses ten starts |
| K-Means was plotted in two dimensions | Kept only 3.7% of the variance | Stated clearly |
| Only one type of broken character was repaired | Other punctuation stayed broken | All repaired; no measurable gain |
| The label encoder was refitted on each split | Harmless here, since all labels appear in every split | Removed |
| The report gave 10,516 training rows | A typing error; the data has 10,561 | Corrected |
| Package versions and some downloads were missing | The notebook failed on a new computer | Lock file and `setup` command |

## What was done well

- The official splits were respected, and no settings were tuned on the test split.
- TF-IDF was fitted on training data only for the development and test scores.
- The report noticed the overfitting and said that the SVM might not suit the task.

## Out of scope

The same assignment had a separate question on a medical dataset. It has nothing to do with emotion detection and is not included here.
