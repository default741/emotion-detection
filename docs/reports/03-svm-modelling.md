# 3. SVM modelling

## Model

The classifier is a support vector machine (scikit-learn's `SVC`) trained on TF-IDF features. It predicts one of eight labels by training a model for each pair of labels and letting them vote.

| Setting | Baseline (course version) | Corrected |
|---|---|---|
| Stop words | Kept (a second version removes them) | Kept |
| Kernel | RBF | RBF |
| `C` | 1.0 | 0.5 |
| Class weights | Raw class counts | Balanced |
| Encoding repair | Apostrophes only | All Windows-1252 punctuation |

## The class-weight problem

The original code passed each class's row count as its weight, intending to balance the classes. The effect is the reverse: a mistake on neutral (weight 4,752) costs about 26 times as much as a mistake on fear (185).

Each weight also multiplies `C`. With weights in the hundreds or thousands, the model is pushed to fit nearly every training row, which explains its 0.960 training accuracy.

Balanced weights are inversely proportional to class frequency, so rare labels count for more.

## How settings were chosen

Each of 36 combinations was trained on the training split and scored on the **development** split:

- kernel and `C`: RBF with 0.1, 0.25, 0.5, 1, 2 or 5; linear with 0.1, 0.3 or 1
- class weights: none or balanced
- stop words: kept or removed

Macro-F1 decided the winner, because accuracy rewards predicting neutral. The first version of the grid started at `C` = 0.5 for RBF. The best score was at that edge, so smaller values were added, and they scored lower.

| Rank | Kernel | `C` | Weights | Stop words | Dev accuracy | Dev macro-F1 |
|---|---|---|---|---|---|---|
| 1 | RBF | 0.5 | Balanced | Kept | 0.514 | **0.365** |
| 2 | RBF | 1 | Balanced | Kept | 0.521 | 0.353 |
| 3 | RBF | 2 | Balanced | Kept | 0.522 | 0.351 |
| 4 | Linear | 1 | Balanced | Kept | 0.469 | 0.342 |
| 5 | RBF | 2 | None | Kept | **0.558** | 0.337 |

The full grid is in [`results/tuning.json`](../../results/tuning.json). The top candidates are close, and the development split is small, so the exact value of `C` should not be over-interpreted. Balanced weights take the first four places.

## What each change contributed

Development scores, changing one thing at a time:

| Step | Accuracy | Macro-F1 |
|---|---|---|
| Baseline | 0.527 | 0.308 |
| + repair all punctuation | 0.525 | 0.300 |
| + balanced class weights | 0.521 | 0.353 |
| + `C` = 0.5 (corrected model) | 0.514 | 0.365 |

Nearly all the gain comes from the class weights. The encoding repair did not help the score. It was kept because it is the right way to read the text, and the small drop is well within the noise of this split.
