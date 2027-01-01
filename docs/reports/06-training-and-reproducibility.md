# 6. Training and reproducibility

## What makes runs repeatable

- **Seed:** 42 for every random step.
- **Packages:** exact versions in `uv.lock`.
- **Data:** SHA-256 checksums for all three splits.
- **Settings:** one file per model in `configs/`.
- **K-Means restarts:** always set explicitly, because the scikit-learn default changed in version 1.4.

The `SVC` training algorithm is deterministic. A test retrains both models and checks their development scores against the saved ones.

## Does the new code match the original?

First, the original notebook was run unchanged. It recorded no package versions, so they were inferred: Python 3.10, scikit-learn 1.4.2, NLTK 3.8.1, pandas 2.0.3 and NumPy 1.23.5. **Every SVM score printed in the notebook was reproduced to the precision shown.** The package was then compared with that run.

| Score | Original | This package | Difference |
|---|---|---|---|
| Train accuracy, stop words kept | 0.960 | 0.960 | none |
| Development accuracy, stop words kept | 0.526 | 0.527 | one line |
| Test accuracy, stop words kept | 0.567 | 0.567 | one line |
| Train accuracy, stop words removed | 0.937 | 0.937 | none |
| Development accuracy, stop words removed | 0.510 | 0.510 | none |
| Test accuracy, stop words removed | 0.560 | 0.560 | none |
| Cross-validation accuracy, original protocol | 0.5587 | 0.5593 | 0.0006 |

**Cause.** NLTK changed between versions 3.8.1 and 3.10. The newer tokeniser separates an opening single quote from the next word, so `'hey` becomes `'` and `hey`. Together with one changed lemma, this affects 44 of 14,503 lines. The vocabulary shrinks from 5,073 to 5,057 tokens, and one prediction changes in each of the development and test splits. The newer, maintained release was kept.

**Clustering.** With stop words kept, agreement is 0.086 against 0.084 when the original notebook's clusters are scored the same way. With stop words removed it is 0.043 against 0.066. The original used a single K-Means start, which is sensitive to small changes in data and library version. Both versions lead to the same conclusion.

## What happens without these fixes

On a new computer with current packages, the original notebook stopped at tokenisation, because it never downloads all the NLTK data it needs.

## Running everything

The commands are in the [README](../../README.md#reproduce-the-results). Tuning trains 36 models and is the slowest step. `--jobs` sets the number of parallel processes; each needs several hundred megabytes of memory.
