# 2. Preprocessing

## Steps

Each utterance passes through the same steps, in this order:

| Step | Example (written for this report) |
|---|---|
| Raw text, with a broken apostrophe | `She\x92s NOT running home!` |
| 1. Repair encoding | `She's NOT running home!` |
| 2. Lower-case | `she's not running home!` |
| 3. Expand contractions | `she is not running home!` |
| 4. Tokenise (NLTK) | `she` `is` `not` `running` `home` `!` |
| 5. Remove stop words (optional) | `running` `home` `!` |
| 6. Lemmatise using parts of speech | `she` `be` `not` `run` `home` `!` |
| 7. TF-IDF | one weighted number per known token |

Step 6 shows the version that keeps stop words.

## Encoding repair

Some punctuation in the source files was written as Windows-1252 but read as control characters. The stray apostrophe (0x92) is by far the most common, with 3,660 occurrences in the training split.

- **Original:** repaired only the apostrophe.
- **Corrected:** also repairs dashes, ellipses and quotation marks, which appear a few hundred times.

The [ablation](03-svm-modelling.md#what-each-change-contributed) shows how much this matters.

## Stop words

The project compares keeping and removing stop words. NLTK's list contains words that matter for emotion, including "not", "no" and "why". In the example above, removal reverses the meaning.

Removal also leaves some lines empty: 40 in training, 15 in development and 13 in test. The original code dropped these rows, so its two models were scored on different test sets (2,764 and 2,751 rows). The corrected setup keeps every row, and an empty line becomes a vector of zeros.

## Punctuation

Punctuation marks are kept as tokens. They carry useful signals here: exclamation and question marks often accompany strong emotions. They also shape the [clusters](04-clustering.md).

## TF-IDF

The vectoriser uses scikit-learn's defaults: single tokens, smoothed inverse document frequency and unit-length vectors. It learns its vocabulary from training data only. The baseline vocabulary has 5,057 tokens.

## Limitations

- **Word order is lost.** "Not good, bad" and "not bad, good" produce the same features.
- **Unknown words are ignored.** If a sentence contains no known words, the prediction is meaningless, and the `predict` command says so.
- **No context.** The speaker, previous lines and tone of voice are not used.
- **Lower-casing removes emphasis.** "NO" and "no" become the same.
