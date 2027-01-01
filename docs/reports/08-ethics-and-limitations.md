# 8. Ethics and limitations

## What the labels mean

The model predicts which label crowd workers would probably give a scripted line. It does **not** detect what a person feels. Three gaps separate the two:

1. The characters are fictional, so there is no underlying feeling to detect.
2. Annotators judged written words, and often disagreed (Fleiss' kappa about 0.34).
3. Six basic emotions plus neutral is a simplification. People express emotion differently across cultures, contexts and individuals, and inferring feelings from outward signs is scientifically contested (Barrett et al., 2019, on facial expressions).

## Uses to avoid

The scores in the [evaluation report](05-evaluation.md) are too low, and the data too narrow, for decisions about real people. Do not use this project for:

- mental-health screening or crisis detection;
- hiring, performance review, education or discipline;
- policing, border control or credit decisions;
- monitoring private messages.

It is suitable for learning, for demonstrating a text-classification workflow, and as a simple baseline for research on the same dataset.

## Bias

| Source | Possible effect |
|---|---|
| One American sitcom from the 1990s and 2000s | Poor results on other dialects, cultures, ages and topics |
| Six main characters speak about 83% of lines | The model may learn character habits instead of emotion |
| Comedy writing | Sarcasm and jokes may teach misleading patterns |
| Labels from a small group of crowd workers per line | Labels reflect those workers' judgements |
| Few examples of fear, disgust and sadness | The model misses most of these, which may be the cases that matter most |

The dataset has no demographic information about annotators, so bias across groups could not be measured.

## Privacy and rights

- This project uses scripted dialogue only. It does not use EmotionLines' private chat logs.
- The dataset and trained models are not shared, for the [licensing reasons](01-data.md#licence-and-sharing) in the data report. A trained model stores vocabulary and weights derived from the dataset.

## Technical limitations

- **One line at a time.** Annotators saw the whole dialogue and the model does not.
- **No word order.** TF-IDF cannot represent sarcasm, negation scope or phrasing.
- **Small test counts.** Scores for fear (32 lines), disgust (68) and sadness (85) are uncertain.
- **Small development set.** Settings were chosen on 1,178 lines, so close candidates cannot be separated reliably.
- **Test split seen before.** The original project had already reported scores on the test split. Settings for the corrected model were chosen on development data only, but the test split is not completely fresh.
- **No probabilities.** The model gives a label without a calibrated confidence.

## References

- Barrett, L. F., Adolphs, R., Marsella, S., Martinez, A. M., & Pollak, S. D. (2019). [Emotional Expressions Reconsidered](https://doi.org/10.1177/1529100619832930). *Psychological Science in the Public Interest, 20*(1), 1–68.
- Mohammad, S. M. (2022). [Ethics Sheet for Automatic Emotion Recognition and Sentiment Analysis](https://doi.org/10.1162/coli_a_00433). *Computational Linguistics, 48*(2), 239–278.
