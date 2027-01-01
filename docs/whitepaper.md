# Emotion Detection in TV Dialogue: A Reproducible Study with TF-IDF, SVM and K-Means

**Abde Manaaf Ghadiali** · January 2027

*This work began as a graduate course project for CSCI 6364 Machine Learning at George Washington University. This paper describes the original version, the problems found when it was reproduced, and a corrected version.*

## Abstract

This paper studies how well simple text features predict the emotion labels that human readers gave to lines of TV dialogue. The data are 14,503 utterances from the *Friends* part of the EmotionLines dataset, with eight labels. A support vector machine (SVM) trained on TF-IDF features reached 0.567 accuracy on the test split in the original course project, against 0.466 for always predicting "neutral". Reproducing the project showed that its class weights favoured common labels by mistake, and that its macro-F1 was only 0.323. Balanced weights, with settings chosen on development data, raised macro-F1 to 0.351 and anger recall from 17% to 45%, but lowered accuracy to 0.525. K-Means clusters showed little agreement with the emotion labels (adjusted Rand index 0.086) and mainly reflected punctuation. The results show why imbalanced problems need more than accuracy, and how limited single-line, bag-of-words models are for this task.

## 1. Problem statement

Given one line of dialogue, the task is to predict the label that annotators assigned to it: neutral, joy, surprise, anger, sadness, disgust, fear or non-neutral. The last label marks lines on which the annotators did not agree.

The paper asks three questions:

1. How well does an SVM with TF-IDF features predict these labels?
2. How do class weights change the balance between common and rare emotions?
3. Do clusters found without labels correspond to emotions?

The target is the *annotators' judgement of scripted text*. The model does not measure anyone's feelings.

## 2. Data

EmotionLines (Hsu et al., 2018) contains dialogues from *Friends* scripts and from private chats. Only the *Friends* part is used here. Five crowd workers read each dialogue and voted on every line. In this data, a line's label is the emotion with at least three votes, or non-neutral if there is none.

| Split | Dialogues | Utterances | Use |
|---|---|---|---|
| Training | 720 | 10,561 | Fit models |
| Development | 80 | 1,178 | Choose settings |
| Test | 200 | 2,764 | Final scores |

The splits are the dataset's own, and no dialogue appears in more than one.

![Share of training utterances by label](figures/label_distribution.png)
*Figure 1. Neutral has about 26 times as many training lines as fear.*

Four properties limit what any model can achieve or show:

- **Imbalance.** Neutral covers 45.0% of training lines, and fear 1.8%.
- **Disagreement.** The dataset's authors report a Fleiss' kappa of 0.338. All five annotators agreed on only 20.4% of training lines.
- **Repeated text.** 17.4% of test lines also appear in training once case and punctuation are ignored. Nearly all are short phrases; only 14 have five or more words.
- **Shared speakers.** Characters who also appear in training speak 95.9% of test lines. Results may not carry over to other speakers or shows.

## 3. Preprocessing

Each line goes through encoding repair, lower-casing, contraction expansion, tokenisation and part-of-speech-aware lemmatisation with NLTK (Loper & Bird, 2002) and WordNet (Miller, 1995). Punctuation is kept. Versions with and without stop words were compared.

Some punctuation in the source files is stored as invisible control characters. The original project repaired only apostrophes. The corrected version repairs all of it.

Lines are then converted to TF-IDF vectors, which give more weight to words that are frequent in a line but rare elsewhere (Spärck Jones, 1972). The vocabulary comes from training data only.

## 4. Models

### 4.1 Support vector machine

An SVM finds the boundary with the widest margin between two classes (Cortes & Vapnik, 1995). Eight labels are handled by voting among all pairs of labels. The models use scikit-learn (Pedregosa et al., 2011).

| | Baseline | Corrected |
|---|---|---|
| Kernel | RBF | RBF |
| Regularisation `C` | 1.0 | 0.5 |
| Class weights | Raw class counts | Balanced |
| Encoding repair | Apostrophes | All punctuation |
| Stop words | Kept | Kept |

The baseline's weights were meant to balance the classes. Using raw counts does the opposite: a mistake on neutral costs about 26 times as much as one on fear. The large weights also weaken regularisation, which encourages overfitting.

### 4.2 K-Means

K-Means (Lloyd, 1982) groups lines without using labels. The original project chose seven clusters by eye from an elbow plot, and then clustered a two-dimensional projection of the features.

## 5. Experimental setup

- **Choosing settings.** 36 combinations of kernel, `C`, class weights and stop-word handling were compared by macro-F1 on the development split.
- **Main measure.** Macro-F1 is the average F1 over all labels, so rare emotions count as much as common ones. Accuracy is also reported.
- **Uncertainty.** 95% intervals come from resampling the 200 test dialogues 2,000 times.
- **Cross-validation.** Five folds on the training split keep dialogues whole and refit TF-IDF in each fold.
- **Clustering.** The adjusted Rand index (Hubert & Arabie, 1985) measures agreement with the labels: 1 is perfect and about 0 is chance. The silhouette score (Rousseeuw, 1987) measures how well clusters are separated.
- **Reproducibility.** Random seeds, package versions and data checksums are fixed.

The original project had already reported test scores. The corrected model's settings were chosen without using the test split, but that split is not completely fresh.

## 6. Results

### 6.1 Overall

| Model | Accuracy | Macro-F1 | Macro-F1, 95% interval |
|---|---|---|---|
| Always neutral | 0.466 | 0.079 | |
| Baseline | **0.567** | 0.323 | 0.296 to 0.348 |
| Corrected | 0.525 | **0.351** | 0.326 to 0.373 |

Compared with the baseline, the corrected model's macro-F1 is higher by 0.004 to 0.054 and its accuracy is lower by 0.024 to 0.060 (95% intervals). Cross-validation shows the same pattern: macro-F1 rises from 0.321 to 0.341, and accuracy falls from 0.562 to 0.522.

On development data, balanced weights account for nearly all the gain in macro-F1. Repairing the remaining punctuation did not improve the score.

### 6.2 By label

| Label | Test lines | Baseline precision | Baseline recall | Baseline F1 | Corrected precision | Corrected recall | Corrected F1 |
|---|---|---|---|---|---|---|---|
| neutral | 1,287 | 0.65 | 0.88 | 0.74 | 0.69 | 0.71 | 0.70 |
| non-neutral | 541 | 0.31 | 0.27 | 0.29 | 0.31 | 0.15 | 0.20 |
| joy | 304 | 0.55 | 0.45 | 0.49 | 0.50 | 0.58 | 0.54 |
| surprise | 286 | 0.57 | 0.39 | 0.47 | 0.45 | 0.55 | 0.49 |
| anger | 161 | 0.42 | 0.17 | 0.25 | 0.34 | 0.45 | 0.39 |
| sadness | 85 | 0.43 | 0.11 | 0.17 | 0.17 | 0.40 | 0.24 |
| disgust | 68 | 0.38 | 0.07 | 0.12 | 0.21 | 0.12 | 0.15 |
| fear | 32 | 0.12 | 0.03 | 0.05 | 0.09 | 0.09 | 0.09 |

F1 improves for all six specific emotions, and falls for neutral and non-neutral.

![Confusion matrices for both models](figures/confusion_matrices.png)
*Figure 2. How the lines with each true label (row) were distributed across predicted labels (columns). The baseline calls most emotional lines neutral or non-neutral.*

### 6.3 Clustering

The seven original clusters have an adjusted Rand index of 0.086. No cluster is mainly anger, sadness, fear or disgust. The highest-weighted tokens in six of the seven are punctuation marks: clusters led by "!" contain more joy and surprise, and clusters led by "." are mostly neutral.

![Emotion mix inside each cluster](figures/cluster_composition.png)
*Figure 3. Share of each label within the original clusters.*

A wider search with ten restarts found no clear elbow. Silhouette scores stayed below 0.04, and agreement peaked at 0.160 with four clusters. The original report's claim that K-Means found the emotions and outperformed the SVM is not supported.

## 7. Error analysis

- **Missed emotions.** The baseline calls 67% of sad lines neutral. The corrected model finds 40% of them instead of 11%, but only 17% of its sadness predictions are right.
- **Human disagreement.** The corrected model's accuracy is 0.80 where all five annotators agreed, 0.47 where three agreed and 0.15 where there was no majority.
- **Length.** Accuracy falls from 0.62 on lines of one to three words to 0.42 on lines of 16 or more.
- **Repeated text.** Accuracy is 0.65 on text also seen in training and 0.50 on new text, so the overall score slightly flatters the model.

![Accuracy by annotator agreement](figures/accuracy_by_agreement.png)
*Figure 4. The corrected model does best where people agree.*

## 8. Limitations

- **Narrow data.** One scripted American sitcom does not represent everyday language.
- **No context.** Annotators saw whole dialogues, but the model sees one line.
- **No word order.** TF-IDF cannot represent sarcasm or the reach of a negation.
- **Overfitting.** The corrected model still scores 0.725 on training data against 0.525 on test data.
- **Few rare examples.** The test split has only 32 fear lines, so that score is very uncertain.

## 9. Ethics and bias

Predicting a reader's label is not the same as detecting a feeling. Inferring emotion from outward signs is contested even for faces (Barrett et al., 2019), and automated emotion recognition raises wider concerns about privacy, fairness and misuse (Mohammad, 2022). This model should not be used for health, hiring, education, policing or monitoring decisions.

The data reflect one show, its writers and a small group of annotators per line. Bias across social groups could not be measured, because the dataset has no information about annotators' backgrounds.

The dataset is under CC BY-NC-ND 4.0, according to the [EmotionX 2019 organisers](https://sites.google.com/view/emotionx2019/datasets), and the scripts belong to others. The data, dialogue lines and trained models are therefore not published.

## 10. Future work

- Add previous lines as context, since annotators had them.
- Compare with a pretrained language model on the same splits.
- Predict the spread of annotator votes instead of a single label.
- Test on dialogue from other sources.
- Hold out whole characters to measure how much the model relies on them.

## References

1. Barrett, L. F., Adolphs, R., Marsella, S., Martinez, A. M., & Pollak, S. D. (2019). Emotional expressions reconsidered: Challenges to inferring emotion from human facial movements. *Psychological Science in the Public Interest, 20*(1), 1–68. <https://doi.org/10.1177/1529100619832930>
2. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297. <https://doi.org/10.1007/BF00994018>
3. Hsu, C.-C., Chen, S.-Y., Kuo, C.-C., Huang, T.-H., & Ku, L.-W. (2018). EmotionLines: An emotion corpus of multi-party conversations. *Proceedings of LREC 2018*. <https://aclanthology.org/L18-1252/>
4. Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification, 2*(1), 193–218. <https://doi.org/10.1007/BF01908075>
5. Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory, 28*(2), 129–137. <https://doi.org/10.1109/TIT.1982.1056489>
6. Loper, E., & Bird, S. (2002). NLTK: The Natural Language Toolkit. *Proceedings of the ACL-02 Workshop on Effective Tools and Methodologies for Teaching Natural Language Processing and Computational Linguistics*, 63–70. <https://doi.org/10.3115/1118108.1118117>
7. Miller, G. A. (1995). WordNet: A lexical database for English. *Communications of the ACM, 38*(11), 39–41. <https://doi.org/10.1145/219717.219748>
8. Mohammad, S. M. (2022). Ethics sheet for automatic emotion recognition and sentiment analysis. *Computational Linguistics, 48*(2), 239–278. <https://doi.org/10.1162/coli_a_00433>
9. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. <https://jmlr.org/papers/v12/pedregosa11a.html>
10. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65. <https://doi.org/10.1016/0377-0427(87)90125-7>
11. Spärck Jones, K. (1972). A statistical interpretation of term specificity and its application in retrieval. *Journal of Documentation, 28*(1), 11–21. <https://doi.org/10.1108/eb026526>

---

Code, saved scores and detailed reports: [github.com/default741/emotion-detection](https://github.com/default741/emotion-detection)
