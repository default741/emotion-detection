# Learning guide

This guide explains the terms used in this project, from basic to advanced. Each part builds on the one before. Example sentences were written for this guide and do not come from the dataset.

- [1. The task](#1-the-task)
- [2. The data](#2-the-data)
- [3. Preparing text](#3-preparing-text)
- [4. Turning text into numbers](#4-turning-text-into-numbers)
- [5. Learning with labels: the SVM](#5-learning-with-labels-the-svm)
- [6. Measuring performance](#6-measuring-performance)
- [7. Running a fair experiment](#7-running-a-fair-experiment)
- [8. Learning without labels: K-Means](#8-learning-without-labels-k-means)
- [9. Software terms](#9-software-terms)
- [10. Check your understanding](#10-check-your-understanding)

## 1. The task

**Machine learning.** Finding patterns in examples instead of writing rules by hand. Here the examples are lines of dialogue, each with an emotion label.

**Natural language processing (NLP).** Computing with human language. This project handles written text only, with no audio or video.

**Emotion detection.** Assigning an emotion label to an input. The labels here record how *readers* judged a scripted line. The model learns to imitate those judgements. It does not detect what anyone feels.

**Utterance and dialogue.** An utterance is one turn by one speaker. A dialogue is a sequence of utterances. "Are you coming?" and "Not tonight." are two utterances in one dialogue.

**Label, or class.** The answer the model should give. There are eight: neutral, joy, surprise, anger, sadness, disgust, fear and non-neutral.

**Non-neutral.** The dataset's label for lines where no emotion won at least three of the five votes. It marks disagreement and is not an emotion, which makes it hard to learn.

**Multi-class classification.** Choosing exactly one label from more than two options.

**Supervised and unsupervised learning.** Supervised learning trains on examples with answers; the SVM does this. Unsupervised learning looks for structure without answers; K-Means does this.

## 2. The data

**Dataset.** The collection of examples. This project uses the *Friends* part of EmotionLines, with 14,503 utterances in 1,000 dialogues.

**Annotation.** Labelling by people. Five crowd workers voted on each line. The string `0500000` means all five chose joy, because the second position counts joy votes.

**Inter-annotator agreement.** How often annotators agree beyond chance. **Fleiss' kappa** measures it: 0 is chance and 1 is perfect. The dataset's authors report about 0.34 for the *Friends* part, so people often disagree about these lines too.

**Training, development and test splits.** Three separate sets with different jobs:

| Split | Job | Utterances |
|---|---|---|
| Training | Fit the model | 10,561 |
| Development (dev) | Compare settings | 1,178 |
| Test | Estimate final performance | 2,764 |

Think of lessons, a practice exam and the final exam.

**Class imbalance.** Some labels are much more common than others. Neutral covers 45.0% of the training lines and fear 1.8%. A model can look accurate while ignoring the rare labels.

## 3. Preparing text

**Preprocessing.** Cleaning text so that equivalent forms look the same.

**Character encoding.** The rule that maps stored numbers to characters. Some apostrophes in the dataset were stored under one rule (Windows-1252) and read under another, so `you're` contains an invisible control character. The pipeline repairs this.

**Contraction expansion.** Rewriting "didn't" as "did not", which exposes the word "not".

**Token and tokenisation.** A token is a word or punctuation mark. "Stop it!" becomes `stop`, `it`, `!`. Punctuation is kept because "!" and "?" carry information about emotion.

**Stop words.** Very common words such as "the" and "is". Removing them shrinks the text, but NLTK's list also contains "not", "no" and "why". Dropping "not" turns "not happy" into "happy". The project compares both choices.

**Lemma and lemmatisation.** A lemma is a word's dictionary form. Lemmatisation maps "running" and "ran" to "run".

**Part-of-speech tagging.** Marking each word as a noun, verb and so on. The lemmatiser needs this: "meeting" stays "meeting" as a noun but becomes "meet" as a verb.

## 4. Turning text into numbers

**Feature.** A number that describes an input. Here each word in the vocabulary is one feature.

**Vector.** An ordered list of numbers. Each utterance becomes one vector.

**Vocabulary.** All the tokens seen in training. Words that appear only later are ignored.

**Bag of words.** A representation that counts words and ignores their order. "The dog chased the cat" and "The cat chased the dog" look identical.

**TF-IDF.** Term frequency times inverse document frequency. A word scores highly when it appears in this utterance but in few others. "Furious" gets more weight than "the".

**Sparse matrix.** A table that stores only its non-zero values. The baseline has 5,057 features, but a short line uses only a few.

**Fit and transform.** *Fitting* learns something from data, such as the vocabulary and IDF weights. *Transforming* applies it. Fitting happens on training data only.

## 5. Learning with labels: the SVM

**Support vector machine (SVM).** A classifier that looks for the boundary with the widest gap between two classes.

**Margin and support vectors.** The margin is the width of that gap. Support vectors are the training examples on or inside it, and they alone determine the boundary.

**One-vs-one.** An SVM separates two classes at a time. For eight labels, scikit-learn trains one SVM per pair, 28 in total, and lets them vote.

**Kernel.** A function that measures how similar two examples are. A linear kernel gives straight boundaries. An **RBF kernel** allows curved ones, because its similarity fades with distance.

**Hyperparameter.** A setting chosen before training, such as the kernel or `C`.

**Regularisation and `C`.** Regularisation discourages overly complex boundaries. A small `C` tolerates some training mistakes. A large `C` pushes the model to fit every training example.

**Class weight.** A multiplier on the cost of mistakes for one class. *Balanced* weights make rare classes count more. The original project used the raw class counts, which makes neutral mistakes cost about 26 times as much as fear mistakes, the reverse of balancing. Each weight multiplies `C`, so weights in the hundreds or thousands also switched off most of the regularisation.

**Overfitting.** Learning details of the training data that do not carry over. The baseline scores 0.960 on training data and 0.527 on development data.

**Learning curve.** A plot of performance against the amount of training data. A large gap between the two lines is a sign of overfitting.

## 6. Measuring performance

**Accuracy.** The share of predictions that are right. It is easy to read but misleading with imbalanced classes.

**Majority baseline.** Always predicting the most common label. On the test split, always answering "neutral" scores 0.466, so 0.567 is a modest gain rather than a good mark out of 1.

**Confusion matrix.** A table of true labels against predicted labels. It shows *which* mistakes are made, such as anger being called neutral.

**Precision.** Of the lines predicted as joy, how many really are joy?

**Recall.** Of the lines that really are joy, how many were found?

**F1 score.** The harmonic mean of precision and recall. It is high only when both are.

**Macro-F1.** The plain average of the eight F1 scores, so fear counts as much as neutral. This is the project's main measure.

**Weighted F1.** An average in which common labels count for more.

**Balanced accuracy.** The average recall across classes.

*Worked example.* Suppose 10 lines are truly fear. A model predicts fear 5 times and is right 2 times. Precision is 2/5 = 0.40, recall is 2/10 = 0.20, and F1 is 2 × 0.40 × 0.20 / (0.40 + 0.20) = 0.27.

**Confidence interval.** A range that shows how uncertain a score is. A wide range means a different sample of dialogues could give a noticeably different score.

**Bootstrap.** Estimating that range by resampling the data many times. This project resamples whole dialogues, because lines in the same conversation are related.

## 7. Running a fair experiment

**Baseline.** A reference point for comparison. This project has two: always predicting neutral, and the original course model.

**Grid search.** Trying every combination from a list of settings and keeping the best on development data.

**Cross-validation.** Splitting the training data into parts (folds), then training and scoring several times so that each part is held out once.

**Data leakage.** Information reaching the model that it would not have in real use. In the original cross-validation, TF-IDF was fitted on all folds, including the held-out one. The corrected version refits it each time.

**Grouped split.** Keeping related rows together. All lines of a dialogue stay in the same fold.

**Tuning on test data.** Using test scores to choose settings. It makes results look better than they are, because the test no longer measures new data.

**Ablation.** Changing one thing at a time to see what each change contributes.

**Domain shift.** A difference between training data and real use. A model trained on sitcom scripts may fail on emails or medical notes.

**Random seed.** A starting number that makes random steps repeatable. This project uses 42.

**Reproducibility.** Getting the same results again from the same code, data and package versions.

## 8. Learning without labels: K-Means

**Clustering.** Grouping similar examples without labels.

**K-Means.** Choose `k` centres, assign each point to the nearest, move each centre to the middle of its points, and repeat.

**Centroid.** The centre of a cluster.

**Inertia.** The total squared distance from points to their centroids. It normally falls as `k` grows, so a lower value alone does not prove that a `k` is right.

**Elbow method.** Picking the `k` where inertia stops falling quickly. Sometimes, as here, there is no clear elbow.

**Restarts.** K-Means can get stuck in a poor solution, so it is often run from several starting points. The original plot rises at k = 8, which is a sign that a single start got stuck.

**Silhouette score.** How much closer points are to their own cluster than to the next one. It runs from -1 to 1, and values near 0 mean overlapping clusters.

**Adjusted Rand index (ARI).** How well clusters match known labels. About 0 is chance and 1 is a perfect match.

**Normalised mutual information (NMI).** Another measure of the match, from 0 to 1.

**Dimensionality reduction and truncated SVD.** Compressing many features into a few. The original project squeezed about 5,000 features into two so they could be plotted, which kept only 3.7% of the variance. Tidy regions in such a plot do not show that the clusters mean anything: K-Means always divides the space into neat regions.

## 9. Software terms

**Module and package.** A module is one Python file. A package is a folder of them, here `src/emotion_detection`.

**Command-line interface (CLI).** Running a program by typing a command, such as `emotion-detection train`.

**Configuration file.** Settings kept outside the code. The files in `configs/` record exactly what each model used.

**Virtual environment and lock file.** An isolated set of packages, and a file recording their exact versions. Here `uv.lock` does the second job.

**Type hint.** A note about what kind of value a function expects, such as `text: str`.

**Unit test.** A small automatic check of one behaviour.

**Checksum.** A fingerprint of a file. It confirms that your copy of the data matches the one used for the published results.

**Serialisation.** Saving an object, such as a trained model, to disk. Python's format can run code when opened, so load only model files you trust.

**Inference.** Using a trained model on new input.

## 10. Check your understanding

1. Why is 0.567 accuracy less impressive than it sounds?
   <details><summary>Answer</summary>Always predicting neutral already scores 0.466 on the same split.</details>
2. Why does this project use macro-F1 to choose settings?
   <details><summary>Answer</summary>Accuracy rewards doing well on neutral. Macro-F1 gives rare emotions the same importance.</details>
3. Why is TF-IDF fitted on training data only?
   <details><summary>Answer</summary>Fitting on other data would leak information about examples that should be new to the model.</details>
4. K-Means drew seven neat regions. Why does that not prove it found seven emotions?
   <details><summary>Answer</summary>It was told to make seven regions and always makes tidy ones. Measured against the labels, the match is close to chance.</details>
5. What goes wrong if stop-word removal deletes "not"?
   <details><summary>Answer</summary>"I am not happy" and "I am happy" become the same input.</details>

Next, see these ideas applied in the [whitepaper](whitepaper.md) and the [reports](reports/README.md).
