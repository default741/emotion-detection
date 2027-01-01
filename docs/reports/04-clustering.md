# 4. Clustering

## Question

Do lines of dialogue form natural groups that match the emotion labels? K-Means was given the training text without labels, and its clusters were then compared with them.

## Original method

1. Run K-Means on the TF-IDF features for k = 1 to 14 and plot the inertia.
2. Choose k by eye with the elbow method: 7 with stop words, 10 without.
3. Compress the features to two dimensions with truncated SVD, and cluster those points.

The course report concluded that K-Means "can detect the 7 different clusters for the different emotions" and performed better than the SVM. It gave no measurement for this, and the dataset has eight labels.

## Measured agreement

| Clustering | k | Variance kept in 2-D | Adjusted Rand index | NMI |
|---|---|---|---|---|
| Stop words kept | 7 | 3.7% | 0.086 | 0.082 |
| Stop words removed | 10 | 5.2% | 0.043 | 0.072 |

An adjusted Rand index (ARI) of 1 is a perfect match and about 0 is chance. The clusters barely follow the labels, so the original conclusion is not supported.

![Emotion mix inside each cluster](../figures/cluster_composition.png)

Neutral, or surprise in two cases, is the most common label in every cluster. No cluster belongs to sadness, fear, disgust or anger.

## What the clusters capture

| Cluster | Highest-weighted tokens | Most common label |
|---|---|---|
| 1 | `!` `?` `hey` `be` `,` `you` | neutral (24%) |
| 2 | `?` `!` `be` `you` `do` `,` | neutral (27%) |
| 3 | `!` `?` `what` `oh` `no` `yeah` | surprise (29%) |
| 4 | `.` `,` `be` `i` `you` `okay` | neutral (60%) |
| 5 | `!` `hey` `what` `?` `oh` `my` | surprise (42%) |
| 6 | `.` `,` `?` `the` `be` `a` | neutral (63%) |
| 7 | `i` `,` `.` `be` `you` `not` | neutral (55%) |

Punctuation leads six of the seven clusters. Lines with "!" are more often joy or surprise, and lines with "." are mostly neutral. That is a real but coarse pattern: the clusters separate excited lines from calm ones.

## Choosing k more carefully

![Inertia, silhouette and agreement by number of clusters](../figures/cluster_sweep.png)

The sweep was repeated on the full TF-IDF features with ten restarts per k.

- **Inertia** falls steadily with no clear elbow. The original plot rises at k = 8, which happens when K-Means runs from a single start and settles on a poor solution.
- **Silhouette** stays below 0.04, so clusters overlap heavily at every k.
- **Agreement with labels** is highest at k = 4 (ARI 0.160) and similar for k = 2 to 5. Seven is not a special number.

## Comparing K-Means with the SVM

The two methods answer different questions, so "better" has no direct meaning here. The SVM learns from labels and can be scored on new lines. K-Means never sees labels and only describes the training text. On the question the original report raised, whether clusters reveal the emotions, the evidence says no.
