# 1. Data

## Source

The project uses the *Friends* part of **EmotionLines** (Hsu et al., 2018), a set of TV-script dialogues in which every utterance has an emotion label. The dataset's other part, EmotionPush chat logs, was not used.

Each record has four fields: `speaker`, `utterance`, `emotion` and `annotation`. Only the utterance text is given to the models.

## Size and splits

The dataset's authors supply the splits, and whole dialogues are kept together.

| Split | Dialogues | Utterances | Speakers |
|---|---|---|---|
| Training | 720 | 10,561 | 264 |
| Development | 80 | 1,178 | 48 |
| Test | 200 | 2,764 | 101 |
| **Total** | **1,000** | **14,503** | |

These counts match the paper's.

## Labels

![Share of training utterances by label](../figures/label_distribution.png)

| Label | Training | Development | Test |
|---|---|---|---|
| neutral | 4,752 (45.0%) | 491 (41.7%) | 1,287 (46.6%) |
| non-neutral | 2,017 (19.1%) | 214 (18.2%) | 541 (19.6%) |
| joy | 1,283 (12.1%) | 123 (10.4%) | 304 (11.0%) |
| surprise | 1,220 (11.6%) | 151 (12.8%) | 286 (10.3%) |
| anger | 513 (4.9%) | 85 (7.2%) | 161 (5.8%) |
| sadness | 351 (3.3%) | 62 (5.3%) | 85 (3.1%) |
| disgust | 240 (2.3%) | 23 (2.0%) | 68 (2.5%) |
| fear | 185 (1.8%) | 29 (2.5%) | 32 (1.2%) |

Neutral has about 26 times as many training lines as fear. With only 32 fear lines in the test split, scores for that label are very uncertain.

## How labels were made

Five crowd workers voted on each line after reading the whole dialogue. In all 14,503 rows, the label equals the emotion with at least three votes, or `non-neutral` if none has three. The paper describes the second case slightly differently, as more than two different emotions being voted for.

- The authors report a Fleiss' kappa of 33.83% for this part, so agreement between people is limited.
- All five annotators agreed on only 20.4% of training lines (2,156).
- Annotators saw the conversation, but the models here see one line at a time. Some labels therefore depend on information the models never receive.

## Quality checks

| Check | Finding |
|---|---|
| Missing or blank utterances | None |
| Text encoding | Windows-1252 punctuation stored as control characters, mostly apostrophes; see [preprocessing](02-preprocessing.md) |
| Repeated lines in training | 1,573 rows repeat an earlier line, ignoring case and punctuation |
| Same text, different labels | 171 distinct texts in training carry more than one label |

Short lines such as "Yeah." or "Oh my God!" can suit several emotions, which explains many of the conflicts.

## Overlap between training and test

| Check on the test split | Result |
|---|---|
| Dialogues identical to a training dialogue | 0 |
| Lines whose text also appears in training | 480 (17.4%) |
| ...of which have five or more words | 14 |
| Lines spoken by a character also in training | 95.9% |

The repeated text is nearly all short, common phrases. The speaker overlap matters more: six main characters speak 82.8% of test lines. The scores therefore describe *this show*, and say nothing about new speakers, other shows or everyday conversation. The official splits were kept so that results stay comparable with the original project.

## Licence and sharing

- The organisers of the EmotionX 2019 challenge state that EmotionLines is under [CC BY-NC-ND 4.0](https://sites.google.com/view/emotionx2019/datasets): credit required, non-commercial use only, no sharing of modified versions.
- The dialogue comes from a commercial TV series, whose script rights that licence may not cover.
- The dataset's official page was unavailable when checked on 1 January 2027, so its own terms could not be confirmed.

This repository therefore contains no dataset files, dialogue lines or trained models. Example sentences in the documents were written for this project.

## Reference

Hsu, C.-C., Chen, S.-Y., Kuo, C.-C., Huang, T.-H., & Ku, L.-W. (2018). [EmotionLines: An Emotion Corpus of Multi-Party Conversations](https://aclanthology.org/L18-1252/). *LREC 2018*.
