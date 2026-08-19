# Findings

Numbers below come from `social-sentiment all` on the 707-row cleaned dataset
with `--random-state 42`. Regenerate them with `make all`; the full set of
figures lands in `reports/figures/`, and `make docs-figures` refreshes the few
embedded here.

## 1. The dataset leaks its own label

This is the headline result, and it reframes everything else.

| Where the sentiment label appears | Share of posts |
| --- | --- |
| Verbatim in the post text | 57% |
| In the post's hashtags | 72% |

"Feeling grateful for the little things." is labelled `Gratitude` and tagged
`#Gratitude`. A classifier does not need to understand the sentence; it needs to
spot the word. Masking every emotion term in the taxonomy from the text
(`social-sentiment train --mask-label-terms`) quantifies the effect:

| | Best test accuracy | Best macro F1 |
| --- | --- | --- |
| Text as-is | 0.831 | 0.699 |
| Emotion words masked | 0.711 | 0.498 |
| Majority-class baseline | 0.592 | 0.248 |

So of the 24 points the best model gains over the baseline, about half come from
reading the label off the post. The masked run is the honest estimate of what
the remaining wording plus the metadata is worth.

Hashtags are deliberately excluded from the feature matrix for the same reason.

## 2. Sentiment is 59% positive, and `neutral` is the hard class

| Class | Posts | Share |
| --- | --- | --- |
| positive | 417 | 59.0% |
| negative | 204 | 28.9% |
| neutral | 86 | 12.2% |

Every model handles the imbalance the same way: it mostly declines to predict
`neutral`. That is why macro F1 sits ~13 points below accuracy for the best
model, and why accuracy alone is a misleading headline for this dataset.
SMOTE oversampling trades a little accuracy for recall on the minority classes,
lifting logistic regression from 0.591 to 0.669 macro F1.

## 3. Likes and retweets are the same variable

Their correlation is **0.998**. Mean engagement rises slightly with sentiment
(negative 36.2 likes, neutral 41.4, positive 46.7), but there is no distribution
to speak of: the retweets-to-likes ratio is 0.50 at the median and stays within
0.49-0.51 for 80% of posts. Predicting
`Likes` from a feature set that includes `Retweets` -- as the original notebook's
regression did -- is arithmetic, not modelling. Treat either column as a single
"engagement" signal and drop the other.

## 4. Platform makes no difference

| Platform | negative | neutral | positive |
| --- | --- | --- | --- |
| Facebook | 28.7% | 12.6% | 58.7% |
| Instagram | 28.1% | 11.2% | 60.6% |
| Twitter | 29.8% | 12.8% | 57.4% |

The three platforms are within 3 points of each other on every class, on ~230
posts each. The project brief asked how emotions differ by platform; on this
data, the answer is that they do not. `Platform` stays in the feature matrix
mainly to show it contributes almost nothing.

## 5. Hashtags are too sparse to rank by engagement

1,414 hashtag mentions spread over **975 distinct tags**, and 82% of tags are
used exactly once. A "top hashtags by average likes" chart built on all tags is
therefore a chart of individual posts. `plot_hashtag_engagement` requires at
least three posts per tag before ranking, which leaves 90 tags to compare.
The most frequent tags (`#serenity`, `#excitement`, `#gratitude`, `#despair`)
are emotion names, which is finding 1 again.

## 6. Geography and time are mostly sample-size artefacts

![Sentiment by hour of day](images/sentiment_by_hour.png)


Five countries (USA, UK, Canada, Australia, India) hold 591 of 707 posts; the
remaining 27 countries average 4 posts each, so per-country sentiment rates for
the tail are noise. The same applies to the hour-of-day charts: hours 00-06 hold
7 posts in total, and the 100% positive rate at 05:00 is a single post. Posting
concentrates between 14:00 and 20:00, and 287 of 707 posts fall in 2023.

## Model comparison

Default run, no SMOTE, no masking, 565 train / 142 test rows, 1,006 features
(1,000 TF-IDF terms + 6 metadata columns):

| Model | Train acc | Test acc | Macro F1 | Weighted F1 | Overfit gap |
| --- | --- | --- | --- | --- | --- |
| linear_svm | 0.958 | **0.831** | 0.699 | 0.808 | 0.127 |
| stacking | 1.000 | 0.803 | 0.673 | 0.782 | 0.197 |
| logistic_regression | 0.904 | 0.768 | 0.591 | 0.730 | 0.137 |
| random_forest | 1.000 | 0.754 | 0.622 | 0.726 | 0.247 |
| xgboost | 0.998 | 0.739 | 0.606 | 0.716 | 0.259 |
| naive_bayes | 0.699 | 0.641 | 0.351 | 0.539 | 0.058 |

Reading it:

- A **linear SVM on TF-IDF wins**, which is the usual outcome for a few hundred
  short documents. The stacking ensemble memorises the training set perfectly
  and does not beat its own best member on the test set -- on 565 rows the
  meta-learner has nothing left to learn from.
- The tree models show the widest train/test gaps (0.25-0.26). With 1,000 sparse
  TF-IDF columns and 565 rows they have ample room to memorise.
- Naive Bayes is the only model that does not overfit, and it is also the only
  one that loses to the baseline on macro F1.
- These are single-split numbers on 142 test rows, so one post is worth 0.7
  accuracy points. Differences under ~5 points should not be read as real. Cross
  validation would be the fix, and is the main gap left in the pipeline.

### Which features the models use

![Top features by random forest importance](images/feature_importance.png)

`reports/feature_importance.csv` and `reports/figures/feature_importance.png`
rank the random forest's inputs. Two things stand out:

- **`Retweets` is the single most important feature**, at roughly five times the
  weight of the next one. A metadata column beats all 1,000 text terms at
  guessing sentiment, because engagement rises with positivity (finding 3).
- **The rest of the top 20 is emotion vocabulary** — `despair`, `curiosity`,
  `lost`, `acceptance`, `overwhelmed`, `nostalgia`, `bitter`, `disappointment`,
  `loneliness`, `calmness`. These are label names, not sentiment-bearing phrases,
  which is finding 1 visible at the feature level.

Genuine sentiment cues (`life`, `echoes`, `shattered`, `finding`) do appear, but
below the leaked terms.

## What would actually improve the model

1. Cross-validated scores with confidence intervals, instead of one split.
2. Drop the leaked emotion terms by default and report the masked numbers as the
   headline.
3. A sentence-embedding baseline (e.g. `sentence-transformers`) against TF-IDF;
   with 707 short posts, pretrained semantics should beat bag-of-words.
4. Class weights (`class_weight="balanced"`) alongside SMOTE, which is cheaper
   and often works as well.
5. A different dataset. The ceiling here is set by the data being synthetic, not
   by the model.
