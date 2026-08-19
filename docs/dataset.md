# Dataset

## Source

[Social Media Sentiments Analysis Dataset](https://www.kaggle.com/datasets/kashishparmar02/social-media-sentiments-analysis-dataset)
by Kashish Parmar, on Kaggle.

A copy is committed at `data/raw/sentimentdataset.csv` (167 KB) so the pipeline
runs on a fresh clone with no Kaggle credentials. To refresh it:

```bash
kaggle datasets download -d kashishparmar02/social-media-sentiments-analysis-dataset
unzip -o social-media-sentiments-analysis-dataset.zip -d data/raw
```

## Raw schema

732 rows, 15 columns. The first two columns are unnamed row counters from the
export and are dropped during cleaning.

| Column | Type | Notes |
| --- | --- | --- |
| `Unnamed: 0`, `Unnamed: 0.1` | int | Duplicated row counters; dropped |
| `Text` | str | The post body, padded with trailing spaces |
| `Sentiment` | str | 191 distinct labels, mixing polarity, emotions and phrases |
| `Timestamp` | str | `YYYY-MM-DD HH:MM:SS`, spanning 2010-05 to 2023-10 |
| `User` | str | 670 distinct handles across 707 posts, so ~1 post per user |
| `Platform` | str | Twitter, Instagram, Facebook |
| `Hashtags` | str | Space-separated `#Tags` |
| `Retweets`, `Likes` | float | Engagement counts |
| `Country` | str | 32 countries, with inconsistent spellings |
| `Year`, `Month`, `Day`, `Hour` | int | Redundant with `Timestamp` |

## Cleaned schema

`social-sentiment clean` writes `data/processed/sentiment_clean.csv` with 707
rows. Steps are in `src/social_sentiment/cleaning.py`.

| Column | Origin |
| --- | --- |
| `Text` | Trimmed, internal whitespace collapsed |
| `Sentiment` | Trimmed and title-cased |
| `Sentiment_clean` | Lower-cased, punctuation and digits removed |
| `Sentiment_grouped` | `negative` / `neutral` / `positive` from the taxonomy |
| `Platform`, `Country`, `User` | Trimmed, title-cased, aliases merged |
| `Hashtags_Clean` | Lower-cased, `#`-free, space-separated tokens |
| `Timestamp` | Parsed to datetime |
| `Year`, `Month`, `Day`, `Hour`, `DayOfWeek` | Re-derived from `Timestamp` |
| `Likes`, `Retweets` | Nullable `Int64` |

### Row count

| Stage | Rows |
| --- | --- |
| Raw export | 732 |
| After dropping posts duplicated on (`Text`, `Timestamp`, `User`) | 707 |
| After dropping labels outside the taxonomy | 707 |

The taxonomy currently covers every label in the shipped file, so nothing is
lost at the last step. A test asserts this, and `clean` writes any future
misses to `reports/unmapped_sentiments.csv`.

### Alias tables

Country: `United States`/`Usa`/`U.S.A.` &rarr; `USA`; `United Kingdom`/`Uk`/`Scotland` &rarr; `UK`;
`Can` &rarr; `Canada`; `Aus` &rarr; `Australia`.
Platform: `Fb` &rarr; `Facebook`; `Insta` &rarr; `Instagram`; `X` &rarr; `Twitter`.

## Label taxonomy

The raw `Sentiment` column is unusable as a target: most of its 191 values occur
once or twice. `src/social_sentiment/sentiment_labels.py` maps 216 normalized
labels onto three classes (115 positive, 70 negative, 31 neutral). Labels live in
one set per class so a duplicate raises at import time instead of being silently
shadowed, which is how `boredom` and `reflection` had ended up counted twice.

To extend it, add the normalized label (lower case, no punctuation) to the
matching set. `pytest tests/test_sentiment_labels.py` checks the invariants.

## Caveats

The dataset is curated rather than scraped, and it shows: post bodies are short
and templated, almost every user appears once, and the sentiment label is
usually repeated inside the post it labels. See [findings.md](findings.md) for
what that means for the model scores.
