# Social Media Sentiment Analysis

[![CI](https://github.com/DotBion/sentiment-analysis-nyu-dsb/actions/workflows/ci.yml/badge.svg)](https://github.com/DotBion/sentiment-analysis-nyu-dsb/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://docs.astral.sh/ruff/)

Sentiment and engagement analysis of 732 social media posts, from data cleaning
through to a compared set of classifiers. Built by **Team Data Busters** for
NYU Data Science Bootcamp, then refactored from notebooks into a reproducible
pipeline.

One command reproduces every number and figure in this repository:

```bash
pip install -e . && social-sentiment all
```

## What the analysis found

The dataset repeats its own sentiment label inside 57% of the posts it labels,
and puts it in the hashtags of 72% of them. Masking those emotion words drops
the best model from **0.831 to 0.711** test accuracy, against a majority-class
baseline of 0.592 — so roughly half of the apparent skill is the classifier
reading the answer off the post. A linear SVM on TF-IDF beats gradient boosting
and a stacking ensemble, `neutral` (12% of posts) is the class every model gives
up on, and likes and retweets correlate at 0.998, which makes them one variable
rather than two.

| ![Model comparison](docs/images/model_comparison.png) | ![Sentiment distribution](docs/images/sentiment_distribution.png) |
| --- | --- |
| A linear SVM on TF-IDF wins; the dashed line is the majority-class baseline. | 59% of posts are positive, and `neutral` is the class every model gives up on. |

[**docs/findings.md**](docs/findings.md) has the full write-up, the model
comparison table and what would actually improve the results.

## Quickstart

Requires Python 3.10 or newer. The dataset is committed, so nothing else is
needed.

```bash
git clone https://github.com/DotBion/sentiment-analysis-nyu-dsb.git
cd sentiment-analysis-nyu-dsb

python -m pip install -e ".[dev]"     # or: make install
social-sentiment all                  # or: make all
```

That writes:

| Path | Contents |
| --- | --- |
| `data/processed/sentiment_clean.csv` | 707 cleaned, labelled posts |
| `reports/figures/*.png` | 12 EDA and results figures |
| `reports/model_comparison.csv` | Accuracy and F1 per model |
| `reports/per_class_metrics.csv` | Precision/recall/F1 per sentiment class |
| `reports/metrics.json` | Full metrics, including model parameters |

### Commands

```bash
social-sentiment clean                          # raw CSV -> cleaned CSV
social-sentiment eda                            # EDA figures
social-sentiment train                          # train every model, write reports
social-sentiment train --models linear_svm      # just one model
social-sentiment train --smote                  # oversample minority classes
social-sentiment train --mask-label-terms       # measure the label leakage
social-sentiment train --tune                   # grid-search the SVM (slow)
social-sentiment --help                         # everything else
```

### As a library

```python
from social_sentiment.cleaning import clean_dataset
from social_sentiment.data import load_raw
from social_sentiment.models import make_split, train_models

df = clean_dataset(load_raw())
split = make_split(df)
fitted, results = train_models(split, ("linear_svm",))

print(results[0].test_accuracy)   # 0.8310
```

## Layout

```
.
├── src/social_sentiment/     # the pipeline
│   ├── cleaning.py           # raw export -> tidy table
│   ├── sentiment_labels.py   # 216 emotion labels -> 3 classes
│   ├── features.py           # TF-IDF + encoded metadata
│   ├── models.py             # model zoo, train/test split
│   ├── evaluation.py         # metrics and report tables
│   ├── plots.py              # every figure
│   └── cli.py                # `social-sentiment`
├── tests/                    # 47 tests, run by CI
├── notebooks/                # the original exploratory notebooks
├── data/raw/                 # the Kaggle export (committed)
├── docs/                     # dataset reference, findings, embedded figures
└── assets/                   # presentation media
```

Generated files (`data/processed/`, `reports/`) are git-ignored: everything in
them comes back from `make all`.

## Method

1. **Clean** ([`cleaning.py`](src/social_sentiment/cleaning.py)) — drop the
   export's row-counter columns, collapse whitespace, merge country and platform
   spellings, re-derive the calendar columns from `Timestamp`, coerce engagement
   counts to nullable integers, and drop posts duplicated on
   (`Text`, `Timestamp`, `User`). 732 rows in, 707 out.
2. **Group labels** ([`sentiment_labels.py`](src/social_sentiment/sentiment_labels.py))
   — the raw `Sentiment` column holds 191 distinct values, most seen once or
   twice. A 216-entry taxonomy folds them into `negative` / `neutral` /
   `positive`. Coverage of the shipped file is complete, and asserted by a test.
3. **Explore** ([`plots.py`](src/social_sentiment/plots.py)) — sentiment
   distribution, hour-of-day trends, engagement by class, platform and country
   breakdowns, hashtag frequency and engagement, correlations.
4. **Model** ([`models.py`](src/social_sentiment/models.py)) — TF-IDF over the
   post text (1,000 terms) stacked with six metadata columns, then logistic
   regression, a linear SVM, random forest, multinomial naive Bayes, XGBoost and
   a stacking ensemble. Optional SMOTE balancing and SVM grid search.
5. **Evaluate** ([`evaluation.py`](src/social_sentiment/evaluation.py)) —
   accuracy, macro and weighted F1, per-class metrics, the train/test gap, and
   feature importances.

Details of every column are in [docs/dataset.md](docs/dataset.md).

## Development

```bash
make install    # editable install with dev + notebook extras
make test       # pytest
make lint       # ruff check + format --check
make check      # both
make docs-figures  # refresh the figures embedded in the docs
make reset      # delete generated data and figures
```

CI runs the linter and the test suite on Python 3.10 and 3.12, then executes the
pipeline end to end and uploads `reports/` as a build artifact.

See [CONTRIBUTING.md](CONTRIBUTING.md) for how the pieces fit together and where
to add things.

## Notebooks

The original Colab notebooks are preserved in [`notebooks/`](notebooks/) as the
record of the exploratory work. The package is the maintained implementation —
it fixes several issues the notebooks had, including TF-IDF being fitted before
the train/test split, a shared `LabelEncoder` refitted across columns, and
report legends whose class order did not match the encoded labels. See
[notebooks/README.md](notebooks/README.md).

## Data

[Social Media Sentiments Analysis Dataset](https://www.kaggle.com/datasets/kashishparmar02/social-media-sentiments-analysis-dataset)
(Kashish Parmar, Kaggle). Committed at `data/raw/sentimentdataset.csv` so the
pipeline runs offline.

## Team

Team **Data Busters**, NYU Data Science Bootcamp.

## License

[MIT](LICENSE).
