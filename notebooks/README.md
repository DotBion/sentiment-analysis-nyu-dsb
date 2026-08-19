# Notebooks

These are the original Colab notebooks, kept as the record of the exploratory
work that led to the package in `src/social_sentiment/`. They are **not** the
maintained implementation and are excluded from linting and CI.

| Notebook | Content |
| --- | --- |
| `01_data_exploration.ipynb` | First pass over the raw export: shapes, dtypes, value counts, a correlation heatmap |
| `02_cleaning_and_eda.ipynb` | Cleaning, the sentiment taxonomy, and the EDA figures |
| `03_modeling.ipynb` | Everything in 02, plus the classifiers, SMOTE, the SVM grid search, a Plotly choropleth animation, and a likes regression |

Notebooks 02 and 03 overlap heavily — 03 is a superset — which is one reason the
analysis was consolidated into a package.

## Reproducing them

`02_cleaning_and_eda.ipynb` reads `../data/raw/sentimentdataset.csv` and runs
from this directory. The two Colab notebooks read from `/content/` or a signed
Kaggle URL that has since expired; point them at `../data/raw/` to run them
locally.

```bash
pip install -e ".[notebooks]"   # from the repository root
jupyter lab notebooks
```

## What the package changed

The port kept the analysis and fixed the following:

- **TF-IDF was fitted on the whole dataset before splitting**, leaking test
  vocabulary into training. `models.make_split` splits first and fits the
  vectorizer on the training rows only.
- **One `LabelEncoder` was refit across several columns**, so only the last
  column's `classes_` survived. `features.build_features` keeps one encoder per
  column.
- **The class order in the reports was wrong.** `LabelEncoder` sorts
  alphabetically, making 0 = negative, 1 = neutral, 2 = positive; the notebook's
  final summary table labelled them 0 = Neutral, 1 = Negative, 2 = Positive, so
  its per-class metrics were attributed to the wrong classes. The order is now
  pinned in `config.SENTIMENT_CLASSES` and carried into every report.
- **`boredom` and `reflection` appeared twice** in the flat sentiment dict, under
  different classes; the later entry silently won. Labels now live in one set per
  class and a duplicate raises on import.
- **`df['Text'].replace(r'\W', ' ')` was a no-op** — no `regex=True`, and
  `Series.replace` matches whole values. Text is normalized in
  `cleaning.trim_text`.
- **The retweets chart plotted the likes data** (`sns.barplot(x=likes_per_tag...)`
  under a retweets title). `plots.plot_hashtag_engagement` draws both metrics
  from one frame.
- **Hashtag engagement averages included tags used once**, so the leaderboard was
  a list of individual posts. A minimum of three posts per tag is now required.
- **Rows whose label was outside the taxonomy reached the model** as NaN.
  `clean_dataset` drops them and reports what was dropped.
