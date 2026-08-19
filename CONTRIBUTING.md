# Contributing

## Setup

```bash
python -m pip install -e ".[dev,notebooks]"   # or: make install
make check                                    # lint + tests, should pass on a clean checkout
```

## How the pipeline fits together

```
data/raw/sentimentdataset.csv
  │  data.load_raw
  ▼
cleaning.clean_dataset ──────────────► data/processed/sentiment_clean.csv
  │                                        │
  │  models.make_split                     │  plots.generate_eda_figures
  ▼                                        ▼
features.build_features              reports/figures/*.png
  │
  │  models.train_models
  ▼
evaluation.write_reports ────────────► reports/{model_comparison.csv,metrics.json}
```

Each stage is a plain function over a DataFrame, and `cli.py` only wires them
together. Add logic to the module, not to the CLI.

## Common tasks

**Extend the label taxonomy.** Add the normalized label (lower case, no
punctuation or digits) to `POSITIVE_LABELS`, `NEGATIVE_LABELS` or
`NEUTRAL_LABELS` in `src/social_sentiment/sentiment_labels.py`. A label may only
appear in one set; the module raises on import if it appears in two.
`social-sentiment clean` lists anything still unmapped in
`reports/unmapped_sentiments.csv`.

**Add a cleaning step.** Write a function that takes and returns a DataFrame,
add it to the `.pipe(...)` chain in `clean_dataset`, and cover it in
`tests/test_cleaning.py` using the `raw_sample` fixture.

**Add a model.** Write a builder returning an unfitted estimator and register it
in `MODEL_BUILDERS` in `models.py`. It is then available to
`social-sentiment train --models <name>` and to the tests automatically. Models
must accept the non-negative dense matrix that `build_features` produces, since
multinomial naive Bayes shares it.

**Add a figure.** Write a `plot_*(df, figures_dir) -> Path` function in
`plots.py` and add it to `EDA_PLOTS`. Save through `_save` so DPI and layout stay
consistent. `reports/figures/` is git-ignored; the handful of figures embedded in
the README and `docs/findings.md` live in `docs/images/` and are refreshed with
`make docs-figures` after a full run.

## Conventions

- Line length 100, enforced by `ruff format`. Run `make format` before pushing.
- Type hints on public functions; `from __future__ import annotations` at the top
  of every module.
- Randomness goes through `config.RANDOM_STATE` so runs stay reproducible.
- Never fit a transformer on data that includes the test split. `make_split`
  fits TF-IDF and the label encoders on the training rows and reuses them for the
  test rows.
- Do not add hashtags to the feature matrix: they contain the label for 72% of
  posts (see [docs/findings.md](docs/findings.md)).
- Claims in `docs/findings.md` should be reproducible from a command in the repo.

## Tests

```bash
pytest                      # everything
pytest -m "not slow"        # skip the full model zoo
pytest --cov=social_sentiment --cov-report=term-missing
```

Tests that need the real dataset use the session-scoped `real_raw` / `real_clean`
fixtures, which skip cleanly when `data/raw/` is absent. Prefer the small
hand-written `raw_sample` fixture for cleaning behaviour.

## Notebooks

`notebooks/` is an archive of the original exploratory work and is excluded from
linting. Port new analysis into the package instead of adding notebooks; if you
do commit one, clear its outputs first.
