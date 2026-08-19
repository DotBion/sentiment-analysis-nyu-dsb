"""Command line entry point: ``social-sentiment {clean,eda,train,all}``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .config import PATHS, RANDOM_STATE, TEST_SIZE, TFIDF_MAX_FEATURES, Paths
from .models import DEFAULT_MODELS

LOG_FORMAT = "%(levelname)s %(message)s"
log = logging.getLogger("social_sentiment")


def _paths(args: argparse.Namespace) -> Paths:
    return Paths(root=Path(args.root).resolve()) if args.root else PATHS


def cmd_clean(args: argparse.Namespace) -> int:
    from .cleaning import clean_dataset, unmapped_sentiments
    from .data import load_raw, save_clean

    paths = _paths(args)
    raw = load_raw(args.input or paths.raw_dataset)
    log.info("loaded %d raw rows from %s", len(raw), args.input or paths.raw_dataset)

    audit = clean_dataset(raw, drop_unmapped=False)
    unmapped = unmapped_sentiments(audit)
    if not unmapped.empty:
        paths.reports.mkdir(parents=True, exist_ok=True)
        unmapped_path = paths.reports / "unmapped_sentiments.csv"
        unmapped.rename("posts").to_csv(unmapped_path, index_label="sentiment")
        log.warning(
            "%d posts use %d labels missing from the taxonomy; listed in %s",
            int(audit["Sentiment_grouped"].isna().sum()),
            len(unmapped),
            unmapped_path,
        )

    cleaned = audit if args.keep_unmapped else audit[audit["Sentiment_grouped"].notna()]
    cleaned = cleaned.reset_index(drop=True)
    output = save_clean(cleaned, args.output or paths.clean_dataset)
    log.info("wrote %d clean rows to %s", len(cleaned), output)
    log.info(
        "class balance: %s",
        cleaned["Sentiment_grouped"].value_counts().to_dict(),
    )
    return 0


def cmd_eda(args: argparse.Namespace) -> int:
    from .data import load_clean
    from .plots import generate_eda_figures

    paths = _paths(args)
    df = load_clean(args.input or paths.clean_dataset)
    paths.ensure_output_dirs()
    written = generate_eda_figures(df, paths.figures)
    for path in written:
        log.info("wrote %s", path.relative_to(paths.root))
    log.info("%d figures in %s", len(written), paths.figures)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .data import load_clean
    from .evaluation import comparison_table, feature_importance_table, write_reports
    from .models import make_split, train_models, tune_svm
    from .plots import plot_feature_importance, plot_model_comparison

    paths = _paths(args)
    paths.ensure_output_dirs()
    df = load_clean(args.input or paths.clean_dataset)

    split = make_split(
        df,
        test_size=args.test_size,
        random_state=args.random_state,
        max_features=args.max_features,
        mask_label_terms=args.mask_label_terms,
    )
    if args.mask_label_terms:
        log.info("masking emotion words in the post text, so the label cannot be read off it")
    log.info(
        "%d train / %d test rows, %d features (%d TF-IDF terms)",
        len(split.y_train),
        len(split.y_test),
        split.X_train.shape[1],
        split.bundle.n_text_features,
    )
    log.info("training class balance: %s", split.class_distribution().to_dict())
    baseline = split.majority_baseline()
    log.info("majority-class baseline on the test rows: %.4f", baseline)
    if args.smote:
        log.info("balancing the training set with SMOTE")

    fitted, results = train_models(split, tuple(args.models), use_smote=args.smote)

    if args.tune:
        log.info("grid-searching the SVM (this is the slow part)")
        search, tuned = tune_svm(split)
        fitted["linear_svm_tuned"] = search.best_estimator_
        results.append(tuned)
        log.info("best SVM params: %s", search.best_params_)

    table = comparison_table(results)
    print()
    print(table.to_string(index=False))
    print()

    written = write_reports(results, split.class_names, paths.reports)
    for label, path in written.items():
        log.info("wrote %s report to %s", label, path.relative_to(paths.root))

    plot_model_comparison(results, paths.figures, baseline=baseline)
    best_tree = fitted.get("random_forest") or fitted.get("xgboost")
    if best_tree is not None:
        importances = feature_importance_table(best_tree, split.feature_names, top_n=20)
        if importances is not None:
            plot_feature_importance(importances, paths.figures, "random_forest")
            importances.to_csv(paths.reports / "feature_importance.csv", index=False)
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    for step in (cmd_clean, cmd_eda, cmd_train):
        code = step(args)
        if code != 0:
            return code
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="social-sentiment",
        description="Clean, explore and model the social media sentiment dataset.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--root", help="project root; defaults to the installed package's repo")
    parser.add_argument("-q", "--quiet", action="store_true", help="only report warnings")

    subparsers = parser.add_subparsers(dest="command", required=True)

    clean = subparsers.add_parser("clean", help="build data/processed/sentiment_clean.csv")
    clean.add_argument("-i", "--input", help="raw CSV path")
    clean.add_argument("-o", "--output", help="cleaned CSV path")
    clean.add_argument(
        "--keep-unmapped",
        action="store_true",
        help="keep posts whose sentiment label is not in the taxonomy",
    )
    clean.set_defaults(func=cmd_clean)

    eda = subparsers.add_parser("eda", help="write the EDA figures to reports/figures")
    eda.add_argument("-i", "--input", help="cleaned CSV path")
    eda.set_defaults(func=cmd_eda)

    train = subparsers.add_parser("train", help="train the models and write reports")
    train.add_argument("-i", "--input", help="cleaned CSV path")
    train.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        choices=list(DEFAULT_MODELS),
        metavar="NAME",
        help=f"models to train (default: all of {', '.join(DEFAULT_MODELS)})",
    )
    train.add_argument("--smote", action="store_true", help="oversample minority classes")
    train.add_argument("--tune", action="store_true", help="grid-search the SVM as well")
    train.add_argument(
        "--mask-label-terms",
        action="store_true",
        help="drop emotion words from the text to measure the label leakage (see docs/findings.md)",
    )
    train.add_argument("--test-size", type=float, default=TEST_SIZE)
    train.add_argument("--max-features", type=int, default=TFIDF_MAX_FEATURES)
    train.add_argument("--random-state", type=int, default=RANDOM_STATE)
    train.set_defaults(func=cmd_train)

    run_all = subparsers.add_parser("all", help="clean, then eda, then train")
    run_all.add_argument("--smote", action="store_true")
    run_all.add_argument("--tune", action="store_true")
    run_all.add_argument("--mask-label-terms", action="store_true")
    run_all.add_argument("--keep-unmapped", action="store_true")
    run_all.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        choices=list(DEFAULT_MODELS),
        metavar="NAME",
    )
    run_all.add_argument("--test-size", type=float, default=TEST_SIZE)
    run_all.add_argument("--max-features", type=int, default=TFIDF_MAX_FEATURES)
    run_all.add_argument("--random-state", type=int, default=RANDOM_STATE)
    run_all.set_defaults(func=cmd_all, input=None, output=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO, format=LOG_FORMAT, stream=sys.stderr
    )
    pd.set_option("display.width", 120)
    try:
        return int(args.func(args))
    except FileNotFoundError as error:
        log.error("%s", error)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
