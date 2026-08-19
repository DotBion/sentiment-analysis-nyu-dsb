"""Every EDA and results figure, each saved to ``reports/figures``.

Matplotlib runs on the non-interactive Agg backend so the same code produces
identical files in a notebook, a terminal and CI.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .cleaning import explode_hashtags
from .config import SENTIMENT_CLASSES
from .evaluation import ModelResult, comparison_table

FIGURE_DPI = 130
PALETTE = {"negative": "#d1495b", "neutral": "#8d99ae", "positive": "#2a9d8f"}

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig: plt.Figure, figures_dir: Path, name: str) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / name
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_raw_sentiment_distribution(df: pd.DataFrame, figures_dir: Path, top_n: int = 15) -> Path:
    """The most common raw emotion labels, before they are grouped."""
    order = df["Sentiment"].value_counts().index[:top_n]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.countplot(y="Sentiment", data=df, order=order, color="#457b9d", ax=ax)
    ax.set(title=f"Top {top_n} raw sentiment labels", xlabel="Posts", ylabel="")
    return _save(fig, figures_dir, "raw_sentiment_distribution.png")


def plot_sentiment_distribution(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Class balance after grouping into negative/neutral/positive."""
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(
        data=df,
        x="Sentiment_grouped",
        order=SENTIMENT_CLASSES,
        palette=PALETTE,
        hue="Sentiment_grouped",
        legend=False,
        ax=ax,
    )
    total = len(df)
    for container in ax.containers:
        ax.bar_label(container, labels=[f"{v.get_height() / total:.0%}" for v in container])
    ax.set(title="Grouped sentiment distribution", xlabel="", ylabel="Posts")
    return _save(fig, figures_dir, "sentiment_distribution.png")


def plot_sentiment_by_hour(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Sentiment share by hour of day, above the post count that backs each bar.

    Stacked bars rather than an area chart, and a volume panel underneath:
    hours 00-06 hold seven posts between them, so their shares are single posts
    and should not be read as a trend.
    """
    hours = range(24)
    counts = (
        pd.crosstab(df["Hour"], df["Sentiment_grouped"])
        .reindex(index=hours, columns=list(SENTIMENT_CLASSES))
        .fillna(0)
    )
    share = counts.div(counts.sum(axis=1), axis=0)
    colors = [PALETTE[name] for name in SENTIMENT_CLASSES]

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, height_ratios=[3, 1], layout="constrained"
    )
    share.plot(kind="bar", stacked=True, color=colors, width=0.85, ax=top, legend=False)
    top.set(title="Sentiment by hour of day", ylabel="Share of posts", ylim=(0, 1))
    top.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")

    counts.sum(axis=1).plot(kind="bar", color="#495057", width=0.85, ax=bottom)
    bottom.set(xlabel="Hour", ylabel="Posts")
    bottom.tick_params(axis="x", rotation=0)
    return _save(fig, figures_dir, "sentiment_by_hour.png")


def plot_engagement_by_sentiment(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Mean likes and retweets per sentiment class."""
    engagement = (
        df.groupby("Sentiment_grouped")[["Likes", "Retweets"]]
        .mean()
        .reindex(list(SENTIMENT_CLASSES))
        .reset_index()
        .melt(id_vars="Sentiment_grouped", var_name="Metric", value_name="Mean")
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=engagement, x="Sentiment_grouped", y="Mean", hue="Metric", ax=ax)
    ax.set(title="Average engagement per sentiment", xlabel="", ylabel="Mean count")
    return _save(fig, figures_dir, "engagement_by_sentiment.png")


def plot_sentiment_by_platform(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Sentiment mix per platform."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(
        data=df,
        y="Platform",
        hue="Sentiment_grouped",
        hue_order=SENTIMENT_CLASSES,
        palette=PALETTE,
        ax=ax,
    )
    ax.set(title="Sentiment across platforms", xlabel="Posts", ylabel="")
    ax.legend(title="Sentiment")
    return _save(fig, figures_dir, "sentiment_by_platform.png")


def plot_sentiment_by_country(df: pd.DataFrame, figures_dir: Path, top_n: int = 10) -> Path:
    """Sentiment mix for the most represented countries."""
    top_countries = df["Country"].value_counts().head(top_n).index
    subset = df[df["Country"].isin(top_countries)]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.countplot(
        data=subset,
        y="Country",
        order=top_countries,
        hue="Sentiment_grouped",
        hue_order=SENTIMENT_CLASSES,
        palette=PALETTE,
        ax=ax,
    )
    ax.set(title=f"Sentiment by country (top {top_n})", xlabel="Posts", ylabel="")
    ax.legend(title="Sentiment")
    return _save(fig, figures_dir, "sentiment_by_country.png")


def plot_top_hashtags(df: pd.DataFrame, figures_dir: Path, top_n: int = 20) -> Path:
    """Most frequently used hashtags."""
    tags = explode_hashtags(df)["Hashtag"].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.barplot(x=tags.to_numpy(), y=tags.index.tolist(), color="#457b9d", ax=ax)
    ax.set(title=f"Top {top_n} hashtags", xlabel="Posts", ylabel="")
    return _save(fig, figures_dir, "top_hashtags.png")


def plot_hashtag_engagement(df: pd.DataFrame, figures_dir: Path, top_n: int = 15) -> Path:
    """Hashtags with the highest average engagement, among those used repeatedly.

    Restricted to tags with at least three posts: a one-post tag simply inherits
    that post's like count, which is what made the notebook's version noise.
    """
    tags = explode_hashtags(df)
    stats = tags.groupby("Hashtag").agg(
        posts=("Hashtag", "size"), likes=("Likes", "mean"), retweets=("Retweets", "mean")
    )
    stats = stats[stats["posts"] >= 3].nlargest(top_n, "likes").reset_index()
    long = stats.melt(
        id_vars=["Hashtag", "posts"],
        value_vars=["likes", "retweets"],
        var_name="Metric",
        value_name="Mean",
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.barplot(data=long, x="Mean", y="Hashtag", hue="Metric", ax=ax)
    ax.set(
        title=f"Top {top_n} hashtags by average likes (>=3 posts)",
        xlabel="Mean count",
        ylabel="",
    )
    return _save(fig, figures_dir, "hashtag_engagement.png")


def plot_hashtag_wordcloud(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Word cloud over all hashtag tokens."""
    from wordcloud import WordCloud

    text = " ".join(explode_hashtags(df)["Hashtag"].tolist())
    cloud = WordCloud(width=1200, height=600, background_color="white").generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Hashtag word cloud")
    return _save(fig, figures_dir, "hashtag_wordcloud.png")


def plot_engagement_correlation(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Correlation between the numeric engagement and time columns."""
    numeric = df[["Likes", "Retweets", "Hour", "Month", "Day"]].astype("float64")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation of numeric features")
    return _save(fig, figures_dir, "engagement_correlation.png")


def plot_model_comparison(
    results: list[ModelResult], figures_dir: Path, baseline: float | None = None
) -> Path:
    """Test accuracy and macro F1 side by side, against the majority-class baseline."""
    table = comparison_table(results).melt(
        id_vars="model",
        value_vars=["test_accuracy", "macro_f1"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=table, x="Score", y="model", hue="Metric", ax=ax)
    if baseline is not None:
        ax.axvline(baseline, color="#212529", linestyle="--", linewidth=1.2)
        ax.text(
            baseline + 0.01,
            ax.get_ylim()[1],
            f"majority baseline {baseline:.2f}",
            va="top",
            fontsize=9,
        )
    ax.set(title="Model comparison", xlabel="Score", ylabel="", xlim=(0, 1))
    return _save(fig, figures_dir, "model_comparison.png")


def plot_feature_importance(importances: pd.DataFrame, figures_dir: Path, model_name: str) -> Path:
    """Top features for a tree-based or linear model."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=importances, x="importance", y="feature", color="#457b9d", ax=ax)
    ax.set(title=f"Top features ({model_name})", xlabel="Importance", ylabel="")
    return _save(fig, figures_dir, "feature_importance.png")


EDA_PLOTS = (
    plot_raw_sentiment_distribution,
    plot_sentiment_distribution,
    plot_sentiment_by_hour,
    plot_engagement_by_sentiment,
    plot_sentiment_by_platform,
    plot_sentiment_by_country,
    plot_top_hashtags,
    plot_hashtag_engagement,
    plot_hashtag_wordcloud,
    plot_engagement_correlation,
)


def generate_eda_figures(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Render every EDA figure and return the paths written."""
    return [plot(df, figures_dir) for plot in EDA_PLOTS]
