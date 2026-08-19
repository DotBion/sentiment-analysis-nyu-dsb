"""Sentiment and engagement analysis of a social media post dataset.

The high-level entry points are:

* :func:`social_sentiment.data.load_raw` / :func:`social_sentiment.data.load_clean`
* :func:`social_sentiment.cleaning.clean_dataset`
* :func:`social_sentiment.models.make_split` and :func:`social_sentiment.models.train_models`

Everything is also reachable from the command line via ``social-sentiment``.
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]
