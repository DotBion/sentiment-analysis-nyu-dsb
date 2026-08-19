"""Taxonomy that collapses the dataset's 270+ raw emotion labels into 3 classes.

The raw ``Sentiment`` column mixes coarse polarity ("Positive"), named emotions
("Guilt", "Awe") and short phrases ("Thrilling Journey"). Modelling on the raw
labels is hopeless -- most labels appear once or twice -- so every label is
mapped onto ``negative`` / ``neutral`` / ``positive``.

Labels are grouped in one set per class rather than a single flat dict so an
accidental duplicate raises at import time instead of being silently shadowed.
``boredom`` and ``reflection`` were listed twice in the original notebook and
are kept in ``neutral``, which is the class that won there.
"""

from __future__ import annotations

import re

POSITIVE_LABELS = frozenset(
    {
        "accomplishment",
        "adoration",
        "adrenaline",
        "adventure",
        "affection",
        "admiration",
        "amazement",
        "amusement",
        "anticipation",
        "appreciation",
        "artisticburst",
        "awe",
        "blessed",
        "breakthrough",
        "captivation",
        "celebration",
        "celestial wonder",
        "charm",
        "colorful",
        "compassion",
        "compassionate",
        "confidence",
        "confident",
        "connection",
        "content",
        "contentment",
        "coziness",
        "creative inspiration",
        "creativity",
        "culinary adventure",
        "culinaryodyssey",
        "dazzle",
        "determination",
        "dreamchaser",
        "ecstasy",
        "elation",
        "elegance",
        "empathetic",
        "empowerment",
        "enchantment",
        "energy",
        "engagement",
        "enjoyment",
        "enthusiasm",
        "euphoria",
        "excited",
        "excitement",
        "festivejoy",
        "freedom",
        "freespirited",
        "friendship",
        "fulfillment",
        "grandeur",
        "grateful",
        "gratitude",
        "happiness",
        "happy",
        "harmony",
        "heartwarming",
        "hope",
        "hopeful",
        "hypnotic",
        "iconic",
        "imagination",
        "innerjourney",
        "inspiration",
        "inspired",
        "journey",
        "joy",
        "joy in baking",
        "joyful",
        "joyfulreunion",
        "kind",
        "kindness",
        "love",
        "marvel",
        "melodic",
        "mesmerizing",
        "mindfulness",
        "motivation",
        "natures beauty",
        "optimism",
        "overjoyed",
        "peaceful",
        "playful",
        "playfuljoy",
        "positive",
        "positivity",
        "pride",
        "proud",
        "radiance",
        "rejuvenation",
        "relief",
        "renewed effort",
        "resilience",
        "reverence",
        "romance",
        "runway creativity",
        "satisfaction",
        "serenity",
        "spark",
        "success",
        "surprise",
        "tenderness",
        "thrill",
        "thrilling journey",
        "touched",
        "triumph",
        "uplifted",
        "vibrancy",
        "whimsy",
        "winter magic",
        "wonder",
        "zest",
        "exploration",
    }
)

NEGATIVE_LABELS = frozenset(
    {
        "afraid",
        "ambivalence",
        "anger",
        "angry",
        "anxiety",
        "apprehensive",
        "bad",
        "betrayal",
        "bitter",
        "bitterness",
        "bittersweet",
        "challenge",
        "confusion",
        "darkness",
        "desolation",
        "despair",
        "desperation",
        "devastated",
        "disappointed",
        "disappointment",
        "disgust",
        "dismissive",
        "embarrassed",
        "emotionalstorm",
        "envious",
        "envy",
        "exhaustion",
        "fear",
        "fearful",
        "frustrated",
        "frustration",
        "gloomy",
        "grief",
        "guilt",
        "hate",
        "heartache",
        "heartbreak",
        "helplessness",
        "indifference",
        "intimidation",
        "irritated",
        "isolation",
        "jealous",
        "jealousy",
        "loneliness",
        "loss",
        "lost",
        "lostlove",
        "melancholy",
        "miscalculation",
        "mischievous",
        "negative",
        "numbness",
        "obstacle",
        "overwhelmed",
        "pressure",
        "regret",
        "resentment",
        "ruins",
        "sad",
        "sadness",
        "shame",
        "solitude",
        "sorrow",
        "stressed",
        "suffering",
        "suspense",
        "tired",
        "upset",
        "worried",
    }
)

NEUTRAL_LABELS = frozenset(
    {
        "acceptance",
        "arousal",
        "blank",
        "bored",
        "boredom",
        "calm",
        "calmness",
        "chill",
        "confused",
        "contemplation",
        "curiosity",
        "curious",
        "emotion",
        "envisioning history",
        "immersion",
        "intrigue",
        "mixed",
        "neutral",
        "nostalgia",
        "oceans freedom",
        "okay",
        "pensive",
        "reflection",
        "solace",
        "stillness",
        "sympathy",
        "tranquility",
        "uncertainty",
        "whispers of the past",
        "wonderment",
        "yearning",
    }
)

_LABEL_SETS = {
    "positive": POSITIVE_LABELS,
    "negative": NEGATIVE_LABELS,
    "neutral": NEUTRAL_LABELS,
}


def _build_sentiment_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for group, labels in _LABEL_SETS.items():
        for label in labels:
            if label in mapping:
                raise ValueError(
                    f"label {label!r} is claimed by both {mapping[label]!r} and {group!r}"
                )
            mapping[label] = group
    return mapping


SENTIMENT_MAP: dict[str, str] = _build_sentiment_map()

#: Individual words used by any label, e.g. ``{"thrilling", "journey", ...}``.
#: 57% of posts contain their own label verbatim and 72% carry it as a hashtag,
#: so masking these terms is the only way to see how much signal the text holds
#: on its own. See docs/findings.md.
LABEL_TERMS: frozenset[str] = frozenset(word for label in SENTIMENT_MAP for word in label.split())

_PUNCTUATION = re.compile(r"[^\w\s]")
_DIGITS = re.compile(r"\d+")


def normalize_label(label: str) -> str:
    """Lower-case a raw label and strip punctuation and digits."""
    cleaned = _PUNCTUATION.sub("", str(label).strip().lower())
    return _DIGITS.sub("", cleaned).strip()


def group_label(label: str) -> str | None:
    """Return the coarse class for a raw label, or ``None`` when unmapped."""
    return SENTIMENT_MAP.get(normalize_label(label))
