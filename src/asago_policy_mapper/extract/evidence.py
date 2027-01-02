"""Verify extracted evidence quotes against source chunk windows (exact, normalized, or not_found)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Literal

VerificationStatus = Literal["verified", "normalized", "not_found"]

# Zero-width characters removed during normalization so invisible PDF marks do not split words.
_ZERO_WIDTH_TABLE = str.maketrans("", "", "\u00ad\u200b\u200c\u200d\ufeff")

# Punctuation straightened for the normalized tier. U+2011 never survives
# NFKC (it folds to U+2010), but keeping the pair documents the intent.
_CURLY_TABLE = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "«": '"',
        "»": '"',
        "—": "-",
        "–": "-",
        "−": "-",
        "\u2010": "-",
        "\u2011": "-",
    }
)


def normalize(text: str) -> str:
    """NFKC-normalize, join line-wrap hyphens, strip zero-width chars, straighten punctuation, collapse spaces."""
    text = unicodedata.normalize("NFKC", text)
    # Soft hyphen before line break is a wrap: delete before zero-width removal joins halves cleanly.
    text = re.sub(r"\u00ad\r?\n", "", text).translate(_ZERO_WIDTH_TABLE)
    # Hyphen/U+2010 before line break is a wrap: run after zero-width deletion, before dash straightening.
    text = re.sub(r"[\-\u2010]\r?\n", "", text).translate(_CURLY_TABLE)
    return re.sub(r"\s+", " ", text).lower().strip()


def _match_in_windows(
    needle: str,
    windows: Sequence[tuple[int, str]],
    preferred_index: int | None,
    *,
    exact: bool,
) -> int | None:
    best: int | None = None
    for index, text in windows:
        haystack = text if exact else normalize(text)
        if needle not in haystack:
            continue
        if index == preferred_index:
            return index
        if best is None or index < best:
            best = index
    return best


def locate_quote(
    quote: str,
    windows: Sequence[tuple[int, str]],
    preferred_index: int | None = None,
) -> tuple[VerificationStatus, int | None]:
    """Locate ``quote`` in ``(chunk_index, text)`` windows: exact beats normalized; preferred beats earliest."""
    exact_hit = _match_in_windows(quote, windows, preferred_index, exact=True)
    if exact_hit is not None:
        return "verified", exact_hit

    normalized_quote = normalize(quote)
    if not normalized_quote:
        return "not_found", None
    normalized_hit = _match_in_windows(normalized_quote, windows, preferred_index, exact=False)
    if normalized_hit is not None:
        return "normalized", normalized_hit

    return "not_found", None
