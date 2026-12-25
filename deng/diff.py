"""Word-level transcript diff and display formatting helpers."""

from __future__ import annotations

import difflib
from dataclasses import dataclass


@dataclass(frozen=True)
class WordDiff:
    changes: int
    removed: list[str]
    added: list[str]


def diff_words(raw: str, corrected: str, sample_limit: int = 12) -> WordDiff:
    """Compute a word diff between raw prediction and edited correction."""
    before = raw.split()
    after = corrected.split()
    matcher = difflib.SequenceMatcher(None, before, after, autojunk=False)

    removed: list[str] = []
    added: list[str] = []
    removed_count = 0
    added_count = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("delete", "replace"):
            for word in before[i1:i2]:
                removed_count += 1
                if len(removed) < sample_limit:
                    removed.append(word)
        if tag in ("insert", "replace"):
            for word in after[j1:j2]:
                added_count += 1
                if len(added) < sample_limit:
                    added.append(word)

    return WordDiff(
        changes=max(removed_count, added_count),
        removed=removed,
        added=added,
    )


def format_clock(seconds: float) -> str:
    """Format elapsed seconds as LTR M:SS.s."""
    safe = max(0.0, float(seconds))
    minutes = int(safe // 60)
    remainder = safe - minutes * 60
    return f"{minutes}:{remainder:04.1f}"


def format_take(take_id: int) -> str:
    """Format a take counter as a zero-padded 4-digit identifier."""
    return f"{max(0, int(take_id)):04d}"
