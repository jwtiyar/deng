"""Inference-only Sorani Unicode and common dev-term cleanup."""

import re

TECH_TERM_REPLACEMENTS = {
    "ئەی پی ئای": "API",
    "ئەیپی ئایی": "API",
    "ئەیپی ئای": "API",
    "ئەپی ئای": "API",
    "کۆمیت": "commit",
    "کۆمێت": "commit",
    "کۆمید": "commit",
    "پرۆمپت": "prompt",
    "پڕۆمپت": "prompt",
    "مۆدێل": "model",
    "چات": "chat",
    "کۆد": "code",
    "فایل": "file",
    "سکریپت": "script",
    "سکڕیپت": "script",
}

_TECH_TERM_PATTERN = re.compile(
    r"(?<!\w)("
    + "|".join(
        re.escape(key)
        for key in sorted(TECH_TERM_REPLACEMENTS, key=len, reverse=True)
    )
    + r")(?!\w)"
)
_WORD_INITIAL_HEH = re.compile(r"(?<!\w)\u0647")
_PRE_VOWEL_HEH = re.compile(r"\u0647(?=[\u06d5\u0627\u06c6\u0648\u06ce\u06cc])")
_WORD_FINAL_HEH = re.compile(r"\u0647(?!\w)")


def normalize_kurdish(text: str) -> str:
    text = text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")
    text = text.replace("\u0640", "")
    text = re.sub(r"[\u064b-\u0652]", "", text)
    text = " ".join(text.split())
    text = _WORD_INITIAL_HEH.sub("\u06be", text)
    text = _PRE_VOWEL_HEH.sub("\u06be", text)
    return _WORD_FINAL_HEH.sub("\u06d5", text)


def clean_transcript(text: str) -> str:
    normalized = normalize_kurdish(text)
    return _TECH_TERM_PATTERN.sub(
        lambda match: TECH_TERM_REPLACEMENTS[match.group(0)],
        normalized,
    )
