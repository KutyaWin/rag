from __future__ import annotations

import re

_MULTIPLE_SPACES = re.compile(r"[ \t]+")
_MULTIPLE_NEWLINES = re.compile(r"\n{3,}")
_TRAILING_WS = re.compile(r"[ \t]+$", re.MULTILINE)


def clean_text(text: str) -> str:
    """Basic text cleaning.

    - removes trailing whitespace from each line
    - collapses multiple spaces into one
    - collapses 3+ consecutive newlines into 2
    - strips the text
    """
    text = _TRAILING_WS.sub("", text)
    text = _MULTIPLE_SPACES.sub(" ", text)
    text = _MULTIPLE_NEWLINES.sub("\n\n", text)
    return text.strip()
