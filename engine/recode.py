"""
Text-label -> number recoding for survey instruments.

Some Qualtrics exports store Likert answers as words ("Strongly disagree"
... "Strongly agree") instead of the numbers the scorers expect. A
declared instrument whose columns are text would otherwise be coerced to
NaN and silently produce empty scores - exactly the silent-corruption
failure this project exists to prevent.

This module is the safety net for already-collected files. It is
DELIBERATELY not a silent coercion: it only *detects* text columns and
*proposes* a mapping (seeded from the lab's validated 5-point agree
scale); the instrument UI shows that mapping and the user confirms or
edits it before any score is produced. The going-forward fix is to set
numeric recode values in Qualtrics (see docs/QUALTRICS_GUIDE.md); this
handles the files that already exist.

See docs/DECISIONS.md #18 for why this reverses the earlier "dropped"
note in #13, and why it is a visible step rather than an automatic one.

Everything here is pure and unit-tested (tests/test_recode.py).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


# Verbatim from the lab's validated haptics script (Haptics_Analysis.py,
# SUS_LIKERT). This is the ONLY mapping seeded automatically, because the
# 5-point agree scale's label->number meaning is unambiguous. Anything
# else (a 7-point scale, bespoke anchors, "Agree"/"Disagree" without the
# "Somewhat"/"Strongly" qualifier) is left UNMAPPED for the human to fill
# in, rather than guessed - a 4 on a 5-point scale is not a 4 on a
# 7-point scale, and guessing that is how the wrong number gets scored.
LIKERT5_AGREE = {
    "Strongly disagree": 1,
    "Somewhat disagree": 2,
    "Neither agree nor disagree": 3,
    "Somewhat agree": 4,
    "Strongly agree": 5,
}


def canon_label(s) -> str:
    """Canonical form of a response label for matching: lowercase, with
    runs of whitespace collapsed to a single space and ends trimmed.
    Matching is formatting-tolerant; the *displayed* label always keeps
    the exact text from the file."""
    return re.sub(r"\s+", " ", str(s)).strip().lower()


_SEED_CANON = {canon_label(k): v for k, v in LIKERT5_AGREE.items()}


def is_text_coded(series: pd.Series) -> bool:
    """True if a column needs recoding before scoring.

    A column is "text-coded" when most of its non-null values are not
    numeric (so the scorers would coerce them to NaN). A predominantly
    numeric column with a stray non-numeric token is NOT flagged here -
    that is the integrity gate's job, not the recoder's.
    """
    s = series.dropna()
    if s.empty:
        return False
    coerced = pd.to_numeric(s, errors="coerce")
    return bool(coerced.isna().mean() > 0.5)


def detect_text_columns(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Subset of ``cols`` that are text-coded and need recoding."""
    return [c for c in cols if c in df.columns and is_text_coded(df[c])]


def distinct_labels(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Every distinct non-null label appearing across ``cols``, with the
    exact text as it appears in the file. Ordered by the seeded number
    where known (so a confirmation table reads disagree -> agree), then
    alphabetically for unknown labels."""
    seen: dict[str, None] = {}
    for c in cols:
        if c not in df.columns:
            continue
        for v in df[c].dropna().tolist():
            label = str(v)
            if label.strip() == "":
                continue
            seen.setdefault(label, None)
    def sort_key(label):
        proposed = _SEED_CANON.get(canon_label(label))
        # Known seeded labels first, in numeric order; then unknowns A-Z.
        return (0, proposed, "") if proposed is not None else (1, 0, label.lower())
    return sorted(seen, key=sort_key)


def propose_mapping(labels: list[str]) -> dict[str, float | None]:
    """Propose a label -> number mapping for the given labels.

    Labels matching the validated 5-point agree scale (formatting- and
    case-tolerant) get their number; every other label maps to ``None``,
    meaning the user MUST supply a number before scoring. Nothing is
    guessed.
    """
    return {label: _SEED_CANON.get(canon_label(label)) for label in labels}


def _normalise_mapping(mapping: dict) -> dict[str, float]:
    """Coerce a user/JSON-supplied mapping to {canon_label: float},
    dropping entries with no usable number. Values may arrive as numbers
    or numeric strings; blanks/None mean 'not mapped'."""
    out: dict[str, float] = {}
    for label, num in (mapping or {}).items():
        if num is None or (isinstance(num, str) and num.strip() == ""):
            continue
        try:
            out[canon_label(label)] = float(num)
        except (TypeError, ValueError):
            continue
    return out


def unmapped_labels(df: pd.DataFrame, cols: list[str], mapping: dict) -> list[str]:
    """Labels present in ``cols`` that ``mapping`` does not cover with a
    number. If this is non-empty, recoding must NOT proceed - converting
    an unmapped label to NaN is the silent failure we refuse to commit."""
    norm = _normalise_mapping(mapping)
    missing: dict[str, None] = {}
    for label in distinct_labels(df, cols):
        if canon_label(label) not in norm:
            missing.setdefault(label, None)
    return list(missing)


def apply_recode(df: pd.DataFrame, cols: list[str], mapping: dict) -> pd.DataFrame:
    """Return a copy of ``df`` with ``cols`` converted from labels to
    numbers using ``mapping``.

    Raises ``ValueError`` if any non-null label in ``cols`` is not
    covered by the mapping - the conversion is all-or-nothing and
    visible, never a partial silent coercion. Cells that were already
    blank stay blank (NaN).
    """
    missing = unmapped_labels(df, cols, mapping)
    if missing:
        raise ValueError(
            "Cannot recode: these response labels have no number "
            f"assigned: {missing}. Assign a number to every label first "
            "(refusing to convert them to blanks silently)."
        )
    norm = _normalise_mapping(mapping)
    work = df.copy()
    for c in cols:
        if c not in work.columns:
            continue
        work[c] = work[c].map(
            lambda v: np.nan if (v is None or (isinstance(v, float) and pd.isna(v))
                                 or str(v).strip() == "")
            else norm[canon_label(v)]
        )
    return work
