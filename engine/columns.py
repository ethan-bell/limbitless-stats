"""
Column-name resolution.

Two kinds of name mismatch occur in practice, and they are handled
differently on purpose:

1. Formatting-only differences (grip_strength / gripstrength /
   GripStrength / "Grip Strength"). These are the SAME name. They are
   resolved silently and deterministically by canonicalization.

2. Different words for the same concept (grip vs grip_strength vs
   hand_strength). These require guessing intent. The resolver will
   NOT guess - it raises with the closest suggestions so a human makes
   the semantic call. Silently picking a column is how the wrong
   variable gets analyzed and nobody notices.

Every analysis path resolves user-supplied column names through
:func:`resolve` so the whole engine tolerates formatting variation
without ever silently substituting a semantically different column.
"""

from __future__ import annotations

import difflib
import re


def canon(name: str) -> str:
    """Canonical form: lowercase, no spaces/underscores/hyphens/dots."""
    return re.sub(r"[\s_\-.]+", "", str(name or "")).strip().lower()


def build_index(columns) -> dict:
    """Map canonical form -> actual column name. On collision (two real
    columns canonicalize to the same thing) the first is kept and the
    clash is recorded under the key '__collisions__'."""
    idx: dict = {}
    collisions: list[tuple[str, str]] = []
    for col in columns:
        c = canon(col)
        if c in idx and idx[c] != col:
            collisions.append((idx[c], col))
        else:
            idx.setdefault(c, col)
    if collisions:
        idx["__collisions__"] = collisions
    return idx


class ColumnNotFound(KeyError):
    """Raised when a requested column cannot be matched. Carries
    human-readable suggestions instead of silently substituting."""

    def __init__(self, requested, suggestions, available):
        self.requested = requested
        self.suggestions = suggestions
        msg = f"Column '{requested}' not found."
        if suggestions:
            msg += f" Did you mean: {', '.join(suggestions)}?"
        msg += (f" (Searched {len(available)} columns; matching ignores "
                f"case, spaces, underscores, and hyphens.)")
        super().__init__(msg)


def resolve(requested: str, columns, *, suggest_n: int = 3) -> str:
    """Return the actual column matching ``requested``.

    Exact and formatting-only matches resolve silently. Anything else
    raises :class:`ColumnNotFound` with the closest suggestions - it
    never guesses which different-but-similar column was meant.
    """
    columns = list(columns)
    if requested in columns:                       # exact
        return requested

    idx = build_index(columns)
    c = canon(requested)
    if c in idx and c != "__collisions__":         # formatting-only
        return idx[c]

    # No safe match. Offer the closest names but never auto-select.
    # Combine edit-distance similarity with substring overlap, because a
    # short query that is a fragment of a longer column (e.g. 'grip' vs
    # 'grip_strength') is a very common real case that pure edit
    # distance misses.
    canon_map = {canon(col): col for col in columns
                 if canon(col) != "__collisions__"}
    by_edit = difflib.get_close_matches(
        c, list(canon_map), n=suggest_n, cutoff=0.6)
    by_substr = [k for k in canon_map
                 if (c in k or k in c) and len(c) >= 3]
    ordered: list[str] = []
    for k in by_substr + by_edit:
        if k not in ordered:
            ordered.append(k)
    suggestions = [canon_map[k] for k in ordered[:suggest_n]]
    raise ColumnNotFound(requested, suggestions, columns)


def resolve_many(requested, columns):
    """Resolve a list, collecting all failures into one error so the
    user sees every problem at once rather than one at a time."""
    out, errors = [], []
    for r in requested:
        try:
            out.append(resolve(r, columns))
        except ColumnNotFound as e:
            errors.append(str(e))
    if errors:
        raise ColumnNotFound(
            requested="; ".join(requested),
            suggestions=[],
            available=columns,
        ) if False else KeyError(" | ".join(errors))
    return out
