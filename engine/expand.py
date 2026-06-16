"""
Confirm-gated expansion of a delimited multi-select column into 0/1
indicator columns.

Some survey items store a *set* of chosen codes as a delimited string -
`activites = "1,2,8"`, `videogame_exp = "2,3,4"`. They are text, so any
analysis that aggregates per participant crashes
("agg function failed [how->mean, dtype->object]"), and even coerced they
are not a meaningful continuous variable. This module turns one such
column into multi-hot indicators (`activites_1`, `activites_2`, ...,
numeric 0/1) so the codes become usable predictors/covariates/outcomes.

It follows the same discipline as the reshape step (`engine.reshape`):

  * **Only the user-selected column is touched** - no whole-sheet scan,
    no auto-expansion.
  * **propose_expand mutates nothing**; it returns a preview for a
    confirm panel. Columns are created only by `apply_expand`.
  * The result is **tagged in provenance** (via `.attrs["expand"]`, lifted
    onto the Dataset's `transforms` by `expand_dataset`) so the transform
    shows up in the de-identified export.

Two guards stop a wrong expansion (DECISIONS #23):

  * **Decimal-comma ambiguity.** If the delimiter is a comma and *every*
    multi-item value has exactly two numeric parts, "2,4" might be the
    number 2.4, not the set {2,4}; `apply_expand` refuses without
    `confirm_decimal=True`. If any value has 3+ parts a decimal is
    impossible and no gate is applied.
  * **Cardinality / free text.** Too many distinct tokens (or near the row
    count) means the column is probably free text; `apply_expand` refuses
    without `allow_free_text=True` rather than create hundreds of columns.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd


_DELIMITERS = [",", ";", "|"]
_FREE_TEXT_TOKEN_MAX = 20            # > this many distinct tokens => suspect free text
_INT_RE = re.compile(r"\d+$")


def _is_blank(v) -> bool:
    return (v is None or (isinstance(v, float) and pd.isna(v))
            or str(v).strip() == "")


def _detect_delimiter(values: list[str]) -> str | None:
    """Pick the delimiter that appears in the most cells, among , ; | .
    Returns None when no candidate appears (single-token column)."""
    best, best_n = None, 0
    for d in _DELIMITERS:
        n = sum(1 for v in values if d in v)
        if n > best_n:
            best, best_n = d, n
    return best


def _tokenize(value: str, delim: str | None) -> list[str]:
    """Split one cell into trimmed, non-empty tokens (deduped, order kept)."""
    parts = value.split(delim) if delim else [value]
    out, seen = [], set()
    for p in parts:
        t = p.strip()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _sort_tokens(tokens: list[str]) -> list[str]:
    """Numeric order when every token is an integer, else lexical."""
    toks = list(tokens)
    if toks and all(_INT_RE.fullmatch(t) for t in toks):
        return sorted(toks, key=lambda t: int(t))
    return sorted(toks)


def _label(token: str, codebook: dict | None) -> str:
    """Column suffix for a token: the codebook label if given (never
    invented), else the raw token. Whitespace -> underscores."""
    lab = (codebook or {}).get(token, token)
    return re.sub(r"\s+", "_", str(lab).strip()) or str(token)


def _indicator_columns(series: pd.Series, delim: str | None,
                       tokens: list[str], codebook: dict | None,
                       empty: str) -> pd.DataFrame:
    """Build the 0/1 indicator frame for ``series`` (index preserved).

    A blank cell becomes all-zeros (``empty='zeros'``, the default) or
    all-NaN (``empty='nan'``). With zeros the columns are integer 0/1;
    with NaN they are float (so the missing rows stay missing).
    """
    names = [f"{series.name}_{_label(t, codebook)}" for t in tokens]
    data = {name: [] for name in names}
    for v in series:
        if _is_blank(v):
            for name in names:
                data[name].append(np.nan if empty == "nan" else 0)
        else:
            present = set(_tokenize(str(v).strip(), delim))
            for t, name in zip(tokens, names):
                data[name].append(1 if t in present else 0)
    ind = pd.DataFrame(data, index=series.index)
    return ind.astype("float" if empty == "nan" else "int64")


def _sample_records(df: pd.DataFrame, column: str, delim: str | None,
                    tokens: list[str], codebook: dict | None,
                    empty: str, n: int = 6) -> list[dict]:
    head = df.head(n)
    ind = _indicator_columns(head[column], delim, tokens, codebook, empty)
    recs = []
    for i in range(len(head)):
        raw = head[column].iloc[i]
        rec = {column: (None if _is_blank(raw) else str(raw).strip())}
        for name in ind.columns:
            val = ind[name].iloc[i]
            rec[name] = None if pd.isna(val) else int(val)
        recs.append(rec)
    return recs


def propose_expand(df: pd.DataFrame, column: str, delimiter: str | None = None,
                   codebook: dict | None = None) -> dict:
    """Preview expanding ``column`` into multi-hot indicators. No mutation."""
    if column not in df.columns:
        return {"ok": False, "error": f"Column '{column}' not found."}
    codebook = codebook or {}

    raw = df[column]
    keep = ~raw.map(_is_blank)
    values = raw[keep].astype(str).str.strip().tolist()
    n_total, n_nonnull = len(df), len(values)
    n_empty = n_total - n_nonnull

    delim = delimiter or _detect_delimiter(values)

    counts = Counter()
    for v in values:
        for t in _tokenize(v, delim):
            counts[t] += 1
    tokens = _sort_tokens(list(counts.keys()))

    warnings: list[str] = []

    # --- decimal-comma ambiguity ---
    part_counts = [len(v.split(delim)) for v in values] if delim else []
    multi = [pc for pc in part_counts if pc >= 2]
    all_int = bool(tokens) and all(_INT_RE.fullmatch(t) for t in tokens)
    decimal_ambiguous = False
    if delim == "," and multi:
        if max(multi) >= 3:
            warnings.append(
                "A decimal is ruled out: some cells have 3+ comma-separated "
                "items, so this is a multi-select.")
        elif all(pc == 2 for pc in multi) and all_int:
            decimal_ambiguous = True
            warnings.append(
                'Every multi-item value has exactly two numeric parts, so a '
                'value like "2,4" could be the decimal number 2.4 rather than '
                'the set {2,4}. Confirm this is a multi-select before applying.')

    # --- cardinality / free-text guard ---
    free_text = (len(tokens) > _FREE_TEXT_TOKEN_MAX
                 or (n_nonnull > 0 and len(tokens) >= 0.5 * n_nonnull
                     and len(tokens) > 8))
    if free_text:
        warnings.append(
            f"{len(tokens)} distinct tokens across {n_nonnull} values - this "
            f"looks like free text, not a coded multi-select. Expanding it "
            f"would create {len(tokens)} columns; an explicit override is "
            f"required.")

    proposed = [f"{column}_{_label(t, codebook)}" for t in tokens]
    empty_handling = "zeros"
    return {
        "ok": True,
        "column": column,
        "delimiter": delim,
        "tokens": tokens,
        "token_counts": {t: int(counts[t]) for t in tokens},
        "proposed_columns": proposed,
        "n_rows_affected": int(n_nonnull),
        "empty_rows": int(n_empty),
        "empty_handling": empty_handling,
        "decimal_ambiguous": decimal_ambiguous,
        "free_text": free_text,
        "warnings": warnings,
        "sample": _sample_records(df, column, delim, tokens, codebook,
                                  empty_handling),
    }


def apply_expand(df: pd.DataFrame, column: str, delimiter: str | None = None,
                 codebook: dict | None = None, drop_original: bool = True,
                 empty: str = "zeros", confirm_decimal: bool = False,
                 allow_free_text: bool = False) -> pd.DataFrame:
    """Return a copy of ``df`` with ``column`` expanded into 0/1 indicator
    columns, tagged in ``.attrs['expand']``. Refuses on an unresolved
    decimal ambiguity or a free-text-looking column unless explicitly
    overridden.
    """
    spec = propose_expand(df, column, delimiter, codebook)
    if not spec["ok"]:
        raise ValueError(spec.get("error", "Cannot expand column."))
    if spec["decimal_ambiguous"] and not confirm_decimal:
        raise ValueError(
            f"Refusing to expand '{column}': its multi-item values are all "
            f"two numeric parts, which could be decimals (e.g. \"2,4\" = 2.4). "
            f"Affirm it is a multi-select (confirm_decimal=True) to proceed.")
    if spec["free_text"] and not allow_free_text:
        raise ValueError(
            f"Refusing to expand '{column}': {len(spec['tokens'])} distinct "
            f"tokens look like free text, not coded options. Override "
            f"(allow_free_text=True) only if these really are a small fixed "
            f"option set.")
    if empty not in ("zeros", "nan"):
        raise ValueError("empty must be 'zeros' or 'nan'.")

    delim, tokens = spec["delimiter"], spec["tokens"]
    codebook = codebook or {}
    collide = [c for c in spec["proposed_columns"] if c in df.columns]
    if collide:
        raise ValueError(
            f"Cannot expand: target columns already exist: {collide}.")

    ind = _indicator_columns(df[column], delim, tokens, codebook, empty)
    out = df.copy()
    for name in ind.columns:
        out[name] = ind[name].values
    if drop_original and column in out.columns:
        out = out.drop(columns=[column])

    out.attrs["expand"] = {
        "type": "expand",
        "source_column": column,
        "delimiter": delim,
        "tokens": tokens,
        "codebook": dict(codebook),
        "empty_handling": empty,
        "drop_original": bool(drop_original),
        "indicator_columns": list(ind.columns),
    }
    return out


def expand_dataset(dataset, column: str, delimiter: str | None = None,
                   codebook: dict | None = None, drop_original: bool = True,
                   empty: str = "zeros", confirm_decimal: bool = False,
                   allow_free_text: bool = False):
    """App-facing wrapper: expand a column on a Dataset and return a NEW
    Dataset with the transform appended to ``transforms`` (so it reaches
    the export's provenance). Row count and subject key are unchanged.
    """
    from .dataset import Dataset

    out = apply_expand(dataset.data, column, delimiter=delimiter,
                       codebook=codebook, drop_original=drop_original,
                       empty=empty, confirm_decimal=confirm_decimal,
                       allow_free_text=allow_free_text)
    tag = out.attrs.get("expand", {})
    return Dataset(
        data=out,
        subject_key=dataset.subject_key,
        quarantined=dataset.quarantined,
        source_hash=dataset.source_hash,
        source_name=dataset.source_name,
        _id_crosswalk=dataset._id_crosswalk,
        repeated_measures=dataset.repeated_measures,
        transforms=list(dataset.transforms) + [tag],
    )
