#!/usr/bin/env python3
"""
Study-specific matching-task scorer  (NOT part of the universal engine).

------------------------------------------------------------------------
Why this lives in scripts/ and not in engine/
------------------------------------------------------------------------
The universal engine only scores instruments with a FIXED, PUBLISHED
scoring rule that recurs across studies (SUS, GUESS, UEQ, ...). A
pattern-matching task is different: it is graded against a
**study-specific answer key** that the tool cannot own and that has no
published, reusable structure. The haptics study's 9-pattern task maps
slot -> correct pattern ID, and that key (and even which columns hold
which condition) is per-study knowledge. Baking it into the engine would
break the engine's contract that "every scored instrument has universal
published scoring", so it is deliberately kept outside as a small
pre-processing helper. See docs/DECISIONS.md #19.

------------------------------------------------------------------------
How the lab uses it
------------------------------------------------------------------------
1. Run this helper once to turn raw per-slot answer columns into a
   numeric "number correct" column (and percent correct), written into a
   copy of the file.
2. Feed that resulting file into the universal tool like any other
   measure. The numeric score flows through paired-comparison analysis
   (with vs without) exactly like a grip-strength or SUS column - one
   value per participant, no pseudoreplication.

CLI example (haptics "without puzzle" block, Cohort 1 columns):

    python scripts/score_matching.py Haptics_Clean.xlsx \\
        --columns Q9.a_1 Q9.a_2 Q9.a_3 Q9.a_4 Q9.a_5 Q9.a_6 Q9.a_7 Q9.a_8 Q9.a_9 \\
        --key 1=6 2=3 3=9 4=8 5=1 6=5 7=4 8=7 9=2 \\
        --prefix matching_without

Counterbalanced designs (the haptics case): each logical condition lives
in different columns for different cohorts, and the two conditions use
different keys. Run the helper once per (cohort x condition) column block
with that block's key and a distinct --prefix, then combine the columns
in the spreadsheet so every participant has one "without" and one "with"
score before loading the file into the tool. Going forward, naming the
Qualtrics export by condition (see docs/QUALTRICS_GUIDE.md) removes the
cohort-conditional column split and makes this a single call per
condition.

Importable: score_matching_frame() / score_matching_file() are plain
functions with hand-checked tests (tests/test_score_matching.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _canon_answer(v):
    """Canonical comparable token for a response or key value, or None
    if the cell is effectively blank. Numbers compare numerically
    (so 3, "3", and 3.0 are equal); anything else compares as a
    case-folded, whitespace-trimmed string (so the helper also works for
    answer keys recorded as labels)."""
    if v is None:
        return None
    if isinstance(v, float) and pd.isna(v):
        return None
    s = str(v).strip()
    if s == "":
        return None
    try:
        f = float(s)
        return ("num", int(f) if f == int(f) else f)
    except ValueError:
        return ("str", s.casefold())


def _aligned_key(slot_cols: list[str], answer_key: dict) -> list:
    """Return the correct answer for each column in ``slot_cols`` order.

    ``answer_key`` may be keyed by column name (e.g. {"Q9.a_1": 6, ...})
    OR by 1-based slot position (e.g. {1: 6, 2: 3, ...}; string digits
    like "1" are accepted too). Whichever fully covers the columns is
    used; if neither does, a clear error is raised rather than scoring a
    partially-keyed task.
    """
    # Try column-name keying first.
    if all(c in answer_key for c in slot_cols):
        return [answer_key[c] for c in slot_cols]
    # Then 1-based position keying (int or string digits).
    def by_pos(i):
        if i in answer_key:
            return answer_key[i]
        if str(i) in answer_key:
            return answer_key[str(i)]
        return KeyError
    positional = [by_pos(i) for i in range(1, len(slot_cols) + 1)]
    if all(v is not KeyError for v in positional):
        return positional
    raise ValueError(
        "answer_key does not fully cover the columns. Provide a key for "
        "every column - either keyed by column name "
        f"({slot_cols}) or by 1-based slot position (1..{len(slot_cols)}). "
        f"Got keys: {sorted(map(str, answer_key))}."
    )


def score_matching_frame(
    df: pd.DataFrame,
    slot_cols: list[str],
    answer_key: dict,
    prefix: str = "matching",
) -> pd.DataFrame:
    """Add matching-task scores to a copy of ``df``.

    For each participant (row), each column in ``slot_cols`` is compared
    to its correct answer. Adds three columns:

      * ``{prefix}_n_correct``   - number of slots answered correctly
      * ``{prefix}_n_answered``  - number of slots with any answer
      * ``{prefix}_pct_correct`` - 100 * n_correct / n_answered
        (percent of *answered* slots, matching the lab's legacy script;
        blank where nothing was answered)

    ``{prefix}_n_correct`` is the numeric per-participant measure to feed
    into the universal tool's paired comparison.
    """
    missing = [c for c in slot_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not in file: {missing}")
    if len(slot_cols) < 1:
        raise ValueError("Provide at least one slot column.")
    key_values = _aligned_key(slot_cols, answer_key)
    correct_tokens = [_canon_answer(k) for k in key_values]
    if any(t is None for t in correct_tokens):
        raise ValueError("Every answer-key value must be a real answer "
                         "(no blanks).")

    n_correct, n_answered = [], []
    for _, row in df.iterrows():
        nc = na = 0
        for col, want in zip(slot_cols, correct_tokens):
            got = _canon_answer(row[col])
            if got is None:
                continue
            na += 1
            if got == want:
                nc += 1
        n_correct.append(nc)
        n_answered.append(na)

    out = df.copy()
    nc_s = pd.Series(n_correct, index=df.index)
    na_s = pd.Series(n_answered, index=df.index)
    out[f"{prefix}_n_correct"] = nc_s
    out[f"{prefix}_n_answered"] = na_s
    out[f"{prefix}_pct_correct"] = np.where(
        na_s > 0, nc_s / na_s * 100.0, np.nan)
    return out


def _default_output(input_path: Path, prefix: str) -> Path:
    return input_path.with_name(
        f"{input_path.stem}_{prefix}_scored{input_path.suffix}")


def score_matching_file(
    input_path: str | Path,
    slot_cols: list[str],
    answer_key: dict,
    output_path: str | Path | None = None,
    prefix: str = "matching",
    sheet: str | int = 0,
) -> Path:
    """Read a spreadsheet, score the matching block, and write a copy
    with the scored columns added. Returns the output path.

    By default the output is written to a NEW file
    (``<name>_<prefix>_scored.<ext>``) so the raw file is never
    overwritten by accident; pass ``output_path`` to choose where it
    goes (including the same path if you really want in-place).
    """
    input_path = Path(input_path)
    if input_path.suffix.lower() in {".csv", ".tsv"}:
        sep = "\t" if input_path.suffix.lower() == ".tsv" else ","
        df = pd.read_csv(input_path, sep=sep)
    else:
        df = pd.read_excel(input_path, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]

    scored = score_matching_frame(df, slot_cols, answer_key, prefix=prefix)

    out = Path(output_path) if output_path else _default_output(
        input_path, prefix)
    if out.suffix.lower() in {".csv", ".tsv"}:
        scored.to_csv(out, index=False)
    else:
        scored.to_excel(out, index=False)
    return out


def _parse_key(pairs: list[str]) -> dict:
    """Parse --key entries of the form 'slot=answer' into a dict. Keys
    that are all digits become ints (position keying); other keys stay
    strings (column-name keying). Answers stay as given (strings); the
    scorer compares them numerically when possible."""
    key: dict = {}
    for p in pairs:
        if "=" not in p:
            raise argparse.ArgumentTypeError(
                f"--key entry '{p}' must look like slot=answer")
        k, v = p.split("=", 1)
        k = k.strip()
        key[int(k) if k.isdigit() else k] = v.strip()
    return key


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Score a study-specific matching task into numeric "
                    "columns (a pre-processing step for the universal "
                    "stats tool; not part of the engine).")
    ap.add_argument("input", help="Input .xlsx/.csv file.")
    ap.add_argument("--columns", "-c", nargs="+", required=True,
                    help="Slot answer columns, in slot order 1..n.")
    ap.add_argument("--key", "-k", nargs="+", required=True,
                    help="Answer key entries 'slot=answer'. 'slot' is "
                         "the 1-based position OR the column name.")
    ap.add_argument("--output", "-o", default=None,
                    help="Output file (default: <name>_<prefix>_scored).")
    ap.add_argument("--prefix", "-p", default="matching",
                    help="Prefix for the scored columns "
                         "(default: 'matching').")
    ap.add_argument("--sheet", default=0,
                    help="Excel sheet name or index (default: 0).")
    args = ap.parse_args(argv)

    sheet = int(args.sheet) if str(args.sheet).isdigit() else args.sheet
    answer_key = _parse_key(args.key)
    out = score_matching_file(
        args.input, args.columns, answer_key,
        output_path=args.output, prefix=args.prefix, sheet=sheet)
    print(f"Wrote scored file: {out}")
    print(f"Added columns: {args.prefix}_n_correct, "
          f"{args.prefix}_n_answered, {args.prefix}_pct_correct")


if __name__ == "__main__":
    main()
