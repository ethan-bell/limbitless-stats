"""
Layered, formatted results export.

A reader's question - "what did you find?" - should be answered in the
first sheet, in plain English, in under 30 seconds. The supporting
detail is still in the workbook; it is just below the answer rather
than in front of it. Five sheets, in this order:

    1. Findings Brief     - one-page plain-English narrative
    2. Headline Findings  - significant results, sorted, with CIs
    3. Full Results       - everything, with non-significant rows
                            visually de-emphasised
    4. Methods            - test selection, assumption checks
    5. Provenance         - source file hash, package versions

This is the "pyramid not pile" structure: each layer answers
"and what does that mean?" for the layer above, so a reader stops at
whatever depth answers their question. The legacy 13-sheet dumps
exposed every Shapiro-Wilk p-value at equal weight; this one earns the
reader's attention before spending it.

PII safety, provenance, and the refuse-to-clobber behaviour from the
previous exporter are preserved unchanged.
"""

from __future__ import annotations

import datetime as _dt
import platform
from pathlib import Path

import numpy
import pandas as pd
import scipy
import statsmodels
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from . import __version__

ALPHA = 0.05

# --- visual language ------------------------------------------------
_C_INK = "1A1C1E"
_C_MUT = "6B6960"
_C_ACCENT = "7A1F2B"
_C_ACCENT2 = "1F4D5A"
_C_HEADER_BG = "EFECE2"
_C_PAPER = "FBFAF5"
_C_LINE = "C9C4B6"
_C_SIG_001 = "FFE6D5"
_C_SIG_01 = "FFF3E0"
_C_SIG_05 = "FFFAF0"
_C_NS_TEXT = "9A9890"

_THIN = Side(style="thin", color=_C_LINE)
_BORDER = Border(top=_THIN, bottom=_THIN, left=_THIN, right=_THIN)


def _significance_band(p):
    if p is None or pd.isna(p):
        return None
    if p < 0.001: return _C_SIG_001
    if p < 0.01:  return _C_SIG_01
    if p < ALPHA: return _C_SIG_05
    return None


def _effect_label(d, metric=""):
    """Magnitude label for Cohen-style standardized differences. Rank
    statistics (rank-biserial, epsilon-squared) use different scales,
    so we leave them unlabeled rather than mislabel them."""
    if d is None or pd.isna(d):
        return ""
    metric = (metric or "").lower()
    if "rank-biserial" in metric or "epsilon" in metric or "rho" in metric:
        return ""
    a = abs(d)
    if a < 0.2: return "negligible"
    if a < 0.5: return "small"
    if a < 0.8: return "medium"
    return "large"


def _fmt_p(p):
    if p is None or pd.isna(p): return ""
    if p < 0.001: return "<.001"
    return f"{p:.3f}".lstrip("0")


def _brief_line(row):
    """Tight one-line description of a pairwise/contrast for the brief.

    Strips the test machinery (which is on the Headline sheet) and
    leaves: outcome, direction, effect magnitude, p-value, FDR mark.
    Example: "guess_social_connectivity: 3 > 1 (large, p<.001) [FDR]"
    """
    name = str(row["analysis"])
    outcome = _outcome_key(name)
    # Extract the comparison detail (e.g. "(1 vs 3)" or "(Men vs Women)").
    detail = ""
    if "(" in name and ")" in name:
        detail = name[name.rfind("(") + 1: name.rfind(")")]
    # Direction from the plain-summary text (e.g. "higher in 1 than 3").
    txt = row.get("plain_summary", "") or ""
    direction = ""
    import re
    m = re.search(r"higher in ([^\s]+) than ([^\s\.]+)", txt)
    if m:
        direction = f"{m.group(1)} > {m.group(2)}"
    elif detail:
        direction = detail
    d = row.get("effect_size")
    eff = (f"{row['effect_label']}, " if row.get("effect_label") else "")
    p_part = _fmt_p(row.get("p_raw"))
    fdr = ""
    if (row.get("p_adjusted") is not None
            and not pd.isna(row["p_adjusted"])
            and row["p_adjusted"] < ALPHA):
        fdr = " [FDR]"
    head = f"{outcome}: {direction}" if direction else outcome
    return f"{head} ({eff}p = {p_part}){fdr}"


def _set_header(ws, row, cols):
    for i, c in enumerate(cols, 1):
        cell = ws.cell(row=row, column=i, value=c)
        cell.font = Font(bold=True, color=_C_INK, size=10)
        cell.fill = PatternFill("solid", fgColor=_C_HEADER_BG)
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        cell.border = _BORDER


def _collect_findings(session) -> pd.DataFrame:
    import re
    rows = []
    ct = session.corrected_table()
    p_adj_lookup = (dict(zip(ct["analysis"], ct["p_adjusted"]))
                    if not ct.empty else {})
    for r in session.results:
        eff_txt = r.effect or ""
        m_d = re.search(r"([-+]?\d+\.\d+)", eff_txt)
        m_ci = re.search(
            r"\[([-+]?\d+\.\d+)\s*,\s*([-+]?\d+\.\d+)\]", eff_txt)
        d_val = float(m_d.group(1)) if m_d else None
        ci = (float(m_ci.group(1)), float(m_ci.group(2))) if m_ci else None
        rows.append({
            "analysis": r.name,
            "test": r.test_used,
            # The family actually used for the correction (honours the
            # session's configured multiplicity scope), so the displayed
            # family matches how p_adjusted was computed.
            "family": session._family_of(r),
            "p_value_role": getattr(r, "p_value_role", ""),
            "notes": list(r.notes or []),
            "extra": dict(getattr(r, "extra_effects", {}) or {}),
            "p_raw": r.p_value,
            "p_adjusted": p_adj_lookup.get(r.name),
            "effect_size": d_val,
            "effect_label": _effect_label(d_val, metric=eff_txt),
            "ci_lo": ci[0] if ci else None,
            "ci_hi": ci[1] if ci else None,
            "effect_text": eff_txt,
            "plain_summary": r.plain_summary,
            "methods_sentence": r.methods_sentence,
            "reason": r.reason,
        })
    return pd.DataFrame(rows)


# Analyses whose result carries a multi-row coefficient/term table whose
# p-values are reported but do NOT each enter the FDR family. Their full
# tables are serialized to the "Model details" sheet.
_MULTI_COEF_FAMILIES = {"Regression", "ANCOVA",
                        "Repeated-measures / mixed ANOVA"}


def _cell_val(v):
    """Render a DataFrame cell for the workbook: numbers rounded, NaN
    blank, everything else stringified."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, str):
        return v
    try:
        return round(float(v), 4)
    except (TypeError, ValueError):
        return str(v)


def _extra_effect_specs(config):
    """Extra (header, value-fn) columns to append to the results sheets,
    driven by config. Empty when no config (so the default workbook is
    unchanged)."""
    if config is None:
        return []
    dec = config.output.decimals

    def _num(v):
        try:
            return round(float(v), dec) if v is not None and not pd.isna(v) else ""
        except (TypeError, ValueError):
            return ""

    def _md(row):
        ex = row.get("extra") or {}
        d = ex.get("mean_diff")
        ci = ex.get("mean_diff_ci") or (None, None)
        if d is None or pd.isna(d):
            return ""
        lo, hi = ci
        levels = ex.get("mean_diff_levels", "")
        ci_txt = (f" [{_num(lo)}, {_num(hi)}]"
                  if lo is not None and not pd.isna(lo) else "")
        return f"{_num(d)}{ci_txt}" + (f"  ({levels})" if levels else "")

    specs = []
    if config.effect_size in ("cohens_d_av", "both"):
        specs.append(("Cohen's d_av",
                      lambda r: _num((r.get("extra") or {}).get("cohens_d_av"))))
    if config.ci_target in ("mean_difference", "both"):
        specs.append(("Mean diff (95% CI)", _md))
    return specs


def _model_detail_results(session):
    return [r for r in session.results
            if (getattr(r, "family", "") in _MULTI_COEF_FAMILIES
                or str(getattr(r, "family", "")).startswith("Correlation matrix"))
            and r.table is not None and len(r.table)]


def _write_model_details(ws, model_results):
    """Serialize the full per-analysis tables for multi-coefficient
    analyses (regression coefficients, ANCOVA/mixed ANOVA terms). These
    p-values are reported here separately and are NOT each folded into the
    FDR family - only the analysis's primary p-value is (see Methods)."""
    r = 1
    ws.cell(row=r, column=1,
            value=("Full per-coefficient / per-term tables. Only each "
                   "analysis's primary p-value (see Methods) enters the "
                   "FDR family; the p-values below are reported but not "
                   "individually corrected.")).font = Font(
        italic=True, color=_C_MUT, size=10)
    r += 2
    for res in model_results:
        ws.cell(row=r, column=1, value=res.name).font = Font(
            bold=True, size=12, color=_C_ACCENT)
        r += 1
        ws.cell(row=r, column=1,
                value=(f"{res.test_used} — primary p-value: "
                       f"{res.p_value_role or 'see Methods'}")).font = Font(
            italic=True, color=_C_MUT, size=10)
        r += 1
        tbl = res.table
        headers = [str(c) for c in tbl.columns]
        _set_header(ws, r, headers)
        r += 1
        for _, trow in tbl.iterrows():
            for j, c in enumerate(tbl.columns, start=1):
                cell = ws.cell(row=r, column=j, value=_cell_val(trow[c]))
                cell.border = _BORDER
                cell.alignment = Alignment(vertical="top")
            r += 1
        r += 2
    for j in range(1, 8):
        ws.column_dimensions[get_column_letter(j)].width = 20


def _outcome_key(name):
    """Strip the comparison detail to group all comparisons of one
    outcome together. 'guess_usability by Gender (Men vs Women)' and
    'guess_usability across Gender (omnibus)' both fold to
    'guess_usability'."""
    n = str(name)
    for marker in (" across ", " by "):
        if marker in n:
            return n.split(marker, 1)[0].strip()
    return n


def _is_omnibus(name):
    return "(omnibus)" in str(name)


def _write_brief(ws, findings, dataset, session):
    ws.column_dimensions["A"].width = 4
    ws.column_dimensions["B"].width = 96

    r = 2
    ws.cell(row=r, column=2, value="Findings Brief").font = Font(
        bold=True, size=18, color=_C_INK)
    r += 1
    nfam = len(session.families())
    ws.cell(row=r, column=2,
            value=f"{dataset.source_name} \u00b7 "
                  f"{dataset.n_subjects} participants \u00b7 "
                  f"FDR ({session.correction}) applied within "
                  f"{nfam} {'family' if nfam == 1 else 'families'} "
                  f"(by test type, not pooled)").font = Font(
        italic=True, color=_C_MUT, size=10)
    r += 2

    if findings.empty:
        ws.cell(row=r, column=2,
                value="No analyses were registered in this session.").font = (
            Font(italic=True, color=_C_MUT))
        return

    sig = findings[findings["p_raw"].fillna(1) < ALPHA].copy()
    sig_adj = findings[findings["p_adjusted"].fillna(1) < ALPHA]

    ws.cell(row=r, column=2, value="Headline").font = Font(
        bold=True, size=12, color=_C_ACCENT)
    r += 1
    if sig.empty:
        line = (f"Across {len(findings)} comparisons, none reached the "
                f"conventional threshold of p < {ALPHA}.")
    else:
        line = (f"Across {len(findings)} comparisons, "
                f"{len(sig)} reached p < {ALPHA} ("
                f"{len(sig_adj)} survived FDR correction).")
    ws.cell(row=r, column=2, value=line).alignment = Alignment(
        wrap_text=True, vertical="top")
    ws.row_dimensions[r].height = 32
    r += 2

    if not sig.empty:
        ws.cell(row=r, column=2,
                value="Significant findings, grouped by outcome").font = (
            Font(bold=True, size=12, color=_C_ACCENT))
        r += 1

        # Group by outcome so omnibus and its pairwise follow-ups
        # appear together. Within each group, the omnibus is the
        # headline; pairwise contrasts are bullets beneath. Gender and
        # other single-contrast outcomes (no omnibus exists) appear
        # under a "Direct comparisons" group at the end so the eye
        # encounters cohort-level stories first.
        sig = sig.assign(_outcome=sig["analysis"].map(_outcome_key))

        cohort_outcomes, direct_only = [], []
        for outcome, block in sig.groupby("_outcome"):
            has_omnibus = block["analysis"].map(_is_omnibus).any()
            (cohort_outcomes if has_omnibus else direct_only).append(
                outcome)
        # Order each group by the smallest p-value within it.
        def _key(o):
            return sig.loc[sig["_outcome"] == o, "p_raw"].min()
        cohort_outcomes.sort(key=_key)
        direct_only.sort(key=_key)

        for outcome in cohort_outcomes:
            block = sig[sig["_outcome"] == outcome]
            omnibus = block[block["analysis"].map(_is_omnibus)]
            pair = block[~block["analysis"].map(_is_omnibus)]

            orow = omnibus.iloc[0]
            head = orow["plain_summary"]
            fdr_note = ""
            if (orow.get("p_adjusted") is not None
                    and not pd.isna(orow["p_adjusted"])):
                fdr_note = (" \u2014 survives FDR"
                            if orow["p_adjusted"] < ALPHA
                            else " \u2014 not significant after FDR")
            c = ws.cell(row=r, column=2,
                        value=f"\u25aa  {head}{fdr_note}")
            c.font = Font(bold=True, color=_C_INK)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[r].height = 32
            r += 1

            for _, prow in pair.sort_values("p_raw").iterrows():
                # Tight one-liner: "Cohort A > B (effect, p)"
                short = _brief_line(prow)
                c = ws.cell(row=r, column=2,
                            value=f"        \u2014  {short}")
                c.alignment = Alignment(wrap_text=True, vertical="top")
                c.font = Font(color=_C_INK, size=10)
                ws.row_dimensions[r].height = 22
                r += 1
            r += 1                                  # spacing

        if direct_only:
            ws.cell(row=r, column=2,
                    value="Direct comparisons").font = Font(
                bold=True, size=11, color=_C_ACCENT2)
            r += 1
            for outcome in direct_only:
                for _, prow in (sig[sig["_outcome"] == outcome]
                                .sort_values("p_raw").iterrows()):
                    short = _brief_line(prow)
                    c = ws.cell(row=r, column=2,
                                value=f"\u25aa  {short}")
                    c.alignment = Alignment(wrap_text=True,
                                           vertical="top")
                    c.font = Font(color=_C_INK, size=10)
                    ws.row_dimensions[r].height = 22
                    r += 1
            r += 1

    ws.cell(row=r, column=2,
            value="How to read this workbook").font = Font(
        bold=True, size=12, color=_C_ACCENT2)
    r += 1
    for line in (
        "1. Findings Brief - this sheet. The shortest answer.",
        "2. Headline Findings - significant comparisons only, with "
        "effect sizes and confidence intervals.",
        "3. Full Results - every comparison run, with non-significant "
        "rows de-emphasised.",
        "4. Methods - which test was chosen for each outcome and the "
        "assumption checks that drove the choice.",
        "5. Provenance - the source file, its hash, and the software "
        "versions used.",
    ):
        c = ws.cell(row=r, column=2, value=line)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 22
        r += 1


def _write_headline(ws, findings):
    sig = findings[findings["p_raw"].fillna(1) < ALPHA].copy()
    sig = sig.sort_values(["p_adjusted", "p_raw"], na_position="last")

    cols = ["Outcome / comparison", "Test", "FDR family", "Effect size",
            "95% CI", "p (raw)", "p (FDR)", "Plain-language result",
            "For methods section"]
    _set_header(ws, 1, cols)

    if sig.empty:
        c = ws.cell(row=2, column=1,
                    value="No comparisons reached p < .05.")
        c.font = Font(italic=True, color=_C_MUT)
        ws.merge_cells(start_row=2, start_column=1,
                       end_row=2, end_column=len(cols))
        return

    for i, (_, row) in enumerate(sig.iterrows(), start=2):
        d = row.get("effect_size")
        eff = (f"{d:+.2f} ({row['effect_label']})"
               if d is not None and not pd.isna(d) else "")
        ci = (f"[{row['ci_lo']:+.2f}, {row['ci_hi']:+.2f}]"
              if row.get("ci_lo") is not None
              and not pd.isna(row["ci_lo"]) else "")
        values = [
            row["analysis"], row["test"], row.get("family", ""), eff, ci,
            _fmt_p(row["p_raw"]), _fmt_p(row.get("p_adjusted")),
            row["plain_summary"], row["methods_sentence"],
        ]
        band = _significance_band(row["p_raw"])
        for j, v in enumerate(values, start=1):
            c = ws.cell(row=i, column=j, value=v)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = _BORDER
            if band:
                c.fill = PatternFill("solid", fgColor=band)
        ws.row_dimensions[i].height = 44

    widths = [38, 22, 22, 18, 20, 10, 10, 60, 60]
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w


def _write_full(ws, findings, config=None):
    extra = _extra_effect_specs(config)
    cols = ["Outcome / comparison", "Test", "FDR family", "Effect size",
            "95% CI", "p (raw)", "p (FDR)"] + [h for h, _ in extra]
    _set_header(ws, 1, cols)

    # Sort by family first so each scoped correction reads as a block,
    # then by raw p within the family.
    ordered = findings.sort_values(
        ["family", "p_raw"], na_position="last").reset_index(drop=True)
    for i, (_, row) in enumerate(ordered.iterrows(), start=2):
        d = row.get("effect_size")
        eff = (f"{d:+.2f} ({row['effect_label']})"
               if d is not None and not pd.isna(d) else "")
        ci = (f"[{row['ci_lo']:+.2f}, {row['ci_hi']:+.2f}]"
              if row.get("ci_lo") is not None
              and not pd.isna(row["ci_lo"]) else "")
        values = [row["analysis"], row["test"], row.get("family", ""),
                  eff, ci, _fmt_p(row["p_raw"]),
                  _fmt_p(row.get("p_adjusted"))] + [fn(row) for _, fn in extra]
        is_sig = (row["p_raw"] is not None
                  and not pd.isna(row["p_raw"])
                  and row["p_raw"] < ALPHA)
        band = _significance_band(row["p_raw"]) if is_sig else None
        for j, v in enumerate(values, start=1):
            c = ws.cell(row=i, column=j, value=v)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = _BORDER
            if band:
                c.fill = PatternFill("solid", fgColor=band)
                if j in (1, 2):
                    c.font = Font(bold=True, color=_C_INK)
            else:
                c.font = Font(color=_C_NS_TEXT)
        ws.row_dimensions[i].height = 26

    widths = [42, 24, 22, 18, 20, 10, 10] + [22] * len(extra)
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w


def _write_methods(ws, findings, integrity_report):
    cols = ["Outcome / comparison", "Test used",
            "Why this test was chosen (assumption checks)",
            "p-value reported (enters FDR family)",
            "Assumption checks & notes"]
    _set_header(ws, 1, cols)

    last = 1
    for i, (_, row) in enumerate(findings.iterrows(), start=2):
        notes = "\n".join(str(n) for n in (row.get("notes") or []))
        values = [row["analysis"], row["test"], row["reason"],
                  row.get("p_value_role", ""), notes]
        for j, v in enumerate(values, start=1):
            c = ws.cell(row=i, column=j, value=v)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = _BORDER
        ws.row_dimensions[i].height = 64
        last = i

    widths = [38, 22, 50, 26, 56]
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w

    r = last + 3
    ws.cell(row=r, column=1, value="Data integrity").font = Font(
        bold=True, size=12, color=_C_ACCENT2)
    r += 1
    for fnd in integrity_report.findings:
        loc = f" [{fnd.column}]" if fnd.column else ""
        c = ws.cell(row=r, column=1,
                    value=f"{fnd.severity}{loc}: {fnd.message}")
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=r, start_column=1,
                       end_row=r, end_column=len(cols))
        ws.row_dimensions[r].height = 30
        r += 1
    if not integrity_report.findings:
        ws.cell(row=r, column=1,
                value="No data-integrity issues detected.").font = (
            Font(italic=True, color=_C_MUT))


def _transform_summary(tr: dict) -> str:
    """One-line human description of a recorded transform, for the
    Provenance sheet."""
    t = tr.get("type")
    if t == "reshape":
        return (f"reshape wide->long; factors: "
                f"{', '.join(tr.get('factors') or []) or 'none'}; "
                f"measures: {', '.join(tr.get('measures') or []) or 'none'}")
    if t == "expand":
        cb = " with codebook" if tr.get("codebook") else ""
        return (f"expand multi-select '{tr.get('source_column')}' "
                f"(delimiter '{tr.get('delimiter')}'{cb}) -> "
                f"{', '.join(tr.get('indicator_columns') or [])}; "
                f"empty={tr.get('empty_handling')}; "
                f"original {'dropped' if tr.get('drop_original') else 'kept'}")
    return str(tr)


def _write_provenance(ws, dataset, session, config=None):
    rows = [
        ("engine_version", __version__),
        ("generated_utc",
         _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")),
        ("source_file", dataset.source_name),
        ("source_sha256", dataset.source_hash),
        ("n_participants", dataset.n_subjects),
        ("multiplicity_correction", session.correction),
        ("fdr_families (scoped, not pooled across test types)",
         "; ".join(f"{k} (n={v})"
                   for k, v in session.families().items()) or "none"),
        ("alpha", session.alpha),
        ("python", platform.python_version()),
        ("pandas", pd.__version__),
        ("numpy", numpy.__version__),
        ("scipy", scipy.__version__),
        ("statsmodels", statsmodels.__version__),
        ("quarantined_columns",
         "; ".join(f"{k} ({v})"
                   for k, v in dataset.quarantined.items()) or "none"),
    ]
    for i, tr in enumerate(getattr(dataset, "transforms", []) or [], start=1):
        rows.append((f"transform_{i}", _transform_summary(tr)))
    # Echo the fully-resolved config so the run is reproducible from the
    # workbook alone.
    if config is not None:
        rows.append(("--- resolved config ---", ""))
        rows.extend(config.provenance_lines())
    _set_header(ws, 1, ["field", "value"])
    for i, (k, v) in enumerate(rows, start=2):
        a = ws.cell(row=i, column=1, value=k)
        b = ws.cell(row=i, column=2, value=str(v))
        a.font = Font(bold=True, color=_C_INK)
        a.fill = PatternFill("solid", fgColor=_C_PAPER)
        b.alignment = Alignment(wrap_text=True, vertical="top")
        a.border = _BORDER
        b.border = _BORDER
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 70


def export_results(dataset, session, integrity_report,
                   out_path, config=None):
    out_path = Path(out_path)
    if out_path.exists():
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_path.with_name(
            f"{out_path.stem}_{stamp}{out_path.suffix}")

    dataset.export_safe()
    findings = _collect_findings(session)
    model_results = _model_detail_results(session)

    canonical = ["Findings Brief", "Headline Findings", "Full Results"]
    if model_results:
        canonical.append("Model details")
    canonical += ["Methods", "Provenance"]
    if config is not None:
        wanted = set(config.output.sheets)
        sheet_order = [s for s in canonical if s in wanted]
        if "Provenance" not in sheet_order:   # always keep, for reproducibility
            sheet_order.append("Provenance")
    else:
        sheet_order = canonical

    with pd.ExcelWriter(out_path, engine="openpyxl") as xw:
        for name in sheet_order:
            pd.DataFrame().to_excel(xw, sheet_name=name, index=False)
        wb = xw.book

        if "Findings Brief" in sheet_order:
            _write_brief(wb["Findings Brief"], findings, dataset, session)
        if "Headline Findings" in sheet_order:
            _write_headline(wb["Headline Findings"], findings)
        if "Full Results" in sheet_order:
            _write_full(wb["Full Results"], findings, config=config)
        if "Model details" in sheet_order and model_results:
            _write_model_details(wb["Model details"], model_results)
        if "Methods" in sheet_order:
            _write_methods(wb["Methods"], findings, integrity_report)
        _write_provenance(wb["Provenance"], dataset, session, config=config)

        wb.active = 0
        for s in list(wb.sheetnames):
            if s not in sheet_order:
                del wb[s]

    return out_path
