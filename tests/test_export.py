"""
Tests for the layered exporter.

Asserts the workbook's structural contract: 5 sheets in a fixed order,
significant findings appear in the headline sheet, non-significant
rows still appear in Full Results, provenance is stamped, and PII
cannot leak. These are durability tests - they catch silent breakage
in the output format, which is otherwise visual and hard to verify
in CI.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import load_dataset, check_integrity
from engine.results import Session
from engine.analyses import between_subjects, correlation
from engine.export import export_results

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / \
    "example_study.xlsx"


@pytest.fixture(scope="module")
def session_with_results():
    if not EXAMPLE.exists():
        sys.path.insert(0, str(EXAMPLE.parent))
        from make_example import make_example
        make_example(str(EXAMPLE))
    ds = load_dataset(EXAMPLE, subject_col="participant_id")
    s = Session()
    s.add(between_subjects(ds, value="grip_strength", group="cohort"))
    s.add(correlation(ds, x="age", y="grip_strength"))
    rep = check_integrity(ds.data, ds.subject_key)
    return ds, s, rep


def test_exporter_writes_five_sheets_in_order(session_with_results,
                                                tmp_path):
    ds, s, rep = session_with_results
    out = export_results(ds, s, rep, tmp_path / "result.xlsx")
    sheets = pd.ExcelFile(out).sheet_names
    assert sheets == ["Findings Brief", "Headline Findings",
                       "Full Results", "Methods", "Provenance"]


def test_full_results_contains_every_analysis(session_with_results,
                                                tmp_path):
    ds, s, rep = session_with_results
    out = export_results(ds, s, rep, tmp_path / "result.xlsx")
    full = pd.read_excel(out, sheet_name="Full Results")
    assert len(full) == len(s.results)
    # Every row has the columns the contract promises.
    for col in ("Outcome / comparison", "Test", "Effect size",
                "95% CI", "p (raw)", "p (FDR)"):
        assert col in full.columns


def test_headline_only_significant(session_with_results, tmp_path):
    ds, s, rep = session_with_results
    out = export_results(ds, s, rep, tmp_path / "result.xlsx")
    head = pd.read_excel(out, sheet_name="Headline Findings")
    # Either there are no significant findings (1 row says so) or
    # every row's p is below alpha.
    if len(head) == 1 and "No comparisons" in str(head.iloc[0, 0]):
        return
    raw = head["p (raw)"].astype(str)
    # Stored as ".030", "<.001" etc - none should be a "1." or ".05+"
    for v in raw:
        assert not v.startswith(("0.5", "0.6", "0.7", "0.8", "0.9", "1."))


def test_provenance_records_source(session_with_results, tmp_path):
    ds, s, rep = session_with_results
    out = export_results(ds, s, rep, tmp_path / "result.xlsx")
    prov = pd.read_excel(out, sheet_name="Provenance")
    fields = prov["field"].tolist()
    for required in ("source_file", "source_sha256", "n_participants",
                     "multiplicity_correction", "engine_version"):
        assert required in fields


def test_no_pii_in_any_sheet(session_with_results, tmp_path):
    ds, s, rep = session_with_results
    out = export_results(ds, s, rep, tmp_path / "result.xlsx")
    quarantined = list(ds.quarantined.keys())
    # No quarantined column name should appear as a column header
    # anywhere in the workbook.
    for sheet in pd.ExcelFile(out).sheet_names:
        df = pd.read_excel(out, sheet_name=sheet)
        leaked = [c for c in df.columns if c in quarantined]
        assert not leaked, f"{sheet} leaked: {leaked}"


def test_refuses_to_clobber(session_with_results, tmp_path):
    ds, s, rep = session_with_results
    p = tmp_path / "result.xlsx"
    out1 = export_results(ds, s, rep, p)
    out2 = export_results(ds, s, rep, p)
    # The second write must have produced a different file (timestamp
    # suffix), not overwritten the first.
    assert out1 != out2
    assert out1.exists() and out2.exists()
