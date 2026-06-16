#!/usr/bin/env python3
"""
Local web shell for the Limbitless statistics engine.

Deliberately dependency-light and boring: Python's built-in HTTP server,
no framework, no build step, no internet. It contains NO statistics - it
only marshals JSON between the browser and the engine package. If this
file rots in five years, the engine is still independently usable and
tested; that separation is the point.

Run:  python webapp/server.py   (opens the browser automatically)
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import load_dataset, check_integrity
from engine import instruments, recode, reshape, expand
from engine.columns import ColumnNotFound
from engine.results import Session
from engine.export import export_results
from engine.analyses import (
    between_subjects, within_subjects, correlation,
    ancova, multiple_regression, mixed_design,
    correlation_matrix, participant_summaries,
)

# In-memory session state. Single-user local tool, so this is fine and
# keeps the design simple. Nothing is persisted except what the user
# explicitly exports.
STATE: dict = {"dataset": None, "session": None, "integrity": None}

INDEX = (Path(__file__).parent / "index.html").read_text()


def _json(handler, obj, code=200):
    body = json.dumps(obj, default=str).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _df_records(df, limit=None):
    d = df.head(limit) if limit else df
    return {"columns": list(map(str, d.columns)),
            "rows": d.astype(object).where(d.notna(), None).values.tolist()}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):           # quiet console
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = INDEX.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        try:
            payload = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            payload = {}
        route = self.path
        try:
            handler = getattr(self, f"api_{route.strip('/').replace('/', '_')}",
                              None)
            if handler is None:
                return _json(self, {"error": f"unknown route {route}"}, 404)
            handler(payload)
        except ColumnNotFound as e:
            _json(self, {"error": str(e),
                         "suggestions": getattr(e, "suggestions", [])}, 400)
        except Exception as e:
            _json(self, {"error": str(e),
                         "trace": traceback.format_exc()}, 400)

    # ---- API endpoints ------------------------------------------------

    def api_upload(self, p):
        """Accepts a base64 spreadsheet, loads + de-identifies it."""
        import base64
        data = base64.b64decode(p["file_b64"])
        suffix = Path(p.get("filename", "upload.xlsx")).suffix or ".xlsx"
        tmp = Path(tempfile.mkdtemp()) / f"input{suffix}"
        tmp.write_bytes(data)

        # Peek at columns so the UI can offer a subject-ID dropdown.
        import pandas as pd
        if suffix.lower() in (".csv", ".tsv"):
            head = pd.read_csv(tmp, nrows=5)
        else:
            head = pd.read_excel(tmp, nrows=5)
        STATE["_pending_path"] = str(tmp)
        STATE["_pending_cols"] = [str(c).strip() for c in head.columns]
        _json(self, {"columns": STATE["_pending_cols"]})

    def api_setup(self, p):
        """Finalize loading with the chosen subject column."""
        ds = load_dataset(STATE["_pending_path"],
                          subject_col=p["subject_col"])
        STATE["dataset"] = ds
        STATE["session"] = Session()
        cols = ds.analysis_columns
        _json(self, {
            "n_participants": ds.n_subjects,
            "analysis_columns": cols,
            "quarantined": ds.quarantined,
            "source_name": ds.source_name,
        })

    def api_integrity(self, p):
        ds = STATE["dataset"]
        rep = check_integrity(
            ds.data, ds.subject_key,
            likert_specs=p.get("likert_specs") or None,
            group_cols=p.get("group_cols") or None,
        )
        STATE["integrity"] = rep
        _json(self, {
            "findings": [
                {"severity": f.severity, "column": f.column,
                 "message": f.message} for f in rep.findings],
            "has_blocking": bool(rep.blocking),
        })

    # ---- Instrument templates ---------------------------------------

    def api_instruments_list(self, p):
        """Catalogue of supported scored instruments for the menu."""
        _json(self, {"instruments": instruments.INSTRUMENTS})

    def api_instruments_validate(self, p):
        """Validate a declared instrument->columns mapping. Returns
        per-instrument ok/messages so the UI can block scoring on a
        bad mapping rather than silently scoring it."""
        ds = STATE["dataset"]
        avail = ds.analysis_columns
        configs = p.get("configs") or {}
        results = {}
        for inst, cols in (p.get("mappings") or {}).items():
            v = instruments.validate_mapping(inst, cols, avail,
                                             config=configs.get(inst))
            results[inst] = {"ok": v.ok, "resolved": v.resolved,
                             "messages": v.messages}
        _json(self, {"results": results})

    def api_instruments_detect_labels(self, p):
        """Detect text-coded columns among the declared instruments and
        propose a label->number mapping. The UI shows this and requires
        the user to confirm/edit it before scoring - the conversion is
        never silent (see engine.recode / DECISIONS #18)."""
        ds = STATE["dataset"]
        avail = ds.analysis_columns
        configs = p.get("configs") or {}
        text_cols, per_instrument = [], {}
        for inst, cols in (p.get("mappings") or {}).items():
            v = instruments.validate_mapping(inst, cols, avail,
                                             config=configs.get(inst))
            if not v.ok:
                continue
            tcols = recode.detect_text_columns(ds.data, v.resolved)
            if tcols:
                per_instrument[inst] = tcols
                text_cols.extend(tcols)
        text_cols = list(dict.fromkeys(text_cols))
        labels = recode.distinct_labels(ds.data, text_cols)
        proposed = recode.propose_mapping(labels)
        _json(self, {
            "has_text": bool(text_cols),
            "text_columns": text_cols,
            "per_instrument": per_instrument,
            "mapping": [{"label": l, "proposed": proposed[l]}
                        for l in labels],
            "all_proposed": (all(proposed[l] is not None for l in labels)
                             if labels else True),
        })

    def api_instruments_score(self, p):
        """Score every validated instrument and attach the resulting
        subscale columns to the dataset for downstream analysis.

        If the request carries a confirmed ``recode`` (label->number)
        map, text-coded instrument columns are converted to numbers
        FIRST. The conversion is all-or-nothing: an unmapped label makes
        engine.recode raise rather than silently produce blanks."""
        ds = STATE["dataset"]
        avail = ds.analysis_columns
        configs = p.get("configs") or {}
        recoded_cols = []
        recode_map = p.get("recode")
        if recode_map:
            text_cols = []
            for inst, cols in (p.get("mappings") or {}).items():
                v = instruments.validate_mapping(inst, cols, avail,
                                                 config=configs.get(inst))
                if v.ok:
                    text_cols.extend(
                        recode.detect_text_columns(ds.data, v.resolved))
            text_cols = list(dict.fromkeys(text_cols))
            if text_cols:
                ds.data = recode.apply_recode(ds.data, text_cols, recode_map)
                recoded_cols = text_cols
        scored, warnings, errs = [], [], []
        for inst, cols in (p.get("mappings") or {}).items():
            v = instruments.validate_mapping(inst, cols, avail,
                                             config=configs.get(inst))
            if not v.ok:
                errs.append({"instrument": inst, "messages": v.messages})
                continue
            res = instruments.score_instrument(inst, ds.data, v.resolved,
                                               config=configs.get(inst))
            # Merge subscale columns onto the de-identified frame by
            # row position (one row per participant in wide survey data).
            for c in res.columns:
                ds.data[c] = res[c].values
                scored.append(c)
            w = res.attrs.get("guess_warning")
            if w:
                warnings.append(w)
        STATE["_scored_cols"] = scored
        _json(self, {
            "scored_columns": scored,
            "recoded_columns": recoded_cols,
            "warnings": warnings,
            "errors": errs,
            "analysis_columns": ds.analysis_columns,
        })

    def api_instruments_save_template(self, p):
        out = ROOT / "templates" / (
            "".join(ch for ch in p.get("study", "study")
                    if ch.isalnum() or ch in " _-").strip()
            .replace(" ", "_") + ".json")
        path = instruments.save_template(
            out, p.get("study", "study"), p.get("mappings") or {},
            configs=p.get("configs") or {})
        _json(self, {"path": str(path)})

    def api_instruments_load_template(self, p):
        ds = STATE["dataset"]
        tdir = ROOT / "templates"
        tdir.mkdir(exist_ok=True)
        templates = sorted(str(x.name) for x in tdir.glob("*.json"))
        if "name" not in p:
            _json(self, {"templates": templates})
            return
        tpl = instruments.load_template(tdir / p["name"])
        applied = instruments.apply_template(tpl, ds.analysis_columns)
        _json(self, {
            "study": tpl.get("study"),
            "mappings": tpl.get("mappings"),
            "configs": tpl.get("configs", {}),
            "validation": {k: {"ok": v.ok, "messages": v.messages,
                               "resolved": v.resolved}
                           for k, v in applied.items()},
        })

    # ---- Wide -> long reshape (repeated measures) -------------------

    def api_reshape_propose(self, p):
        """Propose how to reshape the user-selected wide columns into long
        form. Detects multiple repeated factors and measures from the
        column names; mutates nothing - the long frame is built only on
        confirm via api_reshape_apply (DECISIONS #21)."""
        from engine.columns import resolve
        ds = STATE["dataset"]
        avail = ds.analysis_columns
        cols = [resolve(c, avail) for c in (p.get("columns") or [])]
        spec = reshape.propose_long_spec(ds, cols)
        spec["resolved_columns"] = cols
        _json(self, spec)

    def api_reshape_apply(self, p):
        """Apply a CONFIRMED reshape, replacing the dataset with a
        long-format one tagged as repeated-measures. Resets the analysis
        session because prior results referred to the wide frame."""
        from engine.columns import resolve
        ds = STATE["dataset"]
        avail = ds.analysis_columns
        cols = [resolve(c, avail) for c in (p.get("columns") or [])]
        new = reshape.reshape_to_long(ds, cols)
        STATE["dataset"] = new
        STATE["session"] = Session()
        rm = new.repeated_measures
        _json(self, {
            "n_rows": int(len(new.data)),
            "n_participants": new.n_subjects,
            "analysis_columns": new.analysis_columns,
            "factors": rm["factors"],
            "measures": rm["measures"],
        })

    # ---- Expand a multi-select column into 0/1 indicators -----------

    def api_expand_propose(self, p):
        """Preview expanding a delimited multi-select column into 0/1
        indicator columns. Mutates nothing; the columns are created only
        on confirm via api_expand_apply (DECISIONS #23)."""
        from engine.columns import resolve
        ds = STATE["dataset"]
        col = resolve(p["column"], ds.analysis_columns)
        spec = expand.propose_expand(
            ds.data, col, delimiter=p.get("delimiter") or None,
            codebook=p.get("codebook") or None)
        _json(self, spec)

    def api_expand_apply(self, p):
        """Apply a CONFIRMED expansion, replacing the dataset with one
        whose multi-select column became numeric 0/1 indicators. The
        transform is recorded in provenance. The analysis session is kept
        (the expansion is additive, not a structural reshape)."""
        from engine.columns import resolve
        ds = STATE["dataset"]
        col = resolve(p["column"], ds.analysis_columns)
        new = expand.expand_dataset(
            ds, col,
            delimiter=p.get("delimiter") or None,
            codebook=p.get("codebook") or None,
            drop_original=bool(p.get("drop_original", True)),
            empty=p.get("empty") or "zeros",
            confirm_decimal=bool(p.get("confirm_decimal")),
            allow_free_text=bool(p.get("allow_free_text")))
        STATE["dataset"] = new
        tag = new.transforms[-1]
        _json(self, {
            "analysis_columns": new.analysis_columns,
            "indicator_columns": tag["indicator_columns"],
            "source_column": tag["source_column"],
            "dropped": tag["drop_original"],
        })

    def api_participant_summaries(self, p):
        """Collapse a reshaped (long) frame to one row per participant with
        per-measure summary columns (mean + per-factor-level, + dominant/
        non-dominant if a dominance column is present), so reshaped measures
        can be correlated without pseudoreplication. Replaces the dataset
        and resets the session (structural transform, like reshape)."""
        ds = STATE["dataset"]
        before = set(ds.analysis_columns)
        dom = p.get("dominance_col") or next(
            (c for c in ds.data.columns if str(c).lower() in
             ("dominant_arm", "dominant", "dominant_hand", "dominant_side")),
            None)
        new = participant_summaries(ds, dominance_col=dom,
                                    dominance_map=p.get("dominance_map") or None)
        STATE["dataset"] = new
        STATE["session"] = Session()
        added = [c for c in new.analysis_columns if c not in before]
        _json(self, {
            "analysis_columns": new.analysis_columns,
            "n_participants": new.n_subjects,
            "added": added,
            "dominance_col": dom,
        })

    def api_correlation_matrix(self, p):
        """Every pairwise X x Y correlation at the participant level, overall
        and within each level of `by`, FDR-corrected within each matrix.
        Returns one result block per stratum (its table is the matrix)."""
        ds = STATE["dataset"]
        sess = STATE["session"]
        results = correlation_matrix(
            ds, x_vars=p.get("x") or [], y_vars=p.get("y") or [],
            method=p.get("method") or "spearman",
            by=p.get("by") or None,
            aggregate=p.get("aggregate") or "mean")
        for r in results:
            sess.add(r)
        _json(self, {"results": [
            {"name": r.name, "test_used": r.test_used, "reason": r.reason,
             "p_value": r.p_value, "effect": r.effect,
             "plain_summary": r.plain_summary,
             "methods_sentence": r.methods_sentence, "notes": r.notes,
             "table": _df_records(r.table, limit=500)}
            for r in results]})

    def api_analyze(self, p):
        ds = STATE["dataset"]
        sess = STATE["session"]
        kind = p["kind"]
        a = p.get("args", {})
        if kind == "between":
            r = between_subjects(ds, a["value"], a["group"])
        elif kind == "within":
            r = within_subjects(ds, a["value"], a["condition"],
                                a["level_a"], a["level_b"])
        elif kind == "correlation":
            r = correlation(ds, a["x"], a["y"])
        elif kind == "mixed":
            r = mixed_design(ds, a["value"], a["within"],
                             a.get("between") or None)
        elif kind == "ancova":
            r = ancova(ds, a["value"], a["group"], a["covariates"])
        elif kind == "regression":
            r = multiple_regression(ds, a["outcome"], a["predictors"])
        else:
            return _json(self, {"error": f"unknown analysis {kind}"}, 400)
        sess.add(r)
        _json(self, {
            "name": r.name, "test_used": r.test_used, "reason": r.reason,
            "p_value": r.p_value, "effect": r.effect,
            "plain_summary": r.plain_summary,
            "methods_sentence": r.methods_sentence,
            "notes": r.notes,
            "table": _df_records(r.table, limit=200),
        })

    def api_columns_classify(self, p):
        """Classify analysis columns for the step-4a outcome picker, using
        the same Python resolver the CLI uses (engine.plan): scored
        subscales are pre-selectable outcomes, raw questionnaire items are
        NOT auto-promoted (the guess_51 leak), everything else numeric is
        available. This replaces the front-end's prefix regex."""
        from engine import plan as _plan
        ds = STATE["dataset"]
        cols = list(ds.analysis_columns)
        scored = [c for c in cols if _plan.is_scored_subscale(c)]
        raw = [c for c in cols if _plan.is_raw_item(c)]
        other = [c for c in cols if c not in scored and c not in raw]
        _json(self, {"scored": scored, "raw_items": raw,
                     "other": other, "all": cols})

    def api_levels(self, p):
        """Distinct values of a column, for within-subject level pickers."""
        ds = STATE["dataset"]
        from engine.columns import resolve
        col = resolve(p["column"], ds.data.columns)
        vals = sorted(ds.data[col].dropna().unique().tolist(),
                      key=str)
        _json(self, {"column": col, "levels": vals[:50]})

    def api_auto_compare(self, p):
        """Run an omnibus comparison per outcome, plus pairwise
        follow-ups where the omnibus permits. Mirrors what a manual
        sweep would produce, but in one click."""
        from engine import compare_across_groups

        ds = STATE["dataset"]
        sess = STATE["session"]
        group = p["group"]
        outcomes = p.get("outcomes") or []
        cohort_filter = p.get("cohort_filter")
        # Filter values come back from the browser as strings; coerce
        # to the dtype of the group column so .isin matches numeric
        # cohort codes like 1, 2, 3.
        if cohort_filter:
            target_dtype = ds.data[group].dtype
            try:
                cohort_filter = [target_dtype.type(x)
                                 for x in cohort_filter]
            except Exception:
                pass

        before = len(sess.results)
        messages: list = []
        compare_across_groups(ds, outcomes=outcomes, group=group,
                              session=sess,
                              cohort_filter=cohort_filter,
                              collapse_repeated=bool(p.get("collapse")),
                              messages=messages)
        new_results = sess.results[before:]
        _json(self, {
            "results": [
                {"name": r.name, "test_used": r.test_used,
                 "reason": r.reason, "p_value": r.p_value,
                 "effect": r.effect,
                 "plain_summary": r.plain_summary,
                 "methods_sentence": r.methods_sentence,
                 "notes": r.notes,
                 "table": _df_records(r.table, limit=200)}
                for r in new_results
            ],
            "messages": messages,
        })

    def api_export(self, p):
        ds, sess, rep = (STATE["dataset"], STATE["session"],
                         STATE["integrity"])
        out = ROOT / "results" / "analysis_results.xlsx"
        out.parent.mkdir(exist_ok=True)
        path = export_results(ds, sess, rep or check_integrity(
            ds.data, ds.subject_key), out)
        _json(self, {"path": str(path),
                     "corrected": _df_records(sess.corrected_table())})


def main(port=8000, max_tries=20):
    # If a previous run is still holding the port (a common cause of
    # "[Errno 48] Address already in use"), quietly try the next one.
    srv = None
    for candidate in range(port, port + max_tries):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", candidate), Handler)
            port = candidate
            break
        except OSError:
            continue
    if srv is None:
        sys.exit(
            f"Could not find a free port in {port}-{port + max_tries - 1}. "
            "Close other running copies of this app and try again."
        )
    url = f"http://127.0.0.1:{port}/"
    print(f"Limbitless Stats running at {url}")
    print("Close this window (Ctrl+C) when finished.")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
