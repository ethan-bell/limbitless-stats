# Limbitless Universal Statistical Analysis

A conservative, assumption-checked statistics tool built to outlive its
author. A non-programmer drives it through a local web page; the
statistical engine underneath is a tested Python package that works
independently of the UI.

---

## Quick start (for the non-programmer)

**Easiest (macOS, using the bundled dependencies):** double-click
**`Start Limbitless Stats.command`**. It runs the tool from the bundled
`.venv-1` environment, so there is nothing to install — you only need
python.org Python 3.13 for macOS present on the machine. Your browser
opens automatically; nothing goes to the internet.

**Or, the manual way (any OS):**

1. Install Python 3.11+ once, then in this folder run:

   ```
   pip install -r requirements.txt
   ```

2. Start the tool:

   ```
   python webapp/server.py
   ```

   Your browser opens automatically. Nothing goes to the internet; your
   data stays on this computer.

3. Follow the five numbered steps on the page: load file -> describe the
   study (pick columns from menus) -> integrity check -> choose an
   analysis -> read results and export.

The exported workbook is de-identified and carries a provenance sheet
(what file, when, which software versions, which correction) so any
number in it can be traced back later.

---

## What it does

| Step | What happens |
|------|--------------|
| Load | Identifiers are removed immediately; PII and free-text columns are quarantined and shown to you. |
| Describe | You pick the participant ID and grouping/factor columns from dropdowns of your actual file. |
| Score instruments | (Optional) Declare which columns are SUS, GUESS-55, SPGQ, IEQ, UEQ, NASA-TLX, the Edinburgh Handedness Inventory, the Wheelchair Skills Test, or a custom questionnaire you define (subscales + reverse-keys + scale). Text-coded answers (e.g. "Strongly agree") are converted to numbers in a visible, confirm-first step. Subscale scores are added as analysis columns. Save as a study template so a future export only needs the columns re-pointed. |
| Integrity | Out-of-range values, duplicates, tiny groups, ordinal-looking covariates, heavy missingness are reported; blocking issues must be resolved. |
| Analyse | Only the analyses your study supports are offered. Assumptions are checked automatically. Scored subscales are analysable like any other column. |
| Results | Plain-language summary, the test used and *why*, effect size with CI, and a sentence for your methods section. |

### Instrument templates (replaces the old master-input paste)

Previously each study meant pasting a Qualtrics block into a spreadsheet
in a memorised column order. Now you declare the mapping once in the UI;
it is validated (a wrong item count is blocked, not silently scored),
formatting-tolerant (`sus_1` / `SUS 1` / `SUS_1` are the same column),
and saved to `templates/<study>.json`. Next year's export with
different Qualtrics question IDs only needs the columns re-pointed - the
scoring logic, reverse-keys, and subscale structure are fixed and
tested. GUESS-55 scoring is verified to reproduce the lab's validated
legacy output exactly on real data.

Analyses available: compare independent groups; compare two
within-participant conditions; group x repeated factor (e.g. cohort x
trial); correlation; correlation matrix (a set of X x a set of Y, run
overall and within each level of a grouping factor, participant-level,
Spearman/Pearson, FDR within each matrix); ANCOVA (covariate-adjusted
comparison); multiple regression.

---

## Project map

```
engine/              The statistics. Knows nothing about the UI. Fully tested.
  dataset.py         PII-safe loading + de-identification.
  integrity.py       Mandatory data-quality gate.
  scoring.py         SUS, NASA-TLX, GUESS/SPGQ, IEQ, UEQ, WST, Edinburgh handedness, Cronbach.
  recode.py          Text-label -> number safety net (visible, confirm-first).
  reshape.py         Wide -> long multi-factor reshape (confirm-gated, tagged).
  expand.py          Delimited multi-select -> 0/1 indicator columns (confirm-gated).
  stats_core.py      Assumption checks + effect sizes with CIs.
  columns.py         Tolerant column-name matching (see DECISIONS #11).
  analyses/          One file per analysis path.
  results.py         Result container + automatic multiplicity registry.
  export.py          Provenance-stamped, PII-safe export.
webapp/              Thin local shell. No statistics here.
  server.py          Built-in HTTP server; marshals JSON to the engine.
  index.html         Single-page picker-driven wizard.
scripts/             Study-specific helpers run by hand, NOT part of the engine.
  score_matching.py  Grades a per-study matching task into numeric columns (DECISIONS #19).
tests/               Run: python -m pytest tests/ -q
examples/            Synthetic dataset generator (no IRB concern).
docs/
  DECISIONS.md       Why every statistical choice was made. Read before changing anything.
  QUALTRICS_GUIDE.md How to build the survey so exports drop in cleanly.
  HANDOVER.docx      For the next maintainer.
```

The split is deliberate: if `webapp/` ever rots, the engine remains
correct, usable from a script or notebook, and independently tested.

---

## Using the engine without the UI (for a programmer)

```python
from engine import load_dataset, check_integrity
from engine.analyses import between_subjects
from engine.results import Session

ds = load_dataset("study.xlsx", subject_col="participant_id")
print(check_integrity(ds.data, ds.subject_key, group_cols=["cohort"]).as_text())

s = Session()
r = s.add(between_subjects(ds, value="grip_strength", group="cohort"))
print(r.plain_summary)            # plain-language result
print(r.methods_sentence)         # paste-ready for a paper
print(s.corrected_table())        # raw + FDR-adjusted p-values
```

---

## Config-driven runs (headless CLI)

A whole study can be run from one config, with no clicking:

```
python -m engine.run --config config.yaml --input study.xlsx --out results.xlsx
python -m engine.run --config config.yaml --input study.xlsx --dry-run
```

`--dry-run` prints the **analysis plan** — every outcome × grouping factor,
the chosen test (with its Shapiro/Levene reason), per-group n, and missing-
data severity — *without running anything*, so coverage can be checked up
front. The fully-resolved config is echoed into the workbook's **Provenance**
sheet, so a run is reproducible from the output alone. The same config
drives the web UI's step-4a outcome picker.

`config.yaml` (commented) is the single source of truth. Every key is
optional; omitting it takes the default, and the defaults reproduce the
engine's original behaviour. Options:

| Key | Allowed values | Default | Notes |
|---|---|---|---|
| `grouping_factors` | list of column names | `[]` (≥1 required) | each factor is its own family of comparisons |
| `interactions` | list of `A*B` | `[]` | A-within-each-level-of-B (and vice-versa) cell contrasts |
| `outcomes.include` | list of columns | `[]` | admits **any** continuous column (e.g. `Score`), not just scales |
| `outcomes.exclude` | list of columns | `[]` | drop a column (e.g. `guess_51`) |
| `outcomes.auto_scored_subscales` | `true`/`false` | `true` | promote computed subscales (`sus_score`, `guess_overall`, …) |
| `outcomes.promote_unmapped_items` | `true`/`false` | `false` | raw items (`guess_51`, `sus_1`) never become outcomes unless `include`d |
| `scales` | `{NAME: {subscale: [items]}}` | `{}` | override/extend built-in SUS/GUESS/SPGQ maps; incomplete map = startup error |
| `test_selection.mode` | `auto_normality` \| `parametric` \| `nonparametric` | `auto_normality` | normality-gated by default |
| `test_selection.normality_alpha` | float | `0.05` | Shapiro-Wilk threshold |
| `test_selection.variance_test` | `levene_median` \| `levene_mean` \| `none` | `levene_median` | |
| `effect_size` | `hedges_g` \| `cohens_d_av` \| `both` | `hedges_g` | |
| `ci_target` | `effect_size` \| `mean_difference` \| `both` | `effect_size` | `mean_difference`/`both` adds a mean-difference CI column |
| `pairwise.gate` | `always` \| `omnibus_p_below` | `omnibus_p_below` | |
| `pairwise.threshold` | float | `0.10` | run pairwise when omnibus p < this |
| `multiplicity.method` | `fdr_bh` \| `holm` \| `bonferroni` \| `none` | `fdr_bh` | |
| `multiplicity.scope` | `global` \| `per_outcome` \| `per_grouping_factor` | `per_grouping_factor` | which comparisons share one correction family |
| `output.sheets` | subset of the 5 sheet names | all 5 | Provenance is always written |
| `output.per_participant_scores` | `true`/`false` | `false` | |
| `output.decimals` | int | `4` | precision of added numeric columns |
| `missing_data.strategy` | `listwise_per_comparison` | same | |
| `missing_data.{info,warn,block}_at` | fraction | `0.10` / `0.25` / `0.50` | INFO/WARNING/BLOCKING thresholds |

The config is validated at startup: unknown columns, incomplete scale
maps, and grouping factors with fewer than two levels are reported (all at
once) before any analysis runs. A sample for the Redline dataset (groups by
Cohort and Gender, includes `Score`, excludes `guess_51`, Hedges' g with the
mean-difference CI) is in `configs/redline.yaml`.

---

## Data format notes

- One participant-ID column is required (any name; detected
  automatically, or pick it in step 2).
- For within-subject / mixed analyses, the repeated factor must be in
  **long format**: one row per participant per condition, with a column
  naming the condition (e.g. a `trial` column with values 1/2/3, or a
  `side` column with R/L) and a single measure column. Wide layouts can be
  reshaped to long in-tool (step 2c): select the repeated columns and it
  detects the factors and measures from their names — including **several
  at once** (`rightscore_trial1` → `side` + `trial`, with `score` and
  `grip` each their own column) — shows a preview to confirm, warns about
  any unbalanced/missing cells (never fabricating rows), and tags the
  result so it can't be misused in a between-groups test.
- A **multi-select** column that stores several codes as one delimited
  string (e.g. `activites = "1,2,8"`) can be expanded in-tool (step 2d)
  into 0/1 indicator columns (`activites_1`, `activites_2`, …) so it
  becomes a usable predictor/covariate/outcome. You pick the column and
  confirm; it guards against decimal-comma ambiguity (`"2,4"` vs 2.4) and
  free-text columns, and the transform is recorded in the export
  provenance.
- Column names are matched tolerantly: `grip_strength`, `GripStrength`,
  and `Grip Strength` are the same column. A genuinely different name
  (`grip` vs `grip_strength`) is **not** guessed — the tool stops and
  suggests, so you confirm the right variable.

---

## Durability

- Pinned dependencies in `requirements.txt`.
- 100+ tests with hand-computed expected values (plus skippable
  exact-reproduction checks against the lab's real legacy output); run
  them after any dependency upgrade before trusting output.
- Deterministic output (fixed bootstrap seed, stable ordering).
- Every design choice is justified in `docs/DECISIONS.md` with
  references.
- No build step, no framework, no internet — only Python and a browser.
