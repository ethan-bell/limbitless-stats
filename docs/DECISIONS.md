# Statistical & Design Decisions

This file records *why* the engine behaves the way it does. It exists so
that a successor does not "fix" a deliberate choice. If you change
something here, update this file in the same commit.

---

## 1. Welch's t-test is the default; Student's is not offered

Equal population variances are rarely true and the test for them is
underpowered at small n. Welch's t controls Type I error well even when
variances and group sizes are unequal, at almost no cost when they are
equal. There is no defensible reason to assume equal variance, so the
option to do so is intentionally absent.

## 2. Assumption checks are mandatory, not optional

Every comparison runs Shapiro-Wilk (normality) and Levene (variance) and
**reports both the parametric and the nonparametric result**, then states
which it recommends and why. This mirrors the workflow the lab already
performed by hand (Shapiro -> Wilcoxon/Mann-Whitney). It is not a flag the
user can forget, because forgetting it was the original failure mode.

## 3. Nonparametric fallback is automatic when normality fails

If any group fails Shapiro (or n < 3, or zero variance), the rank-based
test is the *reported* result. The parametric value is still shown in the
notes for transparency. The reader is never left to guess what the
recommendation rests on.

## 4. Effect sizes always include a confidence interval

A point estimate without an interval is half an answer, and at the small
samples this lab runs the interval is often the more honest number.
Hedges' g (not raw Cohen's d) is used for independent samples because the
small-sample bias correction is material below ~n=20. CIs that have no
clean analytic form are bootstrapped with a fixed seed (see #9).

## 5. Pseudoreplication is prevented structurally, not by warning

Every comparison aggregates to **one value per participant** before any
test. n is therefore always the number of participants, never
participants x trials x measures. This is enforced in code
(`_per_subject`) and asserted by a test
(`test_within_subjects` checks `n_pairs == n_subjects`). The legacy tool's
first README example committed exactly this error; it is now impossible
through the supported paths.

## 6. Multiplicity correction is applied by default (scoped by family)

Every p-value produced in a run is registered for Benjamini-Hochberg FDR
correction, applied automatically (the legacy opt-in flag meant it was
never used), and the export shows raw and adjusted p-values together with
the method named. The correction is **scoped by family**, not pooled
across the whole session — see #24 for why and how.

## 7. Conservatism over output

- Group with < 3 participants: **blocked** (cannot be tested at all).
- Group with 3-4 participants: **warned**, nonparametric only, unstable
  effect sizes flagged.
- Out-of-range Likert values, all-empty columns: **blocking**.
- Regression/ANCOVA below ~5 participants per predictor (min 10):
  **refused**.

A tool that stops and explains is more valuable to a successor than one
that returns a confident wrong number. This trades against "the tool did
something for me" and that trade is intentional.

## 8. Transparent test selection (never a black box)

Every result records `test_used` and `reason`. The UI shows both. The
good academic tools in this space (SDA-V2, DBERlibR) expose the decision;
the AI-chatbot tools hide it and that is their weakness. For output that
goes into papers, the reviewer and future-you must be able to see what
ran and why.

## 9. Determinism

All bootstraps use a fixed seed (`stats_core._BOOT_SEED`) and outputs are
stably ordered. Identical input produces byte-identical output, which is
a precondition for reproducibility.

## 10. De-identification by construction, not on export

Identifiers are replaced with opaque keys (`P0001`...) at load time and
do not exist in the analysis layer. PII / operational / free-text columns
are quarantined at ingest and structurally excluded from analysis and
export. `Dataset.export_safe()` raises rather than emit a quarantined
column. "De-identify on the way out" was rejected because it can be
forgotten; "never have identifiers in the analysis layer" cannot be.

Free-text columns are quarantined even though some encode analysable
information (e.g. a demographic "other" field). To analyse such a field,
code it into an explicit categorical column in the source data first.
This is the safe default and is deliberate.

## 11. Column-name resolution: formatting yes, synonyms no

`grip_strength` / `GripStrength` / `Grip Strength` resolve to the same
column silently (mechanical, safe). `grip` does **not** auto-map to
`grip_strength` — the tool stops and suggests, leaving the semantic
decision to a human. Silent semantic substitution is how the wrong
variable gets analysed unnoticed; `test_does_not_guess_synonyms` asserts
this never happens.

## 12. Scope: deliberately excluded

Out of scope, and why — not from inability but because they would mislead
at this lab's sample sizes or data types:

- **SEM / latent-variable models** — need n in the hundreds; this lab's
  studies are n = 10-54. Would produce confident garbage.
- **Logistic / Poisson / survival regression** — no binary, count, or
  time-to-event outcomes exist in the lab's data.
- **Bayesian methods, ML** — different paradigm; a half-correct version
  is worse than none.
- **Power analysis, plotting** — kept as separate concerns; coupling
  stats with figures is what bloated the legacy 1,300-line scripts.

ANCOVA and multiple regression *are* in scope: they are the two
regression capabilities the lab's data genuinely calls for (covariate
adjustment; multi-predictor models with covariates like age, grip,
baseline). This is a stronger scientific position than "include
everything."

## 13. Survey scoring is taken from the lab's validated code, not re-derived

GUESS-55 subscale membership, the item-15 reverse-key, and the
item-38-missing handling are copied verbatim from the lab's own
production script (`Redline3_6.py`). The engine's GUESS scorer was
verified to reproduce that script's output **exactly** on all 9
subscales across all 48 real Redline participants (not just synthetic
tests). Re-deriving a published instrument's structure from memory is
precisely the silent-corruption risk this project exists to prevent;
when in doubt the lab's validated code is the ground truth. SPGQ uses
prefix-based subscale means matching the same script. IEQ and the
Wheelchair Skills Test use standard published structure but their item
order must be confirmed per-survey via the instrument-template menu,
because Qualtrics question order varies between studies — the scorers
take explicit item lists rather than guessing from names.

> **Superseded by #18.** An earlier version of this paragraph said the
> Qualtrics text-label-to-number helper was *dropped* as a non-problem,
> because the one master input inspected at the time was already
> numeric. That generalised too far: raw exports such as
> `Haptics_Data.xlsx` do store text labels. The helper is now included
> as a visible, confirm-before-scoring step — see #18 for the full
> reasoning.

## 14. Ordinal-looking columns are flagged, not silently continuous

Banded age, education/employment codes, and 0-3 skill ratings are
integer-coded but not continuous. Using them as a linear covariate or
in Pearson correlation is a silent error. The integrity gate now warns
when a numeric column has few integer levels (especially with a name
like age/education/skill), steering the user to nonparametric or
group-comparison methods. The tool does not auto-block these (a coded
variable can legitimately be a grouping factor) — it makes the risk
visible, consistent with conservatism-as-transparency rather than
conservatism-as-prohibition.

## 15. Instrument templates: declare once, validate, reuse

The lab's old workflow pasted Qualtrics blocks into a master sheet in a
memorised column order - error-prone and unrepeatable. The replacement
is a per-study template: the user declares which columns are which
instrument once, the engine validates the item count BEFORE scoring (a
wrong count is blocked, never silently scored, because a mis-declared
instrument silently corrupts every downstream result), and the mapping
is saved as JSON. A future export with different Qualtrics question IDs
only needs the columns re-pointed; the scoring rules, reverse-keys and
subscale membership are fixed, tested, and (for GUESS-55) verified to
reproduce the lab's validated legacy output exactly on real data.

The template never auto-guesses which columns are an instrument -
mapping columns to an instrument is a semantic decision and stays with
the human, consistent with decision #11 (formatting is mechanical and
automatic; meaning is human and explicit).

## 16. UEQ is in scope; its item map is copied from the lab's code, not re-derived

The User Experience Questionnaire (UEQ; Laugwitz, Held & Schrepp, 2008)
is a fixed, published, 26-item instrument that recurs across the lab's
studies (it is in the haptics survey and will be in successors). That is
exactly the profile of an instrument that belongs in the universal
engine: published scoring, stable structure, repeated use. So it is
added as `score_ueq()` alongside SUS / GUESS / SPGQ / IEQ / WST.

As with GUESS (#13), the item -> scale assignment **and the per-item
polarity** are copied **verbatim** from the lab's validated haptics
script (`Haptics_Analysis.py`, `UEQ_ITEMS`), not re-derived from the
handbook. Re-typing a published instrument's reverse-key pattern from
memory is the silent-corruption risk this project exists to prevent. The
engine scorer was checked to reproduce the legacy `compute_ueq` output
**exactly** (max difference 0.0 across all six scales and the Pragmatic
/ Hedonic / Overall composites) on all real haptics participants, not
just synthetic tests.

Two UEQ-specific conventions are documented in the code so a successor
does not "simplify" them into a bug:

- **Polarity.** `"normal"` items have the negative term on the left and
  map `v = x - 4`; `"reverse"` items have the *positive* term on the
  left and map `v = 4 - x`. Both send a 1..7 response to -3..+3 with the
  positive direction consistent across items, so a uniformly-positive
  respondent scores +3 on every scale (asserted by a test). This
  `4 - x` reversal is **not** the same as `score_likert_mean`'s
  `(scale_max + 1) - x` reverse-coding and is deliberately kept separate
  from it; conflating the two would corrupt the scores.
- **Composites are means of scale means**, not of raw items: Pragmatic =
  mean(Perspicuity, Efficiency, Dependability); Hedonic =
  mean(Stimulation, Novelty); Overall = mean of all six. This matches
  the legacy code exactly.

Benchmark-category lookup (Excellent/Good/...) from the legacy script is
intentionally **not** ported: it is a descriptive labelling step, not
scoring, and coupling interpretive thresholds into the engine is the
kind of scope creep #12 warns against. The scale means are what flow
into analysis; a successor can compare them to the published benchmark
table by hand if desired.

## 17. UEQ item-10 survey wording (Haptic Language survey)

The lab's existing Haptic Language Qualtrics survey renders UEQ item 10
as "inventive : supportive", which is wrong: item 10 is the
Novelty-scale pair **"conventional : inventive"** (polarity `normal`),
and "supportive" is the *right* pole of item 11 ("obstructive :
supportive", Dependability). The displayed text conflates the two, but
it does **not** affect scoring of already-collected data: scoring keys
off item position/number, not the on-screen label, and item 10's
polarity is `normal` either way. The fix is a survey-text correction for
future collection only; it is documented in `docs/QUALTRICS_GUIDE.md`.

## 18. The text-label-to-number step (reversal of an earlier decision)

An earlier draft of #13 recorded that a Qualtrics text-label-to-number
ingest helper was **dropped** as a non-problem, on the grounds that the
lab's master-input paste workflow already delivered numeric columns.
That was true for the *Redline* master input inspected at the time. It
is **not** true in general: the raw haptics export (`Haptics_Data.xlsx`)
stores SUS and intuitiveness items as text ("Strongly disagree" ...
"Strongly agree"), and any already-collected file that was not
hand-recoded has the same shape. The Qualtrics guide
(`docs/QUALTRICS_GUIDE.md`) fixes this at the source for future studies,
but already-collected files need a safety net.

The reversal is scoped to stay inside the project's principles. The
conversion is **a visible, confirm-before-scoring step, never a silent
ingest**: when a declared instrument's columns are text, the tool
detects it, shows the proposed label -> number mapping (seeded from the
lab's validated `SUS_LIKERT` 5-point map), and requires the user to
confirm or edit it before any score is produced. This is the same
conservatism-as-transparency stance as test selection (#8) and column
resolution (#11): the mechanical part is automated, the semantic
decision ("does this label really mean a 4?") stays with the human and
is made visible. A silent text->number coercion was, and remains,
rejected — that is what would corrupt scores unnoticed. (See #13, whose
"dropped" note this supersedes.)

## 19. The matching-task scorer is deliberately OUTSIDE the universal engine

The haptics study includes a 9-pattern matching task graded against a
study-specific answer key (slot -> correct pattern ID), with a different
key for each condition. This is **not** added to the engine, and that
exclusion is a positive design choice, not an omission.

The engine's contract is that every scored instrument has a *fixed,
published, reusable* scoring rule (SUS, GUESS, UEQ ...). A matching-task
answer key has none of those properties: it is per-study knowledge, it
has no published structure to copy verbatim, and even the column ->
condition layout changes between studies (here it is also cohort-split).
Putting it in the engine would either hard-code one study's key into a
"universal" tool, or invite a future maintainer to guess a key - the
exact silent-corruption failure mode #13 guards against.

So it lives in `scripts/score_matching.py` as a pre-processing helper.
The lab runs it once to turn raw per-slot answers into a numeric
"number correct" column, then loads the resulting file into the
universal tool like any other measure; the scored column then flows
through the normal paired (with-vs-without) comparison, one value per
participant, no pseudoreplication. The helper takes the answer key
explicitly (never guesses it), refuses a key that does not cover every
column, and writes to a new file by default so the raw data is not
overwritten. It is verified to reproduce the lab's legacy
`compute_matching_scores` grading exactly on the real haptics data, and
has hand-computed unit tests.

This is the same boundary the project draws elsewhere: mechanical,
universal, published rules go in the tested engine; study-specific
semantic judgements stay with the human (or, here, in a small documented
script the human runs deliberately).

## 20. Custom instruments: universal scoring without re-deriving structure

The built-in scorers (SUS, GUESS, UEQ, ...) cover the instruments the
lab uses repeatedly, and each has its structure copied verbatim from
validated code (#13, #16). But a tool meant to outlive its author will
meet questionnaires nobody has hard-coded yet. Rather than force a code
change (and a new DECISIONS entry) for every one, there is a `custom`
instrument: the user declares, in the UI, the item columns (in order),
which 1-based item numbers form each subscale, which items are
reverse-keyed, and the scale maximum. The engine validates that spec and
scores it (`scoring.score_custom`, mean per subscale with
`(scale_max + 1) - x` reversal, plus an overall mean).

This does not weaken #13. The danger #13 guards against is the *engine*
silently inventing a published instrument's structure from memory. Here
the structure is **supplied explicitly by the human**, the same way they
would type it from a published scoring manual, and it is *validated*
before use: an item index outside the declared range, an empty subscale,
or reverse-keying without a scale maximum all block scoring rather than
corrupt it silently. This is the same line drawn in #11 and #15 -
mechanics are automated, meaning is human-and-explicit. The custom spec
is saved into the study template (`configs`) alongside the column
mapping, so a reused template re-scores identically.

Scope note: one custom instrument per study session (it is keyed, like
the others, by instrument name). A study needing two distinct ad-hoc
questionnaires at once would score one, then the other; supporting
multiple simultaneous custom instruments would need instance-keyed
mappings and is intentionally deferred until a real study needs it.

## 21. Guided wide->long reshape: confirmed, and tagged against misuse

The within-subject and mixed analyses need repeated factors in long
format (one row per participant per factor-level combination). Real
exports store them across column NAMES, often **more than one factor and
more than one measure at once** - e.g. `rightscore_trial1` encodes `side`
*and* `trial`, and the same sheet carries both `score` and `grip`. The
README told users to reshape by hand; that is error-prone and a wrong
reshape silently corrupts every repeated-measures result, so the tool
guides it (`engine.reshape`). Several properties make it safe:

1. **Confirmed, never silent (cf. #8, #11, #18).** `propose_long_spec`
   detects the factors/measures/levels from the selected column names and
   returns a *preview only* (factors, levels, measures, expected rows,
   warnings, a sample parse). Nothing changes until the user confirms;
   `reshape_to_long` is what actually builds the frame.

2. **Parse only the user-selected columns.** Survey items like
   `nasatlx_1..6`, `sus_1..10`, `handedness_1..10` end in `_<n>` and would
   be mis-read as a repeated index if the whole sheet were scanned. Only
   the columns the user selects are parsed; everything else rides along as
   an untouched id column.

3. **Truthful about unbalanced designs.** If `score` has trials 1-3 but
   `grip` only 1-2, the missing `grip @ trial 3` cells are left blank
   (NaN) and the proposal *warns*; rows are never fabricated, and no
   averaging happens during the reshape (one value per
   unit×factor-levels×measure cell).

4. **No participant silently dropped.** The pivot keys on a stable
   positional row id, not on a possibly-duplicated participant id or a
   NaN-bearing passenger column, so two rows that share an id (a real case
   in the multigesture file: 54 rows, 53 unique ids) stay distinct rather
   than collapsing 324 rows to 318.

5. **Tagged to prevent pseudoreplication (cf. #5).** A reshaped measure
   has one row per participant per factor-level combination. Fed into a
   between-groups test, the per-subject aggregation would silently average
   over those factors, collapsing the repeated structure. So
   `reshape_to_long` returns a Dataset tagged with
   `repeated_measures = {factors, measures, condition}`, and
   `between_subjects` refuses the measure columns, steering the user to
   within/mixed. The guard is precise: only the reshaped measures are
   blocked, so genuine between factors carried through (cohort, age, a
   scored subscale) stay analysable.

6. **Generalizes by config, not code.** Factor detection is a list of
   `(name, kind, regex)` where `kind` is `categorical` (level = matched
   text, e.g. right/left) or `index` (level = captured int, e.g.
   trial2→2). Defaults cover the categorical `side`, `condition`
   (with/without), `phase` (pre/post) and `hand`
   (dominant/non-dominant), plus numeric
   trial/time/session/run/block/trailing-`_N`, so most projects reshape
   with no config; an unusual factor is still a one-line addition. The
   word-style detectors require a non-letter boundary so a substring like
   `width` is not read as `with`; `side` uses only a leading boundary
   because its level is attached to the measure (`rightscore`→`right`).
   Measures stay fully general (any residual stem after factors strip).

Reshaping replaces the active dataset and resets the analysis session,
because results computed on the wide frame no longer describe the long
one. (An earlier version reshaped a single trailing factor and had the
user hand-edit a per-column measure/level table; the multi-factor
auto-detect with a read-only confirm preview replaces it.)

**Between-groups sweep on a reshaped measure (step 4a).** Selecting a
within-subject measure as a between-groups outcome must not silently do
nothing. The sweep now emits a per-outcome message explaining the
pseudoreplication and pointing to step 4 (mixed) — it never just drops
the outcome. An explicit, off-by-default "collapse repeated measures to
one value per participant (mean)" opt-in lets the user test it anyway:
the measure is averaged to one row per participant first (so the
reported n is the participant count, never the long-frame row count) and
labelled `{measure}_mean`. Collapsing is never automatic, consistent
with conservatism-as-transparency.

## 22. NASA-TLX and Edinburgh Handedness exposed as instrument templates

Both scorers already existed and were tested in `engine.scoring`; they
are now declarable from the instrument menu like the other instruments
(#15), so a study using them needs no code. Two instrument-specific
points are handled the project's way - visible, not guessed:

- **NASA-TLX response scale is a confirmed config, not an assumption.**
  The raw TLX rescales each dimension to 0-100 before averaging, which
  requires knowing the source scale (21-point 0-20 vs 0-100). Rather
  than guess (or silently mis-scale a 0-100 survey as if it were 0-20),
  the user picks the scale maximum in the UI; it defaults to 0-20 (the
  handbook raw form the lab's legacy code used) and is saved with the
  template. Only the unweighted **Raw TLX** is produced - the pairwise
  weighting procedure is out of scope. **Performance is not auto-
  reversed**, because whether it needs reversing depends on how the item
  was anchored in the specific survey: a standard TLX anchors Performance
  good->poor (already in the workload direction, no reversal), while a
  survey that asks "how successful" anchors it the opposite way. So the
  default emits the as-recorded average in a column named
  `nasa_tlx_raw`, and a **confirmed, opt-in checkbox** reverses
  Performance (`raw_scale_max - x`, the user naming which of the six it
  is) to put all six in the workload direction, emitting
  `nasa_tlx_workload`. The column name itself records which convention
  was used. The choice stays explicit and visible rather than guessed -
  reversing silently would be as corrupting as not reversing when needed.

- **Edinburgh item count is variable.** The inventory has appeared with
  different activity lists across versions, so the instrument declares
  no fixed count (>=2 items) and takes the columns explicitly, like
  SPGQ/WST. Each answer maps to right/left preference points via the
  standard mapping (text "Always Right".."Always Left", or numeric
  5..1); it returns the laterality quotient and a Right/Left/
  Ambidextrous class. The class is categorical (a grouping factor, not
  an outcome), so only the quotient is promoted in the outcome picker.

NASA-TLX is verified to reproduce the lab's legacy `compute_nasa_tlx`
output exactly on the real haptics data.

## 23. Expanding a delimited multi-select column is confirm-gated and guarded

Some survey items store a *set* of chosen codes as one delimited string
(`activites = "1,2,8"`). That column is text, so any per-participant
aggregation crashes ("agg function failed [how->mean, dtype->object]"),
and coercing it to a number is meaningless. `engine.expand` turns one
such column into multi-hot 0/1 indicator columns (`activites_1`,
`activites_2`, ...) that *are* valid predictors/covariates/outcomes. It
follows the reshape discipline (#21): operate only on the user-selected
column, `propose_expand` previews without mutating, `apply_expand`
creates the columns, and the transform is recorded so it reaches the
export. Two guards prevent a wrong expansion, each made visible rather
than guessed:

- **Decimal-comma ambiguity.** If the delimiter is a comma and *every*
  multi-item value has exactly two numeric parts, `"2,4"` could be the
  number 2.4, not the set {2,4}. `apply_expand` refuses without an
  explicit `confirm_decimal` affirmation. If any value has 3+ parts a
  decimal is impossible and no gate is applied (the preview says so).
- **Cardinality / free text.** More than ~20 distinct tokens (or a token
  count approaching the row count) means the column is probably free
  text; expanding it would create hundreds of columns, so `apply_expand`
  refuses without an explicit `allow_free_text` override. (Free-text
  columns are usually quarantined at ingest anyway, per #10; this is a
  second line of defence for a coded column that slipped through.)

Other deliberate choices: blank/missing cells default to **all-zeros**
("no option selected"), with an all-NaN alternative, surfaced in the
preview. A codebook (token->label) is optional and **never invented** -
with no map, columns are named `{col}_{token}`; unknown tokens fall back
to the raw token. Indicators are integer 0/1 (float if NaN-empty) so
downstream regression no longer hits an object dtype. The original column
can be dropped or kept.

The transform is added to `Dataset.transforms` (a general provenance
record now also carrying reshape), and the export's Provenance sheet
renders each transform - so a derived `activites_1` column in a shared
workbook can be traced back to "expand multi-select 'activites'
(delimiter ',') -> ...". Expansion does not reset the analysis session
(it is additive, unlike a structural reshape).

## 24. FDR families are explicit and scoped; multi-coefficient p-values are defined

Pooling every p-value in a session into one Benjamini-Hochberg family is
wrong when the p-values come from heterogeneous tests: a regression's
overall F-test, a batch of Welch t-tests, and a correlation answer
different questions and do not form one family of hypotheses. So the
correction is **scoped by family**. Each `AnalysisResult` carries a
`family`; `Session.corrected_table()` runs BH **within each family
separately** and reports the `family` column so the scoping is visible. If
a result has no explicit family it falls back to its test name, so an
un-annotated result is still never pooled with a different test type. The
default families are by analysis type: between-group comparisons (a
sweep's omnibus + pairwise share one family), within-subject comparisons,
correlations, ANCOVA, regression, and repeated-measures/mixed ANOVA. The
export's brief, Full Results, and Provenance all name the families and
their sizes.

**Multi-coefficient analyses define exactly one p-value that enters the
family, and report the rest separately.** A regression or ANCOVA produces
many p-values (one per coefficient/term), but only one summarises the
hypothesis the analysis was run to answer:

- **Regression** → the overall model F-test enters the family; the
  per-coefficient p-values are reported in the coefficients table.
- **ANCOVA** → the covariate-adjusted group effect (Type II SS) enters;
  the covariate term p-values are reported in the ANOVA table.
- **Mixed / RM-ANOVA** → the primary effect enters (the group×within
  interaction when a between factor is present, else the within-subject
  effect); every term's p-value is in the ANOVA table.

`AnalysisResult.p_value_role` records which p-value `p_value` is, and the
full per-coefficient/term tables are serialized to a **Model details**
sheet labelled "reported but not individually FDR-corrected". This keeps
the family honest (one hypothesis per analysis) while still disclosing
every number. Individually FDR-correcting a regression's coefficients
would be a different, stronger multiplicity claim the lab is not making.

Every step-4 and step-4a analysis (between, within, mixed, correlation,
ANCOVA, regression) is appended to the shared `Session` and serialized to
the export with its test, rationale/assumption checks, raw p and
family-scoped FDR p; a test (`test_export_one_of_each_appears_with_scoped_fdr`)
runs one of each and asserts all appear.

## 25. Output and analysis coverage are config-driven; defaults reproduce the old run

What gets computed and how the workbook is laid out are driven by one
`EngineConfig` (`config.yaml`), validated loudly at startup and echoed
into the Provenance sheet. The config changes *which* comparisons run and
*how the output is arranged* - never the statistical math of a comparison
that is already correct. With the default config the output matches the
old config-less run (asserted by
`test_default_config_matches_legacy_workbook`), so this is purely additive.

Three rules this nails down:

- **Outcome resolution is explicit, in Python, in one place**
  (`engine.plan`), not a front-end regex. Only *computed subscales* and
  columns the user explicitly `include`s become outcomes. **Raw,
  unmapped questionnaire items (`guess_51`, `sus_1`, `spgq_e1`) are never
  promoted to outcomes** unless listed in `outcomes.include` - the old UI
  prefix regex (`^guess_`) wrongly auto-selected `guess_51`, and that leak
  is now closed in both the CLI and the web picker (which calls the same
  resolver via `/columns/classify`). `outcomes.include` accepts **any**
  continuous column, so a performance measure like `Score` is analysable
  even though it is not a recognized scale.

- **Grouping is not hardcoded** (it never was in the engine) and is now a
  config list: each factor runs its own family of comparisons, and
  `interactions: [A*B]` adds stratified cell contrasts. Multiplicity is
  configurable in `method` (fdr_bh/holm/bonferroni/none) and `scope`
  (global / per_outcome / per_grouping_factor, default the last), built on
  the per-family scoping of #24.

- **Stats are separated from rendering.** Comparisons are computed once
  into the tidy findings table (and the corrected-p table); every sheet
  renders from that, so layout/precision/sheet-selection are config knobs
  that cannot change the numbers. Extra effect sizes (`cohens_d_av`) and
  the mean-difference CI are computed alongside Hedges' g but only
  *rendered* when `effect_size`/`ci_target` ask, keeping the default sheet
  identical.

A headless `python -m engine.run --config … --input … [--dry-run]` runner
exists for batch/reproducible use; `--dry-run` prints the plan (outcomes ×
groupings × chosen test) without executing, so coverage is verifiable up
front. YAML is loaded if PyYAML is present, else the same config as JSON
(stdlib), so the engine never hard-depends on the new package.

## 26. Correlation matrix: participant-level, grouped, FDR within each matrix

The single-pair correlation path is complemented by a correlation MATRIX:
pick a set of X variables and a set of Y variables and run every pairwise
correlation in one pass (`engine.analyses.correlation_matrix`). Design:

- **Participant level, always.** Every variable is collapsed to one value
  per participant (mean by default) before correlating, so a reshaped
  within-subject measure (grip, score) contributes one summary per
  participant rather than its long trial-level rows - otherwise it would
  pseudoreplicate (#5). This is the same structural guard the comparison
  paths use.
- **Spearman by default** (reports rho, n, raw p), with Pearson (r) and an
  auto (normality-gated per pair) option, matching the lab's manual
  Spearman workflow.
- **Overall and within each grouping level.** With a `by` factor (e.g.
  cohort) it produces the overall matrix plus one matrix per level, exactly
  the "overall" and "by-cohort" correlation sheets the lab kept by hand.
- **FDR within each matrix.** The correction is applied across the family
  of pairs *within each stratum* (overall is one family; each cohort level
  its own), and the tidy result table reports both raw and FDR-adjusted p
  per cell. Expanded multi-select indicators (`activites_1`, ...) are
  ordinary numeric columns, so they are selectable like any other variable.

To expose the specific summaries the lab uses, `participant_summaries`
collapses a reshaped frame to one row per participant and adds, per
measure, `{m}_mean` plus `{m}_{factor}_{level}` (e.g. `grip_side_right`,
`score_trial_1`). It will also add `{m}_dominant` / `{m}_nondominant` when a dominance column
identifies the dominant level of a **categorical** within factor (e.g.
`dominant_arm` against `side`). A coded dominance (e.g. `dominant_arm` =
1/2) is NOT guessed - the human states the mapping with
`dominance_map={1: "right", 2: "left"}` (a small `1=right, 2=left` field in
the UI); without it, only the per-side summaries are produced. Dominance is
matched only to categorical factors, never a numeric index factor like
`trial`, so a 1/2 dominance code can't spuriously align with trial 1/2.
This keeps the meaning human-and-explicit (#11).

---

## References

- Brooke, J. (1996). SUS: A quick and dirty usability scale.
- Hart & Staveland (1988). NASA-TLX.
- Oldfield (1971). Edinburgh Handedness Inventory.
- Delacre, Lakens & Leys (2017). Why Welch's t-test should replace
  Student's t-test by default.
- Benjamini & Hochberg (1995). Controlling the false discovery rate.
- Lakens (2013). Calculating and reporting effect sizes (Hedges' g,
  d_z, rank-biserial, epsilon-squared).
