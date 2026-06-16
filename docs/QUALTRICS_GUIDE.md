# Qualtrics Setup Guide

Practical survey-design settings that make a Qualtrics export drop
cleanly into the Limbitless statistics tool — and avoid the friction the
lab's earlier exports caused (text-coded answers, cohort-encoded column
names, PII columns, a known UEQ wording slip).

Everything here is about getting the data **right at the source**. The
tool has safety nets for files that were already collected (it can
convert text answers to numbers in a visible, confirm-first step, and it
quarantines PII at load), but those are recovery steps. A survey built
the way this guide describes needs none of them.

> Audience: whoever builds or edits the Qualtrics survey for a study.
> You do not need to know statistics or Python to follow this.

---

## TL;DR checklist

- [ ] **Numeric recode values** set on every Likert / multiple-choice
      question, so the export contains numbers, not words.
- [ ] **`participant_id` and `cohort` as embedded data**, named exactly
      that, so the file has clean ID/grouping columns.
- [ ] **Export tags named by condition** (`with_*`, `without_*`), not by
      cohort (`Q9.a_*`, `Q9.b_*`).
- [ ] **Anonymous responses on; contact/location fields off**, so no PII
      ever enters the file.
- [ ] **UEQ item 10 reads `conventional : inventive`** (fix the existing
      "inventive : supportive" wording).
- [ ] For **counterbalanced order**: one block per condition, reused
      across cohort branches in the Survey Flow.

---

## 1. Numeric recode values (eliminates the text-label problem)

**Problem.** By default a Qualtrics single-answer Likert exports the
*choice text* — "Strongly disagree", "Somewhat agree", … — not a number.
The scorers expect numbers, so a text-coded column would score as blank.
The haptics SUS export has exactly this shape.

**Fix.** Give every scale answer an explicit numeric **recode value**, and
export using recode values.

1. Open the question → gear / **Recode Values** (under *Advanced Question
   Options*).
2. Assign the numbers the instrument expects, in the instrument's
   direction. For a standard 5-point agree scale:

   | Choice                       | Recode |
   |------------------------------|:------:|
   | Strongly disagree            | 1      |
   | Somewhat disagree            | 2      |
   | Neither agree nor disagree   | 3      |
   | Somewhat agree               | 4      |
   | Strongly agree               | 5      |

   A 7-point scale recodes 1–7 the same way. **Do not reverse-code in
   Qualtrics** — the scorers apply each instrument's own reverse-keys
   (e.g. SUS even items, GUESS item 15, UEQ polarity). Recode every item
   in its *natural* 1→N order and let the engine handle reversal. Mixing
   "some items reversed in Qualtrics, some in the tool" is how scores get
   silently corrupted.

3. When exporting: **Export & Import → Export Data → CSV/Excel →** choose
   **"Use numeric values"** (not "Use choice text"). With recode values
   set, columns arrive as `1..5` / `1..7`.

This single setting removes the entire text→number step for future data.

> Already-collected text files: load them into the tool, declare the
> instrument, and the tool detects the text columns and shows a
> label→number table to confirm before scoring (it seeds the 5-point
> agree scale automatically and refuses to score any label you haven't
> given a number). See DECISIONS #18.

---

## 2. Embedded data for `participant_id` and `cohort` (clean column names)

**Problem.** Identity and grouping often end up encoded in awkward
question columns (`Q1`, `Q8` = "Cohort 1"/"Cohort 2"), which then have to
be remembered and remapped every analysis.

**Fix.** Carry them as **embedded data** with the exact, clean names the
tool looks for.

- In **Survey Flow**, add an **Embedded Data** element at the very top
  and declare `participant_id` and `cohort` (set from the panel/link, a
  first question, or branch logic — see §5 for cohort).
- Name them literally `participant_id` and `cohort`. The tool matches
  names tolerantly for *formatting* (`participant_id` = `ParticipantID` =
  `Participant Id`) but it never guesses *synonyms* — `pid` or `group`
  will not auto-map, by design. Use the plain names and there is nothing
  to remap.
- Keep `participant_id` a stable code (not a name or email). The tool
  replaces it with an opaque key (`P0001…`) at load and never writes the
  original to any output, but a non-identifying code is still the right
  thing to collect.

Result: step 2 of the tool ("describe the study") finds the ID column
automatically and offers `cohort` as a grouping factor with no manual
column-pointing.

---

## 3. Name export tags by condition, not by cohort

**Problem (the big one for repeatable analysis).** In the haptics survey
the same task was given different question IDs per cohort:

```
Cohort 1:  Q9.a_*  = WITHOUT puzzle (first),  Q10.a_* = WITH puzzle (second)
Cohort 2:  Q9.b_*  = WITH puzzle (first),     Q10.b_* = WITHOUT puzzle (second)
```

So "the WITHOUT-puzzle answers" live in `Q9.a_*` for one cohort and
`Q10.b_*` for the other. Every downstream step then needs
cohort-conditional column logic — fragile, and easy to get backwards.

**Fix.** Give each question a **condition-named export tag** that is the
same regardless of which cohort saw it first. In **Survey Flow / question
Export Tags**, name them by *what the measure is*, not *where it sat in
the order*:

```
with_match_1 … with_match_9         (the WITH-puzzle matching slots)
without_match_1 … without_match_9   (the WITHOUT-puzzle matching slots)
```

Achieve this by putting each condition in its **own block** with its own
export-tagged questions, and reusing that one block across both cohort
branches (§5). Both cohorts then write to the *same* `with_*` /
`without_*` columns; only the order they were shown differs.

Now the column → condition mapping is identical for everyone:
`without_*` is always the without-puzzle data. The matching helper
(`scripts/score_matching.py`) becomes one call per condition instead of
one per cohort × condition, and the tool's within-participant comparison
("with vs without") is a straight column pick.

---

## 4. Anonymous responses; no contact or location fields

**Problem.** Qualtrics by default can record IP address, latitude/
longitude, and any contact/panel fields (name, email). These are PII and
must never enter an analysis file.

**Fix.** Turn them off at the source so the file is clean before it ever
reaches the tool.

- **Survey Options → Security / Responses →** enable **"Anonymize
  responses"** (do not record IP/location), and do not pipe panel
  contact fields into the response.
- Do not add free-text questions that collect names, emails, or other
  identifiers. If you need a demographic "other", code it into an
  explicit categorical question rather than a free-text box.

> Defence in depth: even if one of these slips through, the tool
> quarantines PII / operational / free-text columns at load and *refuses
> to export* a quarantined column (DECISIONS #10). But the cleanest file
> is one where the PII was never collected.

---

## 5. Counterbalanced order designs (Survey Flow)

The haptics study counterbalances condition order by cohort:

- **Cohort 1:** without-puzzle first, then with-puzzle.
- **Cohort 2:** with-puzzle first, then without-puzzle.

The goal is that *every* participant answers the same two condition
blocks (writing to the same `with_*` / `without_*` columns from §3), but
in the order assigned to their cohort. The mistake that causes a "flow
bug" is duplicating the block per branch (two copies of the WITH block
with different tags), which reintroduces the cohort-split columns.

### The correct pattern: one block per condition, reused per branch

Build **exactly two** condition blocks, each with condition-named export
tags:

- **Block WITHOUT** — the without-puzzle matching task (`without_match_*`).
- **Block WITH** — the with-puzzle matching task (`with_match_*`).

Then in **Survey Flow**, branch on cohort and place the *same two blocks*
in the order that cohort should see them:

```
Embedded Data:  participant_id   (from panel / first question)
Embedded Data:  cohort           (set below)

Block: Demographics

Branch: if  cohort == 1            ┐ (or use Randomizer — see note)
    Block WITHOUT                  │  without first
    Block WITH                     │  then with
Branch: if  cohort == 2            ┤
    Block WITH                     │  with first
    Block WITHOUT                  │  then without
                                   ┘
Block: Post-task questionnaires (SUS, UEQ, NASA-TLX …)
```

Key points that avoid the flow bug:

1. **Reuse the same block object** in both branches — drag the *same*
   "Block WITH" into each branch rather than creating "WITH (cohort 1)"
   and "WITH (cohort 2)". Reusing the block means both cohorts write to
   the same export tags, so `without_*` is one set of columns for
   everyone.
2. **Set `cohort` before the branch.** Either assign it from the panel /
   a screening question and read it in the Branch condition, or let a
   **Randomizer** assign condition order and *write* the resulting cohort
   into the `cohort` embedded data so the grouping survives in the
   export. Whichever you choose, `cohort` must be populated *above* the
   branch that uses it — a branch that reads an embedded field set later
   in the flow silently evaluates it as empty and sends everyone down one
   path. That empty-field ordering is the classic counterbalancing bug.
3. **Put condition-invariant questionnaires after the branch**, in a
   single shared block, so SUS/UEQ/etc. are asked once and land in one
   set of columns regardless of order.

### Checking it worked

After a pilot export, confirm:

- Every participant has values in **both** `without_match_*` and
  `with_match_*` (not one or the other).
- `cohort` is populated for everyone and matches the order they saw.
- Cohort 1 and Cohort 2 rows have the **same column names** for a given
  condition (no `*.a_*` / `*.b_*` split).

If all three hold, the matching helper and the tool's with-vs-without
comparison both work with no cohort-conditional logic.

---

## 6. Fix the UEQ item-10 wording

The lab's existing **Haptic Language** UEQ block renders item 10 as:

```
inventive : supportive        ← WRONG
```

That is two different items' poles mixed together. The correct UEQ item
10 is the **Novelty** pair:

```
conventional : inventive      ← CORRECT (item 10, Novelty)
```

"supportive" belongs to item 11, the **Dependability** pair
`obstructive : supportive`. (Confirmed against the validated item map in
`Haptics_Analysis.py`, mirrored in the engine's `score_ueq`.)

**Impact and fix.**

- For **already-collected** data this does *not* change any score:
  scoring keys off the item's position/number and its fixed polarity
  (item 10 is `normal` either way), not the on-screen label. The
  recorded responses are still valid item-10 data. See DECISIONS #17.
- For **future** collection, correct the displayed text to
  `conventional : inventive` so respondents see the intended anchors.
  Leave the item in its natural order (do not reverse it in Qualtrics);
  the engine applies UEQ polarity.

While you are in there, sanity-check the other 25 UEQ pairs against the
published anchor list — a mis-typed anchor is invisible in the export and
exactly the kind of silent error this project exists to catch.

---

## Why this guide exists

The lab's earlier workflow pushed all of this cleanup *downstream*: text
answers recoded by hand, cohort-split columns remapped per analysis, PII
stripped after the fact, item wording noticed late. Each was a place a
mistake could enter unnoticed. Fixing them in the survey design moves the
work to the one place it is cheapest and safest to get right — before any
data is collected — and leaves the statistics tool with nothing to
recover from.
