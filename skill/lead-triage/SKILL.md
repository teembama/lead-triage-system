---
name: lead-triage
description: Turns a messy inbound lead export (CSV) into a ranked call list, with a recommendation (contact now, nurture, review or disqualify), a score out of 100 and a plain-language explanation for every lead. Use when someone asks to triage, qualify, prioritise, score or rank inbound leads, clean up a lead export, or decide who sales should call first.
---

# Lead triage

Takes a raw CSV of inbound leads (mixed date formats, budgets and headcounts written every possible way, test rows, newsletter sign-ups, duplicates, free-text notes) and produces a ranked call list. For every lead it gives:

- an **action**: Contact now, Nurture, Review (a person decides) or Disqualify
- a **score** out of 100 (company fit /50 + buying intent /50), withheld for Review leads
- a **buying-signal breakdown**: urgency, pain, budget readiness, timeline, buying stage, seniority, industry fit, each with a short quote from the notes
- a one-paragraph **explanation** of why the lead landed where it did

## How the work is split

Only one step needs judgement: reading each lead's free-text notes and classifying the buying signals. **You (the agent) do that step.** Everything else is deterministic Python in `scripts/triage.py`: cleaning, junk detection, duplicate flags, scoring from fixed lookup tables, routing and ranking. You never calculate a score or write an explanation; the script does, so identical readings always give identical results.

No API key is needed. If the user has their own Gemini or Anthropic key and a large file (roughly 150+ leads), offer the one-shot `run` mode instead (see the end of this file).

## Requirements

Python 3.11+ and pandas (`pip install -r requirements.txt`). The core modules are in `lib/`; nothing else is needed for the default mode.

## Step 1: get the target profile

Ask the user, if they haven't said:

1. **Target industries**: who they sell to, comma-separated (e.g. `Marketing agency, SaaS`), or `Any`.
2. **Monthly budget range** they're after: a minimum and maximum, in the currency of the export.
3. Optionally, a **target location**.

The profile moves the fit score only. It never decides whether someone is a buyer.

## Step 2: check the columns

The script expects these column names: `lead_id, created, name, email, company, employees, website, title, source, monthly_budget, notes`. Only `notes` (the free-text enquiry) is essential; any other missing column is treated as blank and `lead_id` is numbered if absent. If the export uses different names (e.g. `Message`, `Company Name`, `Budget`), write a renamed copy of the CSV first. Never edit the user's original file.

## Step 3: prepare

```bash
python scripts/triage.py prepare --input leads.csv \
  --industries "Marketing agency, SaaS" --budget-min 3000 --budget-max 20000 \
  [--location "Nigeria"] --workdir triage_work
```

This cleans the file, sets junk rows aside, and writes into `triage_work/`:

- `system_prompt.md`: the classification rules. **Read it in full before answering anything.**
- `extraction_schema.json`: the JSON Schema each answer must satisfy.
- `requests.jsonl`: one request per distinct lead, as `{"id", "lead_ids", "message"}`. Identical notes are merged, so you never answer the same thing twice.
- `responses.jsonl`: empty, for your answers.

## Step 4: classify each request

For every line in `requests.jsonl`, read its `message` and apply `system_prompt.md` exactly as if you were the model it was written for. Append one line per request to `triage_work/responses.jsonl`:

```json
{"id": "r-412f923e2ba2", "extraction": { ...an object matching extraction_schema.json... }}
```

Rules that matter most (all are in `system_prompt.md`):

- Return categorical `level` values and short `evidence` quotes only (a few words from the notes, or exactly `not specified`). No scores, no prose.
- `is_potential_buyer` is `no` only for a stated non-buying category (job seeker, vendor pitch, competitor benchmarking, journalist, spam…). Weak, early or no-budget enquiries are `yes`. Unresolvable purpose is `ambiguous`, with `ambiguity_reason` filled in.
- Headcount and budget in the notes are reported as stated (`exact`, `range`, `floor`, `approx` or `missing`), never invented or averaged. Never copy the CRM value into these fields.

Work in batches of about 20 and append as you go. A later line with the same `id` replaces an earlier one, so you can correct an answer by appending. `examples/agent_responses.jsonl` shows 13 finished answers.

## Step 5: finalize

```bash
python scripts/triage.py finalize --workdir triage_work --output triage_output
```

The script validates every answer against the schema first. If any are invalid or missing it lists them and stops: fix those lines and run it again. Only if a lead genuinely cannot be classified, add `--allow-missing` to send it to Review instead.

Outputs in `triage_output/`:

| File | What it is |
| --- | --- |
| `ranked_call_list.csv` | One row per lead in call order: rank, action, contact details, scores, explanation, and level, points and evidence for every factor |
| `call_list.md` | The same list, readable, grouped by action |
| `excluded_rows.csv` | Rows set aside as junk (test rows, newsletter sign-ups, empty or header rows) with the reason. Nothing is deleted. |
| `summary.json` | Counts per action, junk rows and the profile used |

## Step 6: report back

Show the user `call_list.md` (or its Contact now and Review sections for long lists), say how many rows were set aside and why, point out any leads flagged `possible_duplicate`, and attach `ranked_call_list.csv`. Do not re-rank or re-score leads yourself.

## How routing works

| Action | Meaning |
| --- | --- |
| Contact now | Total of 75+ with buying intent of at least 35/50 |
| Nurture | A genuine prospect who isn't ready yet |
| Review | Unclear or contradictory signals (e.g. says they're buying *and* benchmarking your pricing). No score is shown, on purpose. |
| Disqualify | The notes state a non-buying purpose. No score rescues it. |

The list is ordered Contact now → Nurture → Review → Disqualify, by score within each.

## Optional: one-shot mode with your own model key

For large files, the script can call a model itself. This needs the user's own key (Agensi does not provide model inference) and `pip install google-genai` or `pip install anthropic`:

```bash
export GEMINI_API_KEY=...        # or ANTHROPIC_API_KEY=... with --provider anthropic
python scripts/triage.py run --input leads.csv \
  --industries "Marketing agency" --budget-min 3000 --budget-max 20000 \
  --provider gemini --output triage_output [--rpm 60]
```

`--rpm` is the provider's requests-per-minute limit (default 15, Gemini's free tier). Leads the model fails on go to Review rather than being dropped. Never ask the user to paste a key into the chat; ask them to set it in their environment.

## Worked example

`examples/messy_leads.csv` (16 synthetic rows: mixed dates, `8k`/`$12,000/mo`/`NA` budgets, `~35`/`50+`/`10-20` headcounts, a broken `[at]` email, a test row, a newsletter sign-up, a blank row, a duplicate, a competitor, a job seeker, a vendor pitch) was run with:

```bash
--industries "Marketing agency, Lead generation agency" --budget-min 3000 --budget-max 20000
```

`examples/agent_responses.jsonl` holds the 13 answers, and `examples/output/` holds what `finalize` produced: 4 contact now, 4 nurture, 2 review, 3 disqualify, 3 junk rows set aside.
