#!/usr/bin/env python3
"""Lead triage, headless: a messy lead export in, a ranked call list out.

Three commands. Run any of them with --help for the full option list.

  prepare   Clean the export and write one extraction request per distinct lead
            for the calling agent to answer. No API key needed.
  finalize  Read the agent's answers, then score, route and rank every lead and
            write the call list.
  run       Do the whole thing in one go with the buyer's own Gemini or
            Anthropic key (faster for large files).

The cleaning, the extraction contract, scoring, routing and ranking are the
same modules the Lead Triage app uses, unchanged. Only the way the model step
is answered differs between `prepare`/`finalize` and `run`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
# Inside the packaged skill the core modules sit in ../lib; in the source repo
# they sit at the repo root, two levels further up.
for candidate in (HERE.parent / "lib", HERE.parent.parent.parent):
    if (candidate / "pipeline.py").exists():
        sys.path.insert(0, str(candidate))
        break

import pandas as pd  # noqa: E402

import prompts  # noqa: E402
from data_cleaning import CANONICAL_COLUMNS, clean_dataframe  # noqa: E402
from llm_extraction import ExtractionCache, ExtractionResult  # noqa: E402
from pipeline import export_csv, route_results  # noqa: E402
from recommendation import rank_leads, summarise_routes  # noqa: E402
from schema import build_json_schema, unknown_extraction, validate_extraction  # noqa: E402
from target_profile import TargetProfile, TargetProfileError  # noqa: E402

ROUTE_LABELS = {
    "CONTACT_NOW": "Contact now",
    "NURTURE": "Nurture",
    "REVIEW": "Review (a person decides)",
    "DISQUALIFY": "Disqualify",
}
NOT_ANSWERED_REASON = (
    "No valid assessment was returned for this lead, so it has been set aside "
    "for manual review."
)


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #

def read_export(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Read a lead export as raw strings. Tolerates missing optional columns.

    Only `notes` is essential: it is what the model reads. Any other canonical
    column that is absent is added blank (and `lead_id` is numbered), so a
    leaner CRM export still runs. Returns the frame and a list of warnings.
    """
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="latin-1")
    df.columns = [str(c).strip() for c in df.columns]
    warnings: list[str] = []
    if "notes" not in df.columns:
        raise SystemExit(
            "error: the export has no 'notes' column. Rename the column that holds "
            "the free-text enquiry to 'notes' and run again. Columns found: "
            + ", ".join(df.columns)
        )
    missing = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    for col in missing:
        if col == "lead_id":
            df[col] = [f"ROW-{i + 1}" for i in range(len(df))]
        else:
            df[col] = ""
    if missing:
        warnings.append("columns not in the export, treated as blank: " + ", ".join(missing))
    return df, warnings


def build_profile(args: argparse.Namespace) -> TargetProfile:
    industries = [s.strip() for s in (args.industries or "").split(",") if s.strip()]
    if len(industries) == 1 and industries[0].lower() == "any":
        industries = ["Any"]
    try:
        return TargetProfile.create(industries, args.budget_min, args.budget_max,
                                    args.location or None)
    except TargetProfileError as exc:
        raise SystemExit(f"error: {exc}")


def profile_to_dict(profile: TargetProfile) -> dict[str, Any]:
    return {
        "industries": list(profile.industries) or ["Any"],
        "budget_min": profile.budget_min,
        "budget_max": profile.budget_max,
        "location": profile.location,
    }


def profile_from_dict(data: dict[str, Any]) -> TargetProfile:
    return TargetProfile.create(data["industries"], data["budget_min"],
                                data["budget_max"], data.get("location"))


def cell(value: Any) -> str:
    """Display text for a cell: None and pandas' NaN (a blank cell) become ''."""
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value).strip()


def request_id(message: str) -> str:
    return "r-" + hashlib.sha256(message.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def write_outputs(routed: list[dict[str, Any]], leads: list[dict[str, Any]],
                  excluded: pd.DataFrame, profile: TargetProfile, out: Path,
                  meta: dict[str, Any]) -> dict[str, Any]:
    rows = rank_leads(routed)
    by_id = {str(lead.get("lead_id")): lead for lead in leads}

    table = pd.read_csv(pd.io.common.BytesIO(export_csv(rows)), dtype=str,
                        keep_default_na=False)
    # A call list needs a way to reach the person. The app shows these in its
    # detail view; here they go into the CSV beside each lead.
    contacts = [by_id.get(str(r.get("lead_id")), {}) for r in rows]
    table.insert(4, "email", [cell(c.get("email_clean")) or cell(c.get("email")) for c in contacts])
    table.insert(5, "title", [cell(r.get("title")) for r in rows])
    table.insert(6, "possible_duplicate", [bool(c.get("duplicate_flag")) for c in contacts])
    table.insert(4, "action", [ROUTE_LABELS.get(r.get("recommendation"), "") for r in rows])

    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "ranked_call_list.csv", index=False)
    excluded.to_csv(out / "excluded_rows.csv", index=False)

    summary = summarise_routes(routed)
    summary.update(excluded_rows=len(excluded), profile=profile_to_dict(profile), **meta)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "call_list.md").write_text(render_markdown(rows, summary), encoding="utf-8")
    return summary


def render_markdown(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    lines = ["# Ranked call list", ""]
    lines.append(
        f"{summary['total_processed']} leads assessed: "
        f"{summary.get('CONTACT_NOW', 0)} contact now, {summary.get('NURTURE', 0)} nurture, "
        f"{summary.get('REVIEW', 0)} review, {summary.get('DISQUALIFY', 0)} disqualify. "
        f"{summary['excluded_rows']} junk rows set aside (see excluded_rows.csv)."
    )
    for route in ("CONTACT_NOW", "NURTURE", "REVIEW", "DISQUALIFY"):
        group = [r for r in rows if r.get("recommendation") == route]
        if not group:
            continue
        lines += ["", f"## {ROUTE_LABELS[route]}", ""]
        for r in group:
            score = "" if r.get("total_score") is None else f" · {r['total_score']}/100"
            who = " · ".join(x for x in (cell(r.get("name")), cell(r.get("company"))) if x)
            lines.append(f"{r['rank']}. **{who or r.get('lead_id')}** ({r.get('lead_id')}){score}")
            text = r.get("review_reason") if route == "REVIEW" else " ".join(r.get("explanation_parts") or [])
            if text:
                lines.append(f"   {text}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def cmd_prepare(args: argparse.Namespace) -> int:
    profile = build_profile(args)
    raw, warnings = read_export(Path(args.input))
    clean, excluded = clean_dataframe(raw)
    leads = clean.to_dict("records")

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.input, work / "input.csv")
    (work / "profile.json").write_text(json.dumps(profile_to_dict(profile), indent=2))
    (work / "system_prompt.md").write_text(prompts.SYSTEM_PROMPT, encoding="utf-8")
    (work / "extraction_schema.json").write_text(
        json.dumps(build_json_schema(profile), indent=2), encoding="utf-8")

    # One request per distinct message: repeated note templates collapse, the
    # same way the app's cache collapses them, so the agent never answers the
    # same question twice.
    requests: dict[str, dict[str, Any]] = {}
    for lead in leads:
        message = prompts.build_user_message(lead, profile)
        rid = request_id(message)
        entry = requests.setdefault(rid, {"id": rid, "lead_ids": [], "message": message})
        entry["lead_ids"].append(str(lead.get("lead_id")))
    with (work / "requests.jsonl").open("w", encoding="utf-8") as handle:
        for entry in requests.values():
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    responses = work / "responses.jsonl"
    if not responses.exists():
        responses.write_text("", encoding="utf-8")

    for w in warnings:
        print(f"warning: {w}")
    print(json.dumps({
        "rows_in_export": len(raw),
        "scoreable_leads": len(leads),
        "excluded_rows": len(excluded),
        "requests_to_answer": len(requests),
        "workdir": str(work),
        "next": "Answer every line of requests.jsonl into responses.jsonl, then run finalize.",
    }, indent=2))
    return 0


def load_responses(path: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    answers: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    if not path.exists():
        return answers, [f"{path} not found"]
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"line {n}: not valid JSON ({exc.msg})")
            continue
        rid = item.get("id") if isinstance(item, dict) else None
        extraction = item.get("extraction") if isinstance(item, dict) else None
        if not rid or not isinstance(extraction, dict):
            problems.append(f"line {n}: expected {{\"id\": ..., \"extraction\": {{...}}}}")
            continue
        issues = validate_extraction(extraction)
        if issues:
            problems.append(f"{rid}: " + "; ".join(issues))
            continue
        answers[rid] = extraction   # a later line for the same id wins (corrections)
    return answers, problems


def cmd_finalize(args: argparse.Namespace) -> int:
    work = Path(args.workdir)
    profile = profile_from_dict(json.loads((work / "profile.json").read_text()))
    raw, _ = read_export(work / "input.csv")
    clean, excluded = clean_dataframe(raw)
    leads = clean.to_dict("records")

    answers, problems = load_responses(Path(args.responses) if args.responses
                                       else work / "responses.jsonl")
    results: list[ExtractionResult] = []
    unanswered: list[str] = []
    for lead in leads:
        rid = request_id(prompts.build_user_message(lead, profile))
        lead_id = str(lead.get("lead_id"))
        if rid in answers:
            results.append(ExtractionResult(lead_id, answers[rid], status="ok",
                                            provider="agent", model="agent"))
        else:
            if rid not in unanswered:
                unanswered.append(rid)
            results.append(ExtractionResult(lead_id, unknown_extraction(), status="failed",
                                            provider="agent", model="agent",
                                            failure_code="invalid_response"))

    if (problems or unanswered) and not args.allow_missing:
        for p in problems:
            print(f"invalid: {p}")
        if unanswered:
            print(f"unanswered or invalid requests: {len(unanswered)} "
                  f"(first few: {', '.join(unanswered[:5])})")
        print("Fix or answer these in responses.jsonl and run finalize again, or pass "
              "--allow-missing to send them to manual review.")
        return 2

    routed = route_results(leads, results, profile)
    for record, result in zip(routed, results):
        if result.status == "failed":
            record["review_reason"] = NOT_ANSWERED_REASON
    summary = write_outputs(routed, leads, excluded, profile, Path(args.output),
                            {"extraction": "agent", "unanswered_sent_to_review": len(unanswered)})
    print(json.dumps(summary, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from llm_extraction import extract_batch
    from providers import ProviderConfigError, get_provider

    profile = build_profile(args)
    raw, warnings = read_export(Path(args.input))
    for w in warnings:
        print(f"warning: {w}")
    clean, excluded = clean_dataframe(raw)
    leads = clean.to_dict("records")
    try:
        provider = get_provider(args.provider, model=args.model)
    except ProviderConfigError as exc:
        raise SystemExit(f"error: {exc}")
    if hasattr(provider, "is_configured") and not provider.is_configured():
        raise SystemExit(f"error: no API key for {provider.name}. Set "
                         + ("GEMINI_API_KEY" if provider.name == "gemini" else "ANTHROPIC_API_KEY"))

    out = Path(args.output)
    cache = ExtractionCache(out / ".cache" / "extractions.json")

    def progress(done: int, total: int) -> None:
        if done == total or done % 25 == 0:
            print(f"assessed {done}/{total}", file=sys.stderr)

    results = extract_batch(leads, provider, cache=cache, rpm=args.rpm, profile=profile,
                            progress_callback=progress)
    routed = route_results(leads, results, profile)
    summary = write_outputs(routed, leads, excluded, profile, out,
                            {"extraction": f"{provider.name}:{provider.model}",
                             "failed_sent_to_review": sum(r.status == "failed" for r in results)})
    print(json.dumps(summary, indent=2))
    return 0


# --------------------------------------------------------------------------- #

def add_profile_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--input", required=True, help="the lead export (CSV)")
    p.add_argument("--industries", required=True,
                   help="comma-separated target industries, or Any")
    p.add_argument("--budget-min", required=True, type=float,
                   help="lowest monthly budget you want, in the export's currency")
    p.add_argument("--budget-max", required=True, type=float,
                   help="highest monthly budget you want")
    p.add_argument("--location", help="optional target location, e.g. 'Nigeria'")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="clean the export and write extraction requests")
    add_profile_args(p)
    p.add_argument("--workdir", default="triage_work")
    p.set_defaults(func=cmd_prepare)

    f = sub.add_parser("finalize", help="score, route and rank from the agent's answers")
    f.add_argument("--workdir", default="triage_work")
    f.add_argument("--responses", help="defaults to <workdir>/responses.jsonl")
    f.add_argument("--output", default="triage_output")
    f.add_argument("--allow-missing", action="store_true",
                   help="send unanswered or invalid leads to manual review instead of stopping")
    f.set_defaults(func=cmd_finalize)

    r = sub.add_parser("run", help="one shot, with your own Gemini or Anthropic key")
    add_profile_args(r)
    r.add_argument("--provider", choices=("gemini", "anthropic"),
                   default=os.environ.get("LLM_PROVIDER", "gemini"))
    r.add_argument("--model", help="override the provider's default model")
    r.add_argument("--rpm", type=float, help="requests per minute (default 15, or LLM_RPM)")
    r.add_argument("--output", default="triage_output")
    r.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
