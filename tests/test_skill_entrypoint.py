"""The headless skill entrypoint (skill/lead-triage/scripts/triage.py) and its ZIP.

Offline: the agent's answers come from the committed worked example, so these
run with no API key and pin the example's output to what the code produces.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "skill" / "lead-triage"
EXAMPLE = SKILL / "examples"
PROFILE_ARGS = ["--industries", "Marketing agency, Lead generation agency",
                "--budget-min", "3000", "--budget-max", "20000"]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


triage = _load("skill_triage", SKILL / "scripts" / "triage.py")


def _prepare(tmp_path: Path, csv: Path = EXAMPLE / "messy_leads.csv") -> Path:
    work = tmp_path / "work"
    assert triage.main(["prepare", "--input", str(csv), "--workdir", str(work), *PROFILE_ARGS]) == 0
    return work


def test_prepare_writes_one_request_per_distinct_lead(tmp_path):
    work = _prepare(tmp_path)
    requests = [json.loads(l) for l in (work / "requests.jsonl").read_text().splitlines()]
    assert len(requests) == 13                       # 16 rows, 3 junk
    assert all(r["id"].startswith("r-") and r["message"] for r in requests)
    assert "nan" not in " ".join(r["message"] for r in requests).split()
    for name in ("system_prompt.md", "extraction_schema.json", "profile.json", "input.csv"):
        assert (work / name).exists()


def test_finalize_reproduces_the_committed_worked_example(tmp_path):
    work = _prepare(tmp_path)
    out = tmp_path / "out"
    code = triage.main(["finalize", "--workdir", str(work), "--output", str(out),
                        "--responses", str(EXAMPLE / "agent_responses.jsonl")])
    assert code == 0
    for name in ("ranked_call_list.csv", "call_list.md", "excluded_rows.csv"):
        assert (out / name).read_text() == (EXAMPLE / "output" / name).read_text(), name

    ranked = pd.read_csv(out / "ranked_call_list.csv")
    assert list(ranked["rank"]) == list(range(1, 14))
    assert ranked["action"].iloc[0] == "Contact now"
    # Review leads publish no score.
    assert ranked.loc[ranked["recommendation"] == "REVIEW", "total_score"].isna().all()
    summary = json.loads((out / "summary.json").read_text())
    assert (summary["CONTACT_NOW"], summary["NURTURE"], summary["REVIEW"],
            summary["DISQUALIFY"], summary["excluded_rows"]) == (4, 4, 2, 3, 3)


def test_finalize_stops_on_missing_answers_unless_allowed(tmp_path):
    work = _prepare(tmp_path)
    lines = (EXAMPLE / "agent_responses.jsonl").read_text().splitlines()
    partial = tmp_path / "partial.jsonl"
    partial.write_text("\n".join(lines[1:]) + "\n{\"id\": \"r-x\", \"extraction\": {}}\n")
    args = ["finalize", "--workdir", str(work), "--responses", str(partial),
            "--output", str(tmp_path / "out")]
    assert triage.main(args) == 2
    assert not (tmp_path / "out").exists()

    assert triage.main(args + ["--allow-missing"]) == 0
    ranked = pd.read_csv(tmp_path / "out" / "ranked_call_list.csv")
    assert (ranked["recommendation"] == "REVIEW").sum() == 3
    assert ranked["assessment_failed"].sum() == 1


def test_missing_optional_columns_are_tolerated(tmp_path):
    csv = tmp_path / "lean.csv"
    csv.write_text("Name,notes\nAda,\"Agency, budget approved, need it in 2 weeks.\"\n")
    work = _prepare(tmp_path, csv)
    req = json.loads((work / "requests.jsonl").read_text().splitlines()[0])
    assert req["lead_ids"] == ["ROW-1"]


def test_an_export_without_notes_is_refused(tmp_path):
    csv = tmp_path / "bad.csv"
    csv.write_text("name,message\nAda,hello\n")
    with pytest.raises(SystemExit) as exc:
        _prepare(tmp_path, csv)
    assert "notes" in str(exc.value)


def test_zip_has_skill_md_at_root_with_matching_name(tmp_path):
    build = _load("build_skill", ROOT / "skill" / "build_skill.py")
    path = build.build(tmp_path / "lead-triage.zip")
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        skill_md = zf.read("SKILL.md").decode()
    assert {"SKILL.md", "scripts/triage.py", "lib/pipeline.py",
            "examples/messy_leads.csv", "examples/output/ranked_call_list.csv"} <= names
    front = skill_md.split("---")[1]
    assert "name: lead-triage" in front and "description:" in front
    assert not any("__pycache__" in n or n.startswith("tests/") for n in names)
