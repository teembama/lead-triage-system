#!/usr/bin/env python3
"""Build the Agensi skill ZIP: dist/lead-triage.zip, with SKILL.md at its root.

    python skill/build_skill.py

The skill folder (skill/lead-triage/) holds only what is specific to the skill:
SKILL.md, the headless entrypoint and the worked example. The core modules are
copied in from the repo root at build time into lib/, so the app and the skill
always ship the same cleaning, extraction contract, scoring and routing code and
there is no second copy to drift.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "skill" / "lead-triage"
DIST = ROOT / "dist"

CORE_MODULES = [
    "data_cleaning.py",
    "llm_extraction.py",
    "pipeline.py",
    "prompts.py",
    "recommendation.py",
    "schema.py",
    "scoring.py",
    "target_profile.py",
    "providers/__init__.py",
    "providers/anthropic_provider.py",
    "providers/gemini_provider.py",
]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".cache"}


def build(out: Path = DIST / "lead-triage.zip") -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(SKILL.rglob("*")):
            if path.is_dir() or SKIP_PARTS & set(path.parts):
                continue
            arcname = path.relative_to(SKILL).as_posix()
            info = zipfile.ZipInfo.from_file(path, arcname)
            if arcname.startswith("scripts/"):
                info.external_attr = 0o755 << 16   # executable, per the SKILL.md spec
            zf.writestr(info, path.read_bytes())
        for rel in CORE_MODULES:
            zf.write(ROOT / rel, f"lib/{rel}")
    return out


if __name__ == "__main__":
    path = build()
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    if "SKILL.md" not in names:
        sys.exit("SKILL.md is not at the root of the ZIP")
    print(f"built {path} ({len(names)} files, {path.stat().st_size // 1024} KB)")
