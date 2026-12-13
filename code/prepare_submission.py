"""Validate submission artifacts and package code.zip per SUBMISSION.md."""

from __future__ import annotations

import csv
import json
import os
import shutil
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"
OUTPUT_CSV = REPO_ROOT / "output.csv"
EVAL_MD = CODE_DIR / "evaluation" / "evaluation.md"
USAGE_MD = CODE_DIR / "evaluation" / "usage_report.md"

EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def validate_output_csv() -> list[str]:
    issues: list[str] = []
    if not OUTPUT_CSV.exists():
        return ["output.csv does not exist at repository root."]

    raw = OUTPUT_CSV.read_bytes()
    if b"\r\n" in raw:
        issues.append("output.csv contains CRLF line endings; SUBMISSION.md requires LF.")

    with open(DATASET_DIR / "marketing_requests.csv", encoding="utf-8", newline="") as f:
        expected_ids = [r["case_id"] for r in csv.DictReader(f)]

    with open(OUTPUT_CSV, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != EXPECTED_HEADER:
            issues.append(f"Header mismatch: got {header}, expected {EXPECTED_HEADER}")
        rows = list(reader)

    if len(rows) != len(expected_ids):
        issues.append(f"Row count mismatch: got {len(rows)}, expected {len(expected_ids)}")

    seen_ids = []
    for i, row in enumerate(rows):
        if len(row) != len(EXPECTED_HEADER):
            issues.append(f"Row {i+1} column count={len(row)} != {len(EXPECTED_HEADER)}")
            continue
        rec = dict(zip(EXPECTED_HEADER, row))
        seen_ids.append(rec["case_id"])
        for col in JSON_COLS:
            cell = rec[col]
            if "\n" in cell or "\r" in cell:
                issues.append(f"{rec['case_id']} {col} contains newlines (must be single-line compact JSON).")
            try:
                parsed = json.loads(cell)
                if not isinstance(parsed, list):
                    issues.append(f"{rec['case_id']} {col} must be a JSON array, got {type(parsed).__name__}.")
            except Exception as exc:
                issues.append(f"{rec['case_id']} {col} invalid JSON: {exc}")

    missing = set(expected_ids) - set(seen_ids)
    extra = set(seen_ids) - set(expected_ids)
    if missing:
        issues.append(f"Missing case_ids in output.csv: {sorted(missing)[:10]}")
    if extra:
        issues.append(f"Unexpected case_ids in output.csv: {sorted(extra)[:10]}")

    return issues


def build_code_zip() -> Path:
    stage = REPO_ROOT / "submission-stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    ignore_names = {"__pycache__", ".venv", "venv", "node_modules", ".env", ".DS_Store"}
    ignore_suffixes = {".pyc", ".pyo"}

    def _copy_filtered(src: Path, dst: Path) -> None:
        for item in src.iterdir():
            if item.name in ignore_names or item.suffix in ignore_suffixes:
                continue
            # Exclude sample benchmark backups to keep code.zip clean and compact
            if item.name in ("sample_run_output.csv", "sample_benchmark.json", "sample_usage_events.jsonl"):
                continue
            target = dst / item.name
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                _copy_filtered(item, target)
            else:
                shutil.copy2(item, target)

    _copy_filtered(CODE_DIR, stage)

    out_zip = REPO_ROOT / "code.zip"
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(stage.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(stage).as_posix())
    shutil.rmtree(stage)
    return out_zip


def main() -> None:
    issues = validate_output_csv()
    if issues:
        print("OUTPUT.CSV VALIDATION FAILED:")
        for iss in issues:
            print(" -", iss)
        raise SystemExit(1)
    print("output.csv validation: PASS (500 rows, UTF-8 LF, exact header & JSON arrays).")

    if not EVAL_MD.exists() or EVAL_MD.stat().st_size == 0:
        raise SystemExit("ERROR: code/evaluation/evaluation.md is missing or empty.")
    if not USAGE_MD.exists() or USAGE_MD.stat().st_size == 0:
        raise SystemExit("ERROR: code/evaluation/usage_report.md is missing or empty.")
    print("evaluation.md & usage_report.md: PRESENT.")

    zpath = build_code_zip()
    with zipfile.ZipFile(zpath, "r") as zf:
        names = zf.namelist()
        bad = zf.testzip()
        assert bad is None, f"Corrupt member in code.zip: {bad}"
    print(f"Built {zpath} ({zpath.stat().st_size / 1024:.1f} KB, {len(names)} files).")
    for req_member in ("README.md", "main.py", "requirements.txt", "evaluation/evaluation.md", "evaluation/usage_report.md"):
        assert req_member in names, f"Missing {req_member} in code.zip!"
    print("code.zip integrity & required files check: PASS.")


if __name__ == "__main__":
    main()
