"""Standalone evaluator runner: python3 code/evaluation/main.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from adledger.config import DATASET_DIR, OUTPUT_CSV_PATH, Settings
from adledger.data_store import load_requests
from adledger.evaluator import run_full_evaluation
from adledger.usage_tracker import UsageTracker


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AdLedger 3-pillar evaluator on output.csv.")
    parser.add_argument("--csv", type=str, default=str(OUTPUT_CSV_PATH), help="Path to output CSV.")
    parser.add_argument("--requests", type=str, default=str(DATASET_DIR / "marketing_requests.csv"))
    parser.add_argument("--llm-judge", action="store_true", help="Enable Gemini LLM-as-Judge reasoning verification.")
    args = parser.parse_args()

    settings = Settings.from_env()
    usage_tracker = UsageTracker()
    usage_tracker.load_existing()

    req_path = Path(args.requests)
    reqs = load_requests(req_path)
    verdicts = run_full_evaluation(
        csv_path=Path(args.csv),
        requests_csv=req_path,
        use_llm_judge=args.llm_judge,
        settings=settings,
        usage_tracker=usage_tracker,
    )
    passed = sum(1 for v in verdicts if v["verdict"] == "PASS")
    warned = sum(1 for v in verdicts if v["verdict"] == "WARN")
    failed = sum(1 for v in verdicts if v["verdict"] == "FAIL")
    print(f"[Evaluator] Total={len(verdicts)} PASS={passed} WARN={warned} FAIL={failed}")
    usage_tracker.write_usage_report(num_requests=len(reqs))
    print("[Usage] Updated code/evaluation/usage_report.md")


if __name__ == "__main__":
    main()
