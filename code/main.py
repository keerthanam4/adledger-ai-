"""CLI entrypoint for AdLedger: python3 code/main.py."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from adledger.agent import AdLedgerAgent, format_csv_row
from adledger.config import ARTIFACTS_DIR, DATASET_DIR, OUTPUT_CSV_PATH, Settings, TRACE_DIR
from adledger.data_store import DatasetStore, MarketingRequest, load_requests
from adledger.evaluator import evaluate_against_samples, run_full_evaluation
from adledger.usage_tracker import UsageTracker
from adledger.vlm_indexer import build_or_update_creative_index

CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def write_output_csv(rows: list[dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in CSV_COLUMNS})


def _group_batches(reqs: list[MarketingRequest], batch_size: int) -> list[list[MarketingRequest]]:
    if batch_size <= 1:
        return [[r] for r in reqs]
    # Sort by campaign_id so same-campaign requests stay together, then chunk into uniform batches
    ordered = sorted(reqs, key=lambda r: (r.campaign_id, r.case_id))
    return [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AdLedger agent & evaluator on HackerRank Orchestrate requests.")
    parser.add_argument("--sample", action="store_true", help="Run against dataset/sample_marketing_requests.csv (37 cases).")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of requests to run (0 = all).")
    parser.add_argument("--batch-size", type=int, default=4, help="Requests per batched Gemini call (1 = single-case tool loop).")
    parser.add_argument("--resume", action="store_true", help="Reuse cached traces in code/artifacts/traces/ if present.")
    parser.add_argument("--skip-index", action="store_true", help="Skip VLM creative indexing step if cache exists.")
    parser.add_argument("--llm-eval", action="store_true", help="Include Gemini LLM-as-Judge in evaluation.")
    parser.add_argument("--output", type=str, default="", help="Optional custom output CSV path.")
    args = parser.parse_args()

    settings = Settings.from_env()
    if not settings.gemini_api_key:
        raise SystemExit("ERROR: GEMINI_API_KEY is not set. Add it to .env at the repo root or environment variables.")

    usage_tracker = UsageTracker()
    if args.resume:
        usage_tracker.load_existing()
    else:
        usage_tracker.reset()

    store = DatasetStore()
    req_csv = DATASET_DIR / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    requests = load_requests(req_csv)
    if args.limit > 0:
        requests = requests[: args.limit]

    out_path = Path(args.output) if args.output else (ARTIFACTS_DIR / "sample_run_output.csv" if args.sample else OUTPUT_CSV_PATH)

    creative_index = (
        build_or_update_creative_index(settings=settings, usage_tracker=usage_tracker, force=False)
        if not args.skip_index
        else {}
    )
    agent = AdLedgerAgent(store=store, settings=settings, usage_tracker=usage_tracker, creative_index=creative_index)

    results_by_case: dict[str, dict] = {}
    pending_reqs: list[MarketingRequest] = []
    for req in requests:
        trace_file = TRACE_DIR / f"{req.case_id}.json"
        if args.resume and trace_file.exists():
            cached = json.loads(trace_file.read_text(encoding="utf-8"))
            if cached.get("final_critic_passed"):
                results_by_case[req.case_id] = cached
                continue
        pending_reqs.append(req)

    batches = _group_batches(pending_reqs, args.batch_size)
    print(
        f"[AdLedger] Running {len(pending_reqs)} requests in {len(batches)} batches "
        f"(cached={len(results_by_case)}, model={settings.agent_model}, workers={settings.concurrency})..."
    )

    with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
        futs = {pool.submit(agent.solve_batch, b, True): b for b in batches}
        done_cases = 0
        for fut in as_completed(futs):
            b = futs[fut]
            res_list = fut.result()
            for res in res_list:
                done_cases += 1
                results_by_case[res["case_id"]] = res
                status = "PASS" if res["final_critic_passed"] else "CRITIC_WARN"
                if done_cases % 10 == 0 or done_cases == len(pending_reqs) or status != "PASS":
                    print(
                        f"[AdLedger] {done_cases}/{len(pending_reqs)} {res['case_id']}: {status} "
                        f"(tools={len(res['tool_calls'])}, retries={len(res['critic_history'])-1})",
                        flush=True,
                    )

    ordered_rows = [format_csv_row(r, results_by_case[r.case_id]["plan"]) for r in requests]
    write_output_csv(ordered_rows, out_path)
    print(f"[AdLedger] Wrote {len(ordered_rows)} rows to {out_path}", flush=True)

    if args.sample:
        bench = evaluate_against_samples(results_by_case)
        (ARTIFACTS_DIR / "sample_benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
        print(
            f"[Benchmark 37] exact_alloc={bench['exact_alloc_matches']}/{bench['total_samples_evaluated']}, "
            f"funded_pairs={bench['funded_pair_matches']}/{bench['total_samples_evaluated']}, "
            f"unalloc={bench['unallocated_matches']}/{bench['total_samples_evaluated']}",
            flush=True,
        )
    else:
        verdicts = run_full_evaluation(
            csv_path=out_path,
            requests_csv=req_csv,
            use_llm_judge=args.llm_eval,
            settings=settings,
            usage_tracker=usage_tracker,
        )
        passed = sum(1 for v in verdicts if v["verdict"] == "PASS")
        print(f"[Evaluator] {passed}/{len(verdicts)} PASS -> code/evaluation/evaluation.md", flush=True)
        usage_tracker.write_usage_report(num_requests=len(requests))
        print("[Usage] Wrote code/evaluation/usage_report.md", flush=True)


if __name__ == "__main__":
    main()
