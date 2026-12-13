"""Three-pillar evaluator (Evidence, Reasoning, Decision) and 37-sample benchmark scorer."""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel

from .config import DATASET_DIR, EVAL_DIR, OUTPUT_CSV_PATH, Settings, TRACE_DIR
from .critic import verify_case_plan
from .data_store import DatasetStore, MarketingRequest, load_requests, load_sample_outputs
from .usage_tracker import UsageTracker


class LLMReasoningCheck(BaseModel):
    reasoning_supported: bool
    creative_and_ab_faithful: bool
    issue_summary: str = ""


def _parse_row_plan(row: dict[str, str]) -> dict[str, Any]:
    return {
        "allocations_json": json.loads(row["allocations_json"] or "[]"),
        "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
        "decision_metrics_json": json.loads(row["decision_metrics_json"] or "[]"),
        "creative_recommendations_json": json.loads(row["creative_recommendations_json"] or "[]"),
        "comparisons_json": json.loads(row["comparisons_json"] or "[]"),
        "evidence_refs_json": json.loads(row["evidence_refs_json"] or "[]"),
        "rationale": row.get("rationale", ""),
    }


def evaluate_single_case(
    req: MarketingRequest,
    store: DatasetStore,
    plan: dict[str, Any],
    trace: dict[str, Any] | None = None,
    llm_client: genai.Client | None = None,
    eval_model: str = "gemini-3.5-flash-lite",
    usage_tracker: UsageTracker | None = None,
) -> dict[str, Any]:
    """Evaluate one case across Evidence, Reasoning, and Decision."""
    ledger = store.build_case_ledger(req)
    critic = verify_case_plan(req, ledger, plan)

    # --- Pillar 1: Evidence ---
    evidence_issues: list[str] = []
    tool_calls = [t.get("tool") for t in (trace or {}).get("tool_calls", []) if t.get("tool")]
    if trace is not None:
        if "get_campaign_brief" not in tool_calls:
            evidence_issues.append("Agent did not retrieve campaign brief via tool.")
        if "get_scopes_and_limits" not in tool_calls:
            evidence_issues.append("Agent did not query scopes and limits via tool.")
        if "get_performance_ledger" not in tool_calls:
            evidence_issues.append("Agent did not query performance ledger via tool.")
        if ledger["ab_tests"] and "get_ab_tests_and_video_segments" not in tool_calls:
            evidence_issues.append("Completed A/B tests exist at cutoff but agent did not query ab_tests.")
    for e in critic.errors:
        if "TEMPORAL LEAKAGE" in e or "evidence_refs_json" in e:
            evidence_issues.append(e)
    evidence_ok = len(evidence_issues) == 0

    # --- Pillar 2: Reasoning ---
    reasoning_issues: list[str] = []
    # Check decision_metrics_json values against ledger ground truth where exact delivery match exists
    ledger_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for lr in ledger["ledger_rows"]:
        ledger_by_pair.setdefault((lr["scope_id"], lr["ad_id"]), []).append(lr)

    for dm in plan.get("decision_metrics_json", []):
        if not isinstance(dm, dict):
            continue
        ad_id = dm.get("ad_variant_id")
        sid = (dm.get("scope") or {}).get("scope_id")
        pair_rows = ledger_by_pair.get((sid, ad_id), [])
        if len(pair_rows) == 1:
            lr = pair_rows[0]
            p_calc = lr["primary_calc"]
            p_rep = dm.get("primary") or {}
            if p_calc["status"] == "confirmed" and p_calc["value"] is not None and p_rep.get("value") is not None:
                if abs(float(p_calc["value"]) - float(p_rep["value"])) > 0.15:
                    reasoning_issues.append(
                        f"Primary metric mismatch for ({ad_id},{sid}): reported {p_rep.get('value')} vs ledger {p_calc['value']}."
                    )
            s_calc = lr["secondary_calc"]
            s_rep = dm.get("secondary") or {}
            if s_calc["status"] == "confirmed" and s_calc["value_pct"] is not None and s_rep.get("value") is not None:
                if abs(float(s_calc["value_pct"]) - float(s_rep["value"])) > 0.15:
                    reasoning_issues.append(
                        f"Secondary metric mismatch for ({ad_id},{sid}): reported {s_rep.get('value')}% vs ledger {s_calc['value_pct']}%."
                    )

    # Check A/B test cost & deadline fields if question specifies test pricing
    q_low = req.question.lower()
    if any(kw in q_low for kw in ("test price", "test costs", "arm costs", "one-time fee", "setup fee")):
        proposed = [c for c in plan.get("comparisons_json", []) if isinstance(c, dict) and c.get("status") == "proposed"]
        for c in proposed:
            if "estimated_cost_usd" not in c or "fits_budget" not in c:
                reasoning_issues.append("Proposed test missing estimated_cost_usd or fits_budget despite test price in request.")

    for e in critic.errors:
        if "meets_limit" in e or "pending" in e.lower() or "decision_metrics_json" in e:
            reasoning_issues.append(e)

    if llm_client is not None:
        try:
            judge_prompt = (
                f"Audit this campaign decision for `{req.case_id}`.\n"
                f"Question: {req.question}\n"
                f"As-of cutoff: {req.as_of}, Deadline: {req.decision_deadline}, Budget: ${req.budget_usd}, "
                f"Objective: {req.objective}, Secondary limit: {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%\n"
                f"Plan JSON: {json.dumps(plan, ensure_ascii=False)[:6000]}\n"
                "Verify whether the plan's claims, creative references, and A/B comparisons logically follow from valid metrics and answer the client's question."
            )
            resp = llm_client.models.generate_content(
                model=eval_model,
                contents=judge_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=LLMReasoningCheck,
                ),
            )
            if usage_tracker is not None:
                usage_tracker.record_response(stage="evaluator", case_id=req.case_id, model=eval_model, response=resp)
            jres = json.loads(resp.text)
            if not jres.get("reasoning_supported", True) or not jres.get("creative_and_ab_faithful", True):
                if jres.get("issue_summary"):
                    reasoning_issues.append(f"LLM Judge: {jres['issue_summary']}")
        except Exception as exc:
            reasoning_issues.append(f"LLM Judge error: {exc}")

    reasoning_ok = len(reasoning_issues) == 0

    # --- Pillar 3: Decision ---
    decision_issues: list[str] = []
    for e in critic.errors:
        if any(
            k in e
            for k in (
                "Budget reconciliation",
                "Ineligible scope",
                "Scope cap",
                "Ad limit",
                "Secondary limit",
                "Unsupported pending",
                "Combined scope spend",
                "Allocation",
                "unallocated_budget_usd",
            )
        ):
            decision_issues.append(e)
    decision_ok = len(decision_issues) == 0

    if evidence_ok and reasoning_ok and decision_ok:
        verdict = "PASS"
    elif decision_ok and evidence_ok:
        verdict = "WARN"
    else:
        verdict = "FAIL"

    return {
        "case_id": req.case_id,
        "campaign_id": req.campaign_id,
        "objective": req.objective,
        "verdict": verdict,
        "evidence_ok": evidence_ok,
        "reasoning_ok": reasoning_ok,
        "decision_ok": decision_ok,
        "evidence_issues": evidence_issues,
        "reasoning_issues": reasoning_issues,
        "decision_issues": decision_issues,
        "tools_used": tool_calls,
        "critic_retries": max(0, len((trace or {}).get("critic_history", [])) - 1),
    }


def evaluate_against_samples(results_by_case: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare generated plans against the 37 worked sample_output.csv benchmarks."""
    sample_out = load_sample_outputs()
    total = 0
    exact_alloc_matches = 0
    unalloc_within_1 = 0
    primary_matches = 0

    per_case = []
    for cid, exp_row in sample_out.items():
        if cid not in results_by_case:
            continue
        total += 1
        got = results_by_case[cid]["plan"]
        exp_alloc = json.loads(exp_row["allocations_json"])
        got_alloc = got.get("allocations_json", [])

        exp_set = {(a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in exp_alloc}
        got_set = {
            (a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id"), round(float(a.get("allocation_usd", 0)), 2))
            for a in got_alloc
            if isinstance(a, dict)
        }
        alloc_match = exp_set == got_set
        if alloc_match:
            exact_alloc_matches += 1

        exp_unalloc = float(exp_row["unallocated_budget_usd"])
        got_unalloc = float(got.get("unallocated_budget_usd", -1))
        u_ok = abs(exp_unalloc - got_unalloc) <= 1.0
        if u_ok:
            unalloc_within_1 += 1

        # Check funded pair overlap ignoring minor rounding
        exp_pairs = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in exp_alloc}
        got_pairs = {(a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id")) for a in got_alloc if isinstance(a, dict)}
        if exp_pairs == got_pairs:
            primary_matches += 1

        per_case.append({
            "case_id": cid,
            "exact_alloc_match": alloc_match,
            "funded_pair_match": exp_pairs == got_pairs,
            "unallocated_match": u_ok,
            "expected_alloc": exp_alloc,
            "got_alloc": got_alloc,
        })

    return {
        "total_samples_evaluated": total,
        "exact_alloc_matches": exact_alloc_matches,
        "funded_pair_matches": primary_matches,
        "unallocated_matches": unalloc_within_1,
        "per_case": per_case,
    }


def run_full_evaluation(
    csv_path: Path = OUTPUT_CSV_PATH,
    requests_csv: Path | None = None,
    use_llm_judge: bool = False,
    settings: Settings | None = None,
    usage_tracker: UsageTracker | None = None,
    out_md_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run the 3-pillar evaluator on every row in output.csv + traces and write evaluation.md."""
    settings = settings or Settings.from_env()
    store = DatasetStore()
    reqs = {r.case_id: r for r in load_requests(requests_csv)}

    with open(csv_path, encoding="utf-8", newline="") as f:
        out_rows = list(csv.DictReader(f))

    llm_client = genai.Client(api_key=settings.gemini_api_key) if (use_llm_judge and settings.gemini_api_key) else None

    def _eval_one(row: dict[str, str]) -> dict[str, Any]:
        cid = row["case_id"]
        req = reqs[cid]
        plan = _parse_row_plan(row)
        trace_file = TRACE_DIR / f"{cid}.json"
        trace = json.loads(trace_file.read_text(encoding="utf-8")) if trace_file.exists() else None
        return evaluate_single_case(
            req=req,
            store=store,
            plan=plan,
            trace=trace,
            llm_client=llm_client,
            eval_model=settings.eval_model,
            usage_tracker=usage_tracker,
        )

    verdicts: list[dict[str, Any]] = []
    workers = min(8, settings.concurrency) if use_llm_judge else 8
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_eval_one, row) for row in out_rows]
        for fut in as_completed(futs):
            verdicts.append(fut.result())

    # Sort deterministically by request order
    order = {cid: i for i, cid in enumerate(reqs.keys())}
    verdicts.sort(key=lambda v: order.get(v["case_id"], 999999))

    write_evaluation_markdown(verdicts, out_path=out_md_path or (EVAL_DIR / "evaluation.md"))
    return verdicts


def write_evaluation_markdown(verdicts: list[dict[str, Any]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(verdicts)
    passed = sum(1 for v in verdicts if v["verdict"] == "PASS")
    warned = sum(1 for v in verdicts if v["verdict"] == "WARN")
    failed = sum(1 for v in verdicts if v["verdict"] == "FAIL")
    ev_ok = sum(1 for v in verdicts if v["evidence_ok"])
    re_ok = sum(1 for v in verdicts if v["reasoning_ok"])
    de_ok = sum(1 for v in verdicts if v["decision_ok"])
    healed = sum(1 for v in verdicts if v["critic_retries"] > 0 and v["verdict"] == "PASS")

    lines = [
        "# AdLedger Full-Run Evaluation Report",
        "",
        f"Evaluated **{total}** scored requests across **Evidence**, **Reasoning**, and **Decision**.",
        "",
        "## Summary",
        "",
        "| Metric | Count | Rate |",
        "| --- | ---: | ---: |",
        f"| Overall `PASS` | {passed} / {total} | {100.0 * passed / max(1, total):.1f}% |",
        f"| Overall `WARN` | {warned} / {total} | {100.0 * warned / max(1, total):.1f}% |",
        f"| Overall `FAIL` | {failed} / {total} | {100.0 * failed / max(1, total):.1f}% |",
        f"| Pillar 1 — Evidence Passed | {ev_ok} / {total} | {100.0 * ev_ok / max(1, total):.1f}% |",
        f"| Pillar 2 — Reasoning Passed | {re_ok} / {total} | {100.0 * re_ok / max(1, total):.1f}% |",
        f"| Pillar 3 — Decision Passed | {de_ok} / {total} | {100.0 * de_ok / max(1, total):.1f}% |",
        f"| Self-Healed via Critic Loop | {healed} | — |",
        "",
        "## Per-Case Verdicts",
        "",
        "| `case_id` | Campaign | Objective | Verdict | Evidence | Reasoning | Decision | Retries | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for v in verdicts:
        notes = "; ".join(v["evidence_issues"] + v["reasoning_issues"] + v["decision_issues"]) or "All checks passed."
        notes = notes.replace("|", "/").replace("\n", " ")
        lines.append(
            f"| `{v['case_id']}` | `{v['campaign_id']}` | `{v['objective']}` | **{v['verdict']}** | "
            f"{'PASS' if v['evidence_ok'] else 'FAIL'} | {'PASS' if v['reasoning_ok'] else 'FAIL'} | "
            f"{'PASS' if v['decision_ok'] else 'FAIL'} | {v['critic_retries']} | {notes} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
