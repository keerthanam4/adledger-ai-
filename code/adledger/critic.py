"""Neuro-symbolic guardrail and constraint verifier for AdLedger campaign plans."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from .config import DATASET_DIR
from .data_store import MarketingRequest


@dataclass
class CriticResult:
    passed: bool
    errors: list[str]
    warnings: list[str]


def _check_future_leakage(case_id: str, as_of: str, evidence_refs: list[dict[str, Any]]) -> list[str]:
    """Ensure no cited report_id, ab-test, video-segment, or limit has reported_on > as_of."""
    errors: list[str] = []
    source_ids = [str(ref.get("source_id", "")).strip() for ref in evidence_refs if isinstance(ref, dict)]
    if not source_ids:
        return ["evidence_refs_json is empty; every plan must cite supporting source_ids."]

    checks = [
        ("outcome_reports.sqlite", "outcome_reports", "report_id", "outcome-report_"),
        ("secondary_reports.sqlite", "secondary_reports", "report_id", "secondary-report_"),
        ("ad_limits.sqlite", "ad_limits", "limit_id", "ad-limit_"),
        ("video_segment_metrics.sqlite", "video_segment_metrics", "segment_report_id", "video-segment_"),
        ("ab_tests.sqlite", "ab_tests", "comparison_id", "ab-test_"),
        ("delivery_report.sqlite", "delivery_report", "delivery_id", "delivery_"),
    ]
    for db_file, table, id_col, prefix in checks:
        matched = [sid for sid in source_ids if sid.startswith(prefix)]
        if not matched:
            continue
        date_col = "delivery_date" if table == "delivery_report" else "reported_on"
        con = sqlite3.connect(f"file:{DATASET_DIR / db_file}?mode=ro", uri=True)
        try:
            ph = ",".join("?" for _ in matched)
            rows = con.execute(
                f"SELECT DISTINCT {id_col}, {date_col} FROM {table} WHERE {id_col} IN ({ph})",
                matched,
            ).fetchall()
            for sid, rdate in rows:
                if rdate and rdate > as_of:
                    errors.append(f"TEMPORAL LEAKAGE: {sid} has {date_col}={rdate} > as_of={as_of}.")
        finally:
            con.close()
    return errors


def verify_case_plan(req: MarketingRequest, ledger: dict[str, Any], plan: dict[str, Any]) -> CriticResult:
    """Verify hard budget, eligibility, capacity, temporal cutoff, metric, and schema invariants."""
    errors: list[str] = []
    warnings: list[str] = []

    required_fields = [
        "allocations_json",
        "unallocated_budget_usd",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
        "rationale",
    ]
    for field in required_fields:
        if field not in plan:
            errors.append(f"Missing required field: {field}")

    if errors:
        return CriticResult(passed=False, errors=errors, warnings=warnings)

    allocs = plan["allocations_json"]
    if not isinstance(allocs, list):
        errors.append("allocations_json must be a JSON array.")
        allocs = []

    unalloc = plan["unallocated_budget_usd"]
    try:
        unalloc_f = float(unalloc)
    except (TypeError, ValueError):
        errors.append(f"unallocated_budget_usd must be numeric, got {unalloc!r}.")
        unalloc_f = -1.0

    scope_map = {s["scope_id"]: s for s in ledger["scopes"]}
    ledger_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in ledger["ledger_rows"]:
        ledger_by_pair.setdefault((row["scope_id"], row["ad_id"]), []).append(row)

    limits_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for lim in ledger["ad_limits"]:
        limits_by_pair.setdefault((lim["scope_id"], lim["ad_id"]), []).append(lim)

    total_alloc = 0.0
    seen_pairs: set[tuple[str, str]] = set()
    for idx, a in enumerate(allocs):
        if not isinstance(a, dict):
            errors.append(f"Allocation[{idx}] must be an object.")
            continue
        ad_id = a.get("ad_variant_id")
        scope_obj = a.get("scope") or {}
        scope_id = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        amt = a.get("allocation_usd")
        if not ad_id or not scope_id:
            errors.append(f"Allocation[{idx}] missing ad_variant_id or scope.scope_id.")
            continue
        if (ad_id, scope_id) in seen_pairs:
            errors.append(f"Duplicate allocation for ({ad_id}, {scope_id}); combine into a single entry.")
        seen_pairs.add((ad_id, scope_id))
        try:
            amt_f = float(amt)
        except (TypeError, ValueError):
            errors.append(f"Allocation[{idx}] allocation_usd must be numeric, got {amt!r}.")
            continue
        if amt_f <= 0:
            errors.append(f"Allocation[{idx}] allocation_usd={amt_f} must be strictly > 0 (omit unfunded variants).")

        total_alloc += amt_f
        sc = scope_map.get(scope_id)
        if sc is None:
            errors.append(f"Scope {scope_id} does not belong to {req.case_id}.")
            continue
        if not sc.get("eligible"):
            errors.append(f"Ineligible scope funded: {scope_id} has eligible=0.")
        sc_cap = sc.get("max_spend_usd")
        if sc_cap is not None and amt_f > float(sc_cap) + 1e-6:
            errors.append(f"Scope cap violated: {scope_id} allocated ${amt_f} > max_spend_usd ${sc_cap}.")

        # Check ad_limits on (scope_id, ad_id)
        for lim in limits_by_pair.get((scope_id, ad_id), []):
            if lim.get("max_spend_usd") is not None and amt_f > float(lim["max_spend_usd"]) + 1e-6:
                errors.append(
                    f"Ad limit violated: ({ad_id}, {scope_id}) allocated ${amt_f} > {lim['limit_id']} max_spend_usd ${lim['max_spend_usd']}."
                )

        # Check secondary limit & pending status on funded pair
        pair_rows = ledger_by_pair.get((scope_id, ad_id), [])
        if not pair_rows:
            warnings.append(f"Funded ({ad_id}, {scope_id}) has no historical delivery rows in this scope.")
        else:
            # If all rows for this pair fail or are pending on secondary metric, flag unless special case
            meets_list = [r["secondary_calc"]["meets_limit"] for r in pair_rows]
            if all(m is False for m in meets_list):
                errors.append(
                    f"Secondary limit violated: funded ({ad_id}, {scope_id}) fails {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
                )
            elif all(m is None for m in meets_list):
                errors.append(
                    f"Unsupported pending spend: funded ({ad_id}, {scope_id}) has pending/unavailable secondary metric at cutoff {req.as_of}."
                )

            # Check if a strictly better compliant ad exists in the same scope without tighter ad_limit
            if len(pair_rows) == 1 and pair_rows[0]["eligible_and_compliant"]:
                funded_p = pair_rows[0]["primary_calc"].get("value")
                for cand in ledger["ledger_rows"]:
                    if cand["scope_id"] == scope_id and cand["ad_id"] != ad_id and cand["eligible_and_compliant"]:
                        cp = cand["primary_calc"].get("value")
                        cand_cap = cand.get("effective_max_allocation_usd")
                        if funded_p is not None and cp is not None and (cand_cap is None or float(cand_cap) >= amt_f - 1e-6):
                            better = (cp < funded_p - 1e-4) if req.objective == "cost_per_outcome" else (cp > funded_p + 1e-4)
                            if better and not any(a2.get("ad_variant_id") == cand["ad_id"] and (a2.get("scope") or {}).get("scope_id") == scope_id for a2 in allocs):
                                errors.append(
                                    f"Suboptimal ad in {scope_id}: funded {ad_id} ({funded_p}), but compliant {cand['ad_id']} ({cp}) is strictly better and uncapped."
                                )
                                break

    # Check scope-level total spend across multiple ads in the same scope
    spend_by_scope: dict[str, float] = {}
    for a in allocs:
        if isinstance(a, dict) and isinstance(a.get("scope"), dict) and a.get("allocation_usd") is not None:
            sid = a["scope"].get("scope_id")
            if sid:
                spend_by_scope[sid] = spend_by_scope.get(sid, 0.0) + float(a["allocation_usd"])
    for sid, s_amt in spend_by_scope.items():
        sc = scope_map.get(sid)
        if sc and sc.get("max_spend_usd") is not None and s_amt > float(sc["max_spend_usd"]) + 1e-6:
            errors.append(f"Combined scope spend ${s_amt} in {sid} exceeds scope cap ${sc['max_spend_usd']}.")

    # Flag empty allocations when clear compliant rollout placements exist (unless net_value negative)
    if not allocs and req.objective != "net_value" and req.budget_usd > 0:
        has_compliant = any(s.get("ranked_compliant_ads") for s in ledger.get("scope_allocation_summary", []))
        if has_compliant:
            errors.append("allocations_json is empty despite compliant eligible placements and positive budget_usd.")

    # Reconcile total budget
    if unalloc_f < -1e-6:
        errors.append(f"unallocated_budget_usd={unalloc_f} cannot be negative.")
    if abs((total_alloc + unalloc_f) - req.budget_usd) > 0.02:
        errors.append(
            f"Budget reconciliation failed: allocations (${total_alloc}) + unallocated (${unalloc_f}) != budget_usd (${req.budget_usd})."
        )

    # Validate JSON array columns
    for col in ("decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
        if not isinstance(plan[col], list):
            errors.append(f"{col} must be a JSON array.")

    # Validate decision_metrics_json structure
    for idx, dm in enumerate(plan.get("decision_metrics_json") or []):
        if not isinstance(dm, dict):
            errors.append(f"decision_metrics_json[{idx}] must be an object.")
            continue
        for k in ("ad_variant_id", "scope", "primary", "secondary"):
            if k not in dm:
                errors.append(f"decision_metrics_json[{idx}] missing key '{k}'.")
        sec = dm.get("secondary")
        if isinstance(sec, dict):
            val = sec.get("value")
            lim = sec.get("limit")
            op = sec.get("operator")
            meets = sec.get("meets_limit")
            st = sec.get("status")
            if st == "confirmed" and val is not None and lim is not None:
                expected_meets = (float(val) <= float(lim)) if op == "<=" else (float(val) >= float(lim))
                if meets is not expected_meets:
                    errors.append(
                        f"decision_metrics_json[{idx}] meets_limit={meets} contradicts value={val} {op} {lim}."
                    )
            elif st == "pending" and (val is not None or meets is not None):
                errors.append(
                    f"decision_metrics_json[{idx}] has status='pending' so secondary.value and meets_limit must be null."
                )

        # Verify reported primary & secondary values match single-delivery ledger truth
        ad_id = dm.get("ad_variant_id")
        sid = (dm.get("scope") or {}).get("scope_id")
        pair_rows = ledger_by_pair.get((sid, ad_id), [])
        if len(pair_rows) == 1:
            lr = pair_rows[0]
            p_calc = lr["primary_calc"]
            p_rep = dm.get("primary") or {}
            if p_calc["status"] == "confirmed" and p_calc["value"] is not None and p_rep.get("value") is not None:
                if abs(float(p_calc["value"]) - float(p_rep["value"])) > 0.15:
                    errors.append(
                        f"Primary metric mismatch for ({ad_id},{sid}): reported {p_rep.get('value')} vs ledger {p_calc['value']}."
                    )
            s_calc = lr["secondary_calc"]
            s_rep = dm.get("secondary") or {}
            if s_calc["status"] == "confirmed" and s_calc["value_pct"] is not None and s_rep.get("value") is not None:
                if abs(float(s_calc["value_pct"]) - float(s_rep["value"])) > 0.15:
                    errors.append(
                        f"Secondary metric mismatch for ({ad_id},{sid}): reported {s_rep.get('value')}% vs ledger {s_calc['value_pct']}%."
                    )

    # Check decision_metrics_json vs allocations_json optimality in the same scope
    dm_list = plan.get("decision_metrics_json") or []
    for a in allocs:
        if not isinstance(a, dict) or not isinstance(a.get("scope"), dict):
            continue
        aid = a.get("ad_variant_id")
        sid = a["scope"].get("scope_id")
        amt_a = float(a.get("allocation_usd") or 0)
        mine = [d for d in dm_list if isinstance(d, dict) and d.get("ad_variant_id") == aid and (d.get("scope") or {}).get("scope_id") == sid]
        if not mine:
            continue
        mp = (mine[0].get("primary") or {}).get("value")
        if mp is None:
            continue
        for d in dm_list:
            if not isinstance(d, dict) or (d.get("scope") or {}).get("scope_id") != sid or d.get("ad_variant_id") == aid:
                continue
            sec = d.get("secondary") or {}
            dp = (d.get("primary") or {}).get("value")
            if sec.get("meets_limit") is True and dp is not None:
                better = (float(dp) < float(mp) - 0.01) if req.objective == "cost_per_outcome" else (float(dp) > float(mp) + 0.01)
                if better and not any(a2.get("ad_variant_id") == d.get("ad_variant_id") and (a2.get("scope") or {}).get("scope_id") == sid for a2 in allocs if isinstance(a2, dict)):
                    cand_lims = limits_by_pair.get((sid, d.get("ad_variant_id")), [])
                    blocked = any(l.get("max_spend_usd") is not None and float(l["max_spend_usd"]) < amt_a for l in cand_lims)
                    if not blocked:
                        errors.append(
                            f"Allocation contradicts decision_metrics_json in {sid}: funded {aid} ({mp}), but compliant {d.get('ad_variant_id')} ({dp}) is strictly better."
                        )
                        break

    # Check A/B test coverage when ab_tests exist or question asks for a proposed test
    comps = plan.get("comparisons_json") or []
    if ledger.get("ab_tests") and not any(isinstance(c, dict) and c.get("status") == "analyzed" for c in comps):
        errors.append("Completed ab_tests exist at cutoff, so comparisons_json must include an analyzed entry.")
    q_low = req.question.lower()
    asks_proposed = any(k in q_low for k in ("propose a ", "propose one ", "design a test", "follow-up a/b test"))
    asks_test_cost = any(k in q_low for k in ("test price", "arm costs", "one-time fee", "setup fee", "per arm", "requires at least $"))
    if (asks_proposed or asks_test_cost) and not any(isinstance(c, dict) and c.get("status") == "proposed" for c in comps):
        errors.append("Request asks to propose/design a future test, so comparisons_json must include a status='proposed' entry.")
    if asks_test_cost:
        for c in comps:
            if isinstance(c, dict) and c.get("status") == "proposed":
                if "estimated_cost_usd" not in c or "fits_budget" not in c:
                    errors.append("Proposed test must include estimated_cost_usd, available_for_test_usd, and fits_budget when test prices are given.")

    # Temporal leakage check on citations
    if isinstance(plan.get("evidence_refs_json"), list):
        errors.extend(_check_future_leakage(req.case_id, req.as_of, plan["evidence_refs_json"]))

    # Rationale check
    rationale = str(plan.get("rationale", "")).strip()
    if not rationale:
        errors.append("rationale cannot be empty.")

    return CriticResult(passed=len(errors) == 0, errors=errors, warnings=warnings)
