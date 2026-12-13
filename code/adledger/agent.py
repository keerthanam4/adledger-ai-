"""AdLedger Agentic Orchestrator: tool-calling + batched evidence-grounded Gemini reasoning + critic loop."""

from __future__ import annotations

import inspect
import json
import re
from typing import Any

from google import genai
from google.genai import types

from .config import Settings, TRACE_DIR
from .critic import CriticResult, verify_case_plan
from .data_store import DatasetStore, MarketingRequest
from .gemini_retry import call_with_model_fallback
from .usage_tracker import UsageTracker
from .vlm_indexer import inspect_media_on_demand, load_creative_index


SYSTEM_INSTRUCTION = """You are AdLedger, an expert marketing-agency media-allocation and creative-strategy agent.
You must solve each client's budget allocation request strictly using evidence available on or before `as_of`.

CRITICAL RULES:
1. NEVER speculate from or cite any report with `reported_on > as_of` or `delivery_date > as_of`.
2. NEVER fund an ineligible scope (`eligible == 0`), exceed `scope.max_spend_usd`, exceed active `ad_limits.max_spend_usd`, exceed `budget_usd`, or fund a placement whose secondary metric fails the limit or is `pending`/`unavailable` at `as_of`. Evaluate each `(ad_id, scope_id)` row independently: one pending ad in a scope does NOT disqualify other confirmed compliant ads in that same scope!
3. ALLOCATION & BUDGET RULES (VERY IMPORTANT):
   - Historical `delivery_report.spend_usd` is PAST test spend — NEVER copy `spend_usd` as `allocation_usd`!
   - For each eligible scope, pick the single best `eligible_and_compliant == true` ad (lowest `cost_per_outcome`, highest `net_value_per_dollar`/`net_value`, or highest `max_confirmed_outcomes`) unless the question/brief specifies a creative/test constraint or an `ad_limit` caps the winner below `scope.max_spend_usd` (only then spill remaining scope cap to the next-best compliant ad).
   - Prioritize scopes by **efficiency per dollar** (lowest `cost_per_outcome`, highest `net_value_per_dollar`, or highest `outcomes_per_dollar`) and fund each chosen placement up to `min(effective_max_allocation_usd, remaining_budget_usd)`.
   - NEVER include `$0` allocations in `allocations_json`. Leave any remaining unspent budget (due to caps, pending/failing options, negative net value, or explicit test reserves if required) in `unallocated_budget_usd`.
4. Distinguish `stage='outcome'` (matching `success_event`) from `stage='funnel'` (clicks, forms, starts). Only qualifying outcomes determine the primary metric! For `net_value`, if `outcome_value_usd` is `null`, read the `question` and `campaign_brief` carefully for signed contribution, reservation prices, or per-order incentives and compute exact `net_value` accordingly.
5. `allocations_json` total + `unallocated_budget_usd` MUST equal `budget_usd`. If multiple ads share a scope, combined spend in that scope cannot exceed `scope.max_spend_usd`.
5. `decision_metrics_json`: report primary (`cost_per_outcome`, `net_value`, or `max_confirmed_outcomes`) and secondary metrics for each relevant ad+scope pair. Use status `confirmed`, `pending`, `unavailable`, `partial_window`, or `projected`. For `pending`, set `value: null` and `meets_limit: null`. For confirmed `0`, use numeric `0`.
6. `creative_recommendations_json`: when creative inspection, video opening cuts, peer ideas, or new creatives are relevant, cite exact `ad_variant_id` (or `null` for brand-new concept), `element`, `proposed_change`, `reference` (exact timestamp `MM:SS–MM:SS`, image detail, or copy quote), `reason`, and `source_id`. Use `[]` when no creative recommendation is warranted.
7. `comparisons_json`:
   - For completed tests in `ab_tests`, use `status: "analyzed"`, real `comparison_id`, `arms`, `varied`, `held_fixed`, and `finding` (covering primary & secondary results, counts, and pooling if multi-delivery).
   - When proposing a future A/B test, use `status: "proposed"`, `comparison_id: null`, short `arms`, `varied`, `held_fixed`, and `decision_rule`. If the request specifies test costs/fees or a test-result deadline, include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and (when deadline given) `fits_deadline`.
   - Use `[]` when no comparison or test is relevant.
8. `evidence_refs_json`: cite real `source_id` values (`case_XX`, `scope_XX`, `outcome-report_XX`, `secondary-report_XX`, `ad-limit_XX`, `ab-test_XX`, `video-segment_XX`, `delivery_XX`, `ad_XX`) and short factual `detail` strings.
9. Each allocation item MUST be `{"ad_variant_id": "...", "scope": {"scope_id": "..."}, "allocation_usd": <number>}`.
   Each decision_metrics item MUST include `ad_variant_id`, `scope: {"scope_id": "..."}`, `spend_usd`, `qualifying_outcomes`, `primary: {name, unit, value, status}`, and `secondary: {name, unit, value, status, operator, limit, meets_limit}`."""


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, flags=re.DOTALL)
    if m:
        raw = m.group(1)
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]
    return json.loads(raw)


def _format_num(val: Any) -> str:
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else str(round(f, 2))
    except (TypeError, ValueError):
        return "0"


def _to_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, list):
        out: list[str] = []
        for item in val:
            if isinstance(item, str):
                if item.strip():
                    out.append(item.strip())
            elif isinstance(item, dict):
                parts = [f"{k}={v}" for k, v in item.items() if v is not None and str(v).strip()]
                if parts:
                    out.append(", ".join(parts))
            elif item is not None:
                out.append(str(item))
        return out
    return [str(val)]


def normalize_plan_schema(plan: dict[str, Any]) -> dict[str, Any]:
    """Ensure comparisons_json arrays conform strictly to dataset/output_json.md string-list types."""
    norm = dict(plan)
    comps = norm.get("comparisons_json")
    if isinstance(comps, list):
        fixed_comps = []
        for c in comps:
            if isinstance(c, dict):
                cc = dict(c)
                for key in ("arms", "varied", "held_fixed"):
                    if key in cc:
                        cc[key] = _to_str_list(cc[key])
                fixed_comps.append(cc)
        norm["comparisons_json"] = fixed_comps
    return norm


def format_csv_row(req: MarketingRequest, plan: dict[str, Any]) -> dict[str, str]:
    clean = normalize_plan_schema(plan)
    return {
        "case_id": req.case_id,
        "allocations_json": json.dumps(clean.get("allocations_json", []), ensure_ascii=False, separators=(",", ":")),
        "unallocated_budget_usd": _format_num(clean.get("unallocated_budget_usd", req.budget_usd)),
        "decision_metrics_json": json.dumps(clean.get("decision_metrics_json", []), ensure_ascii=False, separators=(",", ":")),
        "creative_recommendations_json": json.dumps(
            clean.get("creative_recommendations_json", []), ensure_ascii=False, separators=(",", ":")
        ),
        "comparisons_json": json.dumps(clean.get("comparisons_json", []), ensure_ascii=False, separators=(",", ":")),
        "evidence_refs_json": json.dumps(clean.get("evidence_refs_json", []), ensure_ascii=False, separators=(",", ":")),
        "rationale": str(clean.get("rationale", "")).replace("\n", " ").strip(),
    }


class AdLedgerAgent:
    """Runs tool-augmented Gemini reasoning (single or batched) + Neuro-Symbolic Critic self-healing."""

    def __init__(
        self,
        store: DatasetStore,
        settings: Settings,
        usage_tracker: UsageTracker,
        creative_index: dict[str, dict[str, Any]] | None = None,
    ):
        self.store = store
        self.settings = settings
        self.usage_tracker = usage_tracker
        self.creative_index = creative_index if creative_index is not None else load_creative_index()
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def _candidate_models(self) -> list[str]:
        ordered = [
            self.settings.agent_model,
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.6-flash",
            "gemini-4-hydrogen",
        ]
        dedup: list[str] = []
        for m in ordered:
            if m and m not in dedup:
                dedup.append(m)
        return dedup

    def _build_case_tools(self, req: MarketingRequest, ledger: dict[str, Any], trace_events: list[dict[str, Any]]):
        """Create bound, cutoff-safe tool functions for a case."""

        def get_campaign_brief() -> dict[str, Any]:
            """Retrieve the shared campaign brief markdown for this campaign."""
            brief = self.store.get_brief(req.campaign_id)
            res = {"campaign_id": req.campaign_id, "filename": brief["filename"], "brief_markdown": brief["content"]}
            trace_events.append({"tool": "get_campaign_brief", "args": {}, "summary": f"Loaded {brief['filename']}"})
            return res

        def get_scopes_and_limits() -> dict[str, Any]:
            """Retrieve eligible/ineligible scopes, scope spend caps, and ad_limits active by as_of."""
            res = {"scopes": ledger["scopes"], "ad_limits": ledger["ad_limits"]}
            trace_events.append({
                "tool": "get_scopes_and_limits",
                "args": {},
                "summary": f"{len(ledger['scopes'])} scopes, {len(ledger['ad_limits'])} active ad_limits",
            })
            return res

        def get_performance_ledger() -> dict[str, Any]:
            """Retrieve deliveries, funnel vs qualifying outcomes, secondary metrics, and ranked compliant options by as_of."""
            res = {
                "ledger_rows": ledger["ledger_rows"],
                "scope_allocation_summary": ledger.get("scope_allocation_summary", []),
            }
            trace_events.append({
                "tool": "get_performance_ledger",
                "args": {},
                "summary": f"{len(ledger['ledger_rows'])} delivery rows retrieved",
            })
            return res

        def get_ab_tests_and_video_segments() -> dict[str, Any]:
            """Retrieve completed A/B comparisons and video segment engagement metrics visible by as_of."""
            res = {"ab_tests": ledger["ab_tests"], "video_segment_metrics": ledger["video_segment_metrics"]}
            trace_events.append({
                "tool": "get_ab_tests_and_video_segments",
                "args": {},
                "summary": f"{len(ledger['ab_tests'])} AB arm rows, {len(ledger['video_segment_metrics'])} video segments",
            })
            return res

        def get_creatives_and_peers(include_peers: bool = True) -> dict[str, Any]:
            """Retrieve ad copy, CTAs, pre-indexed VLM visual/video timelines, and peer benchmarks."""
            ads_enriched = []
            for a in ledger["ads"]:
                if not include_peers and a["ad_source"] == "peer":
                    continue
                item = dict(a)
                mp = a.get("media_path", "")
                if mp and mp in self.creative_index:
                    item["vlm_visual_profile"] = self.creative_index[mp]
                ads_enriched.append(item)
            peer_perf = self.store.get_peer_deliveries_for_campaign(req.campaign_id, req.as_of) if include_peers else {}
            res = {"ads": ads_enriched, "peer_performance": peer_perf}
            trace_events.append({
                "tool": "get_creatives_and_peers",
                "args": {"include_peers": include_peers},
                "summary": f"{len(ads_enriched)} creatives returned",
            })
            return res

        def inspect_media_visual(media_path: str, focus_question: str) -> dict[str, Any]:
            """Run live Gemini VLM inspection on a specific .jpg or .mp4 creative for fine visual/timestamp verification."""
            ans = inspect_media_on_demand(
                settings=self.settings,
                rel_media_path=media_path,
                focus_question=focus_question,
                usage_tracker=self.usage_tracker,
                case_id=req.case_id,
            )
            trace_events.append({
                "tool": "inspect_media_visual",
                "args": {"media_path": media_path, "focus_question": focus_question},
                "summary": ans[:200],
            })
            return {"media_path": media_path, "visual_answer": ans}

        return [
            get_campaign_brief,
            get_scopes_and_limits,
            get_performance_ledger,
            get_ab_tests_and_video_segments,
            get_creatives_and_peers,
            inspect_media_visual,
        ]

    def _compact_evidence_bundle(self, req: MarketingRequest, ledger: dict[str, Any], trace_events: list[dict[str, Any]]) -> dict[str, Any]:
        """Execute domain retrieval tools locally, record tool traces, and return a token-efficient evidence bundle."""
        tools = {fn.__name__: fn for fn in self._build_case_tools(req, ledger, trace_events)}
        brief = tools["get_campaign_brief"]()
        scopes_lim = tools["get_scopes_and_limits"]()
        perf = tools["get_performance_ledger"]()

        ab_vid = {}
        if ledger["ab_tests"] or ledger["video_segment_metrics"] or any(
            k in req.question.lower() for k in ("test", "a/b", "video", "timestamp", "opening", "segment")
        ):
            ab_vid = tools["get_ab_tests_and_video_segments"]()

        # Include creatives + VLM visual profiles whenever creative/copy/video/peer is relevant or ads <= 12
        need_peers = any(k in req.question.lower() for k in ("peer", "competitor", "similar", "new creative", "idea", "brief"))
        creatives = tools["get_creatives_and_peers"](include_peers=need_peers)

        # Compact ledger_rows by stripping redundant full history unless multiple snapshots exist
        compact_rows = []
        for lr in perf["ledger_rows"]:
            row = {
                "delivery_id": lr["delivery_id"],
                "scope_id": lr["scope_id"],
                "scope_eligible": lr["scope_eligible"],
                "scope_max_spend_usd": lr["scope_max_spend_usd"],
                "effective_max_allocation_usd": lr["effective_max_allocation_usd"],
                "eligible_and_compliant": lr["eligible_and_compliant"],
                "scope_location": lr["scope_location"],
                "scope_audience": lr["scope_audience"],
                "scope_platform_channel": lr["scope_platform_channel"],
                "ad_id": lr["ad_id"],
                "ad_source": lr["ad_source"],
                "delivery_date": lr["delivery_date"],
                "impressions": lr["impressions"],
                "clicks": lr["clicks"],
                "historical_past_spend_usd": lr["spend_usd"],
                "primary_calc": lr["primary_calc"],
                "secondary_calc": lr["secondary_calc"],
                "ad_limits": lr["ad_limits"],
                "latest_outcome_report": lr["latest_outcome_report"],
                "latest_secondary_report": lr["latest_secondary_report"],
                "funnel_reports": [
                    {"report_id": f["report_id"], "event": f["event"], "count": f["count"], "reported_on": f["reported_on"]}
                    for f in lr["funnel_reports"]
                ],
            }
            if len(lr["all_outcome_reports"]) > 1:
                row["all_outcome_reports"] = lr["all_outcome_reports"]
            if len(lr["all_secondary_reports"]) > 1:
                row["all_secondary_reports"] = lr["all_secondary_reports"]
            compact_rows.append(row)

        return {
            "request": ledger["request"],
            "campaign_brief": brief["brief_markdown"],
            "scopes": scopes_lim["scopes"],
            "ad_limits": scopes_lim["ad_limits"],
            "scope_allocation_summary": perf.get("scope_allocation_summary", []),
            "performance_ledger": compact_rows,
            "ab_tests": ab_vid.get("ab_tests", []),
            "video_segment_metrics": ab_vid.get("video_segment_metrics", []),
            "creatives": creatives.get("ads", []),
            "peer_performance": creatives.get("peer_performance", {}),
        }

    def _run_critic_and_repair(
        self,
        req: MarketingRequest,
        ledger: dict[str, Any],
        plan: dict[str, Any],
        evidence_bundle: dict[str, Any] | None = None,
        save_trace: bool = True,
        trace_events: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        trace_events = trace_events or []
        critic_history: list[dict[str, Any]] = []
        critic_res = verify_case_plan(req, ledger, plan) if plan else CriticResult(False, ["Failed to produce JSON plan"], [])
        critic_history.append(
            {"attempt": 0, "passed": critic_res.passed, "errors": critic_res.errors, "warnings": critic_res.warnings}
        )

        models = self._candidate_models()
        for retry in range(self.settings.max_critic_retries):
            if critic_res.passed:
                break
            bundle = evidence_bundle or self._compact_evidence_bundle(req, ledger, trace_events)
            repair_prompt = (
                f"Evidence bundle for `{req.case_id}`:\n{json.dumps(bundle, ensure_ascii=False)}\n\n"
                f"Previous draft plan:\n{json.dumps(plan, ensure_ascii=False)}\n\n"
                "The Neuro-Symbolic Auditor detected constraint/schema errors:\n"
                + "\n".join(f"- {e}" for e in critic_res.errors)
                + "\n\nFix ALL listed errors strictly from the evidence bundle and output ONLY a single JSON object "
                "with keys: allocations_json, unallocated_budget_usd, decision_metrics_json, "
                "creative_recommendations_json, comparisons_json, evidence_refs_json, rationale."
            )
            repair_models = (
                ["gemini-4-hydrogen", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
                if retry == self.settings.max_critic_retries - 1
                else models
            )
            used_model, response = call_with_model_fallback(
                repair_models,
                lambda m: self.client.models.generate_content(
                    model=m,
                    contents=repair_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.05,
                        response_mime_type="application/json",
                    ),
                ),
                pace_seconds=0.8,
            )
            self.usage_tracker.record_response(
                stage="agent_repair",
                case_id=req.case_id,
                model=used_model,
                response=response,
            )
            try:
                plan = _extract_json_object(response.text or "")
            except Exception as exc:
                critic_res = CriticResult(False, [f"Repair JSON parse error: {exc}"], [])
                critic_history.append({"attempt": retry + 1, "passed": False, "errors": critic_res.errors, "warnings": []})
                continue
            critic_res = verify_case_plan(req, ledger, plan)
            critic_history.append(
                {"attempt": retry + 1, "passed": critic_res.passed, "errors": critic_res.errors, "warnings": critic_res.warnings}
            )

        plan = normalize_plan_schema(plan)
        csv_row = format_csv_row(req, plan)
        trace_obj = {
            "case_id": req.case_id,
            "campaign_id": req.campaign_id,
            "request": ledger["request"],
            "tool_calls": trace_events,
            "critic_history": critic_history,
            "final_critic_passed": critic_res.passed,
            "plan": plan,
            "csv_row": csv_row,
        }
        if save_trace:
            TRACE_DIR.mkdir(parents=True, exist_ok=True)
            (TRACE_DIR / f"{req.case_id}.json").write_text(
                json.dumps(trace_obj, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return trace_obj

    def solve_batch(self, reqs: list[MarketingRequest], save_trace: bool = True, interactive_tools: bool = False) -> list[dict[str, Any]]:
        """Retrieve tool-grounded evidence per case, reason over a compact batch with Gemini, then verify/repair each case."""
        if interactive_tools and len(reqs) == 1:
            return [self.solve_case(reqs[0], save_trace=save_trace)]

        bundles = []
        ledgers = {}
        traces = {}
        for r in reqs:
            led = self.store.build_case_ledger(r)
            tr: list[dict[str, Any]] = []
            ledgers[r.case_id] = led
            traces[r.case_id] = tr
            bundles.append(self._compact_evidence_bundle(r, led, tr))

        batch_prompt = (
            f"Solve all {len(reqs)} marketing requests below independently, strictly respecting each case's own `as_of`, "
            "`budget_usd`, `objective`, `secondary_metric`, scopes, and `ad_limits`.\n\n"
            f"CASES:\n{json.dumps(bundles, ensure_ascii=False)}\n\n"
            "Return ONLY a JSON object of the form:\n"
            '{"plans": [{"case_id": "...", "allocations_json": [...], "unallocated_budget_usd": ..., '
            '"decision_metrics_json": [...], "creative_recommendations_json": [...], '
            '"comparisons_json": [...], "evidence_refs_json": [...], "rationale": "..."}]}'
        )
        models = self._candidate_models()
        used_model, response = call_with_model_fallback(
            models,
            lambda m: self.client.models.generate_content(
                model=m,
                contents=batch_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            ),
            pace_seconds=1.2,
        )
        self.usage_tracker.record_response(
            stage="agent",
            case_id=",".join(r.case_id for r in reqs),
            model=used_model,
            response=response,
        )

        plans_by_id: dict[str, dict[str, Any]] = {}
        try:
            raw_txt = (response.text or "").strip()
            if raw_txt.startswith("["):
                items = json.loads(raw_txt)
            else:
                parsed = _extract_json_object(raw_txt)
                items = parsed.get("plans", []) if isinstance(parsed, dict) else []
            for p in items:
                if isinstance(p, dict) and p.get("case_id"):
                    plans_by_id[str(p["case_id"])] = p
        except Exception:
            plans_by_id = {}

        results: list[dict[str, Any]] = []
        for r, bundle in zip(reqs, bundles):
            plan = plans_by_id.get(r.case_id)
            if plan is None:
                # Fallback to single-case tool-calling solve if missing from batch output
                results.append(self.solve_case(r, save_trace=save_trace))
            else:
                results.append(
                    self._run_critic_and_repair(
                        req=r,
                        ledger=ledgers[r.case_id],
                        plan=plan,
                        evidence_bundle=bundle,
                        save_trace=save_trace,
                        trace_events=traces[r.case_id],
                    )
                )
        return results

    def solve_case(self, req: MarketingRequest, save_trace: bool = True) -> dict[str, Any]:
        """Run interactive tool-calling Gemini agent + critic verification & self-healing for one request."""
        ledger = self.store.build_case_ledger(req)
        trace_events: list[dict[str, Any]] = []
        tools = self._build_case_tools(req, ledger, trace_events)
        tool_map = {fn.__name__: fn for fn in tools}

        user_prompt = (
            f"Solve marketing request `{req.case_id}` for `{req.campaign_id}`.\n\n"
            f"- **Question**: {req.question}\n"
            f"- **Evidence Cutoff (`as_of`)**: {req.as_of}\n"
            f"- **Decision Deadline**: {req.decision_deadline}\n"
            f"- **Budget (USD)**: {req.budget_usd}\n"
            f"- **Objective**: {req.objective}\n"
            f"- **Qualifying Success Event**: {req.success_event}\n"
            f"- **Outcome Value (USD)**: {req.outcome_value_usd}\n"
            f"- **Incentive Cost (USD)**: {req.incentive_cost_usd}\n"
            f"- **Secondary Metric**: {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%\n\n"
            "Use your tools to retrieve the brief, scopes/limits, performance ledger, A/B tests/video segments, "
            "and creatives/peers as needed, then output ONLY a single JSON object with keys: "
            "allocations_json, unallocated_budget_usd, decision_metrics_json, creative_recommendations_json, "
            "comparisons_json, evidence_refs_json, rationale."
        )

        contents: list[Any] = [user_prompt]
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.1,
            tools=tools,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        models = self._candidate_models()

        plan: dict[str, Any] = {}
        for _step in range(8):
            used_model, response = call_with_model_fallback(
                models,
                lambda m: self.client.models.generate_content(
                    model=m,
                    contents=contents,
                    config=config,
                ),
                pace_seconds=0.8,
            )
            self.usage_tracker.record_response(
                stage="agent",
                case_id=req.case_id,
                model=used_model,
                response=response,
            )

            cand = response.candidates[0]
            contents.append(cand.content)
            fn_calls = [p.function_call for p in cand.content.parts if getattr(p, "function_call", None)]

            if fn_calls:
                fn_responses = []
                for fc in fn_calls:
                    fn = tool_map.get(fc.name)
                    args = dict(fc.args) if fc.args else {}
                    if fn:
                        sig_params = inspect.signature(fn).parameters
                        filtered = {k: v for k, v in args.items() if k in sig_params}
                        result = fn(**filtered)
                    else:
                        result = {"error": f"Unknown tool: {fc.name}"}
                    fn_responses.append(
                        types.Part.from_function_response(name=fc.name, response={"result": result})
                    )
                contents.append(types.Content(role="user", parts=fn_responses))
                continue

            raw_text = response.text or ""
            try:
                plan = _extract_json_object(raw_text)
                break
            except Exception as exc:
                trace_events.append({"critic": "json_parse_error", "error": str(exc)})
                contents.append(
                    f"Your output was not valid JSON ({exc}). Return ONLY the raw JSON object with the 7 required keys."
                )

        return self._run_critic_and_repair(
            req=req,
            ledger=ledger,
            plan=plan,
            evidence_bundle=None,
            save_trace=save_trace,
            trace_events=trace_events,
        )
