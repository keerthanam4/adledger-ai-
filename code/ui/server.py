"""FastAPI backend for AdLedger Studio: Portfolio Analytics, Live Agent Runner, What-If Simulator, Live VLM Creative Analyzer, and AI Copilot."""

from __future__ import annotations

import base64
import csv
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from google import genai
from google.genai import types

from adledger.agent import AdLedgerAgent
from adledger.config import ARTIFACTS_DIR, DATASET_DIR, EVAL_DIR, MEDIA_DIR, OUTPUT_CSV_PATH, REPO_ROOT, Settings, TRACE_DIR
from adledger.data_store import DatasetStore, MarketingRequest, load_requests, load_sample_outputs
from adledger.evaluator import evaluate_single_case
from adledger.gemini_retry import call_with_model_fallback
from adledger.usage_tracker import UsageTracker
from adledger.vlm_indexer import load_creative_index

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="AdLedger Studio", version="3.0.0")
app.mount("/media", StaticFiles(directory=str(MEDIA_DIR)), name="media")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_store = DatasetStore()


class SimulationInput(BaseModel):
    budget_usd: float
    secondary_limit_pct: float
    excluded_scopes: list[str] = []
    excluded_ads: list[str] = []


class CopilotInput(BaseModel):
    question: str
    dataset_mode: str = "scored"


class LiveCaseInput(BaseModel):
    campaign_id: str
    question: str
    as_of: str = "2026-12-01"
    decision_deadline: str = "2026-12-05"
    budget_usd: float = 180.0
    objective: str = "cost_per_outcome"
    success_event: str = ""
    secondary_metric: str = ""
    secondary_operator: str = "<="
    secondary_limit_pct: float = 10.0


class LiveCreativeInput(BaseModel):
    filename: str
    mime_type: str
    data_base64: str
    campaign_goal: str = "Maximize qualifying conversions while protecting retention/quality guardrail"


class BatchCsvInput(BaseModel):
    csv_text: str


def _load_csv_map(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def _parse_csv_plan(row: dict[str, str]) -> dict[str, Any]:
    return {
        "allocations_json": json.loads(row["allocations_json"] or "[]"),
        "unallocated_budget_usd": float(row["unallocated_budget_usd"] or 0),
        "decision_metrics_json": json.loads(row["decision_metrics_json"] or "[]"),
        "creative_recommendations_json": json.loads(row["creative_recommendations_json"] or "[]"),
        "comparisons_json": json.loads(row["comparisons_json"] or "[]"),
        "evidence_refs_json": json.loads(row["evidence_refs_json"] or "[]"),
        "rationale": row.get("rationale", ""),
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


def _brand_category(brand: str) -> str:
    b = brand.lower()
    if any(k in b for k in ("amazon", "target", "ikea", "best buy", "flipkart", "meesho", "barnes", "dailyobjects")):
        return "Retail & Shopping"
    if any(k in b for k in ("starbucks", "dunkin", "cadbury", "lindt", "hershey", "amul", "chagee", "gong cha", "red bull")):
        return "Food & Beverage"
    if any(k in b for k in ("apple", "google", "samsung", "bose", "jbl", "soundcore", "nike", "puma", "new balance", "renault", "ford")):
        return "Devices, Fashion & Auto"
    return "Software, Apps & Fintech"


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    """Live reliability & integrity self-check for the UI and submission diagnostics."""
    from prepare_submission import validate_output_csv
    csv_issues = validate_output_csv()
    creative_index = load_creative_index()
    trace_count = len(list(TRACE_DIR.glob("*.json"))) if TRACE_DIR.exists() else 0
    settings = Settings.from_env()
    return {
        "status": "healthy" if not csv_issues else "warning",
        "gemini_configured": bool(settings.gemini_api_key),
        "vlm_indexed_assets": len(creative_index),
        "cached_traces": trace_count,
        "output_csv_valid": len(csv_issues) == 0,
        "output_csv_issues": csv_issues,
        "code_zip_ready": (REPO_ROOT / "code.zip").exists(),
        "chat_transcript_zip_ready": (REPO_ROOT / "chat_transcript.zip").exists(),
    }


@app.get("/api/storefront")
def get_storefront(dataset_mode: str = "scored") -> dict[str, Any]:
    """Consumer-friendly brand & campaign storefront feed with hero media and plain-English highlights."""
    ov = get_overview(dataset_mode=dataset_mode)
    creative_index = load_creative_index()
    with sqlite3.connect(f"file:{DATASET_DIR / 'ads.sqlite'}?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        ads_rows = [dict(r) for r in con.execute("SELECT * FROM ads ORDER BY campaign_id, ad_source, ad_id").fetchall()]

    ads_by_camp: dict[str, list[dict[str, Any]]] = {}
    for a in ads_rows:
        ads_by_camp.setdefault(a["campaign_id"], []).append(a)

    req_file = DATASET_DIR / ("sample_marketing_requests.csv" if dataset_mode == "sample" else "marketing_requests.csv")
    reqs_by_camp: dict[str, list[MarketingRequest]] = {}
    for r in load_requests(req_file):
        reqs_by_camp.setdefault(r.campaign_id, []).append(r)

    out_file = (ARTIFACTS_DIR / "sample_run_output.csv") if dataset_mode == "sample" else OUTPUT_CSV_PATH
    out_map = _load_csv_map(out_file)

    brands = []
    for c in ov["by_campaign"]:
        cid = c["campaign_id"]
        c_ads = ads_by_camp.get(cid, [])
        # Prefer campaign image, then campaign video, then peer media
        hero = (
            next((a for a in c_ads if a["ad_source"] == "campaign" and a["media_path"].endswith(".jpg")), None)
            or next((a for a in c_ads if a["ad_source"] == "campaign" and a["media_path"].endswith(".mp4")), None)
            or next((a for a in c_ads if a["media_path"]), None)
        )
        hero_url = f"/{hero['media_path']}" if hero and hero.get("media_path") else ""
        hero_is_video = bool(hero and hero.get("media_path", "").endswith(".mp4"))
        hero_copy = hero.get("ad_copy", "") if hero else ""

        camp_reqs = reqs_by_camp.get(cid, [])
        first_req = camp_reqs[0] if camp_reqs else None
        sample_plan = _parse_csv_plan(out_map[first_req.case_id]) if first_req and first_req.case_id in out_map else None

        brief = _store.get_brief(cid)
        brief_lines = [ln.strip() for ln in brief["content"].splitlines() if ln.strip() and not ln.startswith("#") and "Campaign ID" not in ln]
        tagline = next((ln for ln in brief_lines if not ln.startswith("-") and not ln.startswith("*")), c["title"])

        brands.append({
            "campaign_id": cid,
            "brand": c["brand"],
            "title": c["title"],
            "category": _brand_category(c["brand"]),
            "tagline": tagline[:140],
            "hero_url": hero_url,
            "hero_is_video": hero_is_video,
            "hero_copy": hero_copy[:110],
            "cases_count": c["cases"],
            "passed_count": c["passed"],
            "budget_usd": round(c["budget_usd"], 2),
            "allocated_usd": round(c["allocated_usd"], 2),
            "ads_count": len([a for a in c_ads if a["ad_source"] == "campaign"]),
            "default_case_id": first_req.case_id if first_req else None,
            "default_rationale": sample_plan["rationale"] if sample_plan else "",
            "vlm_summary": (creative_index.get(hero["media_path"], {}).get("summary", "") if hero else ""),
            "ab_cases": c.get("ab_cases", 0),
            "creative_cases": c.get("creative_cases", 0),
        })

    # Build Top Featured Picks (brands with image/video + high funded ratio)
    top_picks = [
        {
            "campaign_id": b["campaign_id"],
            "brand": b["brand"],
            "category": b["category"],
            "hero_url": b["hero_url"],
            "hero_is_video": b["hero_is_video"],
            "funded_pct": round((b["allocated_usd"] / b["budget_usd"]) * 100) if b["budget_usd"] else 0,
            "allocated_usd": b["allocated_usd"],
            "default_case_id": b["default_case_id"],
            "highlight": b["default_rationale"][:90],
        }
        for b in brands
        if b["hero_url"] and b["allocated_usd"] > 0
    ]
    top_picks.sort(key=lambda x: (-x["funded_pct"], -x["allocated_usd"]))

    return {
        "total_brands": len(brands),
        "total_cases": ov["total_requests"],
        "passed_cases": ov["counts"]["PASS"],
        "total_allocated_usd": ov["total_allocated_usd"],
        "total_budget_usd": ov["total_budget_usd"],
        "top_picks": top_picks[:8],
        "brands": brands,
    }


@app.get("/api/overview")
def get_overview(dataset_mode: str = "scored") -> dict[str, Any]:
    req_file = DATASET_DIR / ("sample_marketing_requests.csv" if dataset_mode == "sample" else "marketing_requests.csv")
    requests = load_requests(req_file)
    out_file = (ARTIFACTS_DIR / "sample_run_output.csv") if dataset_mode == "sample" else OUTPUT_CSV_PATH
    out_map = _load_csv_map(out_file)
    sample_gold = load_sample_outputs() if dataset_mode == "sample" else {}
    creative_index = load_creative_index()

    usage = UsageTracker()
    usage.load_existing()
    usage_summary = usage.summarize(num_requests=max(1, len(out_map) or len(requests)))

    items = []
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "PENDING": 0}
    pillar_counts = {"evidence": 0, "reasoning": 0, "decision": 0}
    by_objective: dict[str, dict[str, Any]] = {}
    by_campaign: dict[str, dict[str, Any]] = {}
    total_budget = 0.0
    total_allocated = 0.0
    self_healed_count = 0

    for req in requests:
        total_budget += req.budget_usd
        trace_path = TRACE_DIR / f"{req.case_id}.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None
        out_row = out_map.get(req.case_id)

        verdict = "PENDING"
        has_ab = False
        has_cre = False
        retries = 0
        alloc_usd = 0.0
        gold_match = None

        if out_row:
            plan = _parse_csv_plan(out_row)
            ev = evaluate_single_case(req=req, store=_store, plan=plan, trace=trace)
            verdict = ev["verdict"]
            if ev["evidence_ok"]:
                pillar_counts["evidence"] += 1
            if ev["reasoning_ok"]:
                pillar_counts["reasoning"] += 1
            if ev["decision_ok"]:
                pillar_counts["decision"] += 1
            has_ab = len(plan["comparisons_json"]) > 0
            has_cre = len(plan["creative_recommendations_json"]) > 0
            retries = ev["critic_retries"]
            if retries > 0 and verdict == "PASS":
                self_healed_count += 1
            alloc_usd = sum(float(a.get("allocation_usd", 0)) for a in plan["allocations_json"])
            total_allocated += alloc_usd
            if req.case_id in sample_gold:
                exp = json.loads(sample_gold[req.case_id]["allocations_json"])
                exp_pairs = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in exp}
                got_pairs = {(a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id")) for a in plan["allocations_json"]}
                gold_match = exp_pairs == got_pairs

        counts[verdict] = counts.get(verdict, 0) + 1

        obj_stat = by_objective.setdefault(req.objective, {"objective": req.objective, "count": 0, "budget_usd": 0.0, "allocated_usd": 0.0, "passed": 0})
        obj_stat["count"] += 1
        obj_stat["budget_usd"] += req.budget_usd
        obj_stat["allocated_usd"] += alloc_usd
        if verdict == "PASS":
            obj_stat["passed"] += 1

        brief = _store.get_brief(req.campaign_id)
        brand_title = (brief["content"].splitlines()[0].lstrip("# ").strip() if brief["content"] else req.campaign_id)
        camp_stat = by_campaign.setdefault(
            req.campaign_id,
            {
                "campaign_id": req.campaign_id,
                "title": brand_title,
                "brand": brand_title.split("·")[0].strip() if "·" in brand_title else req.campaign_id,
                "cases": 0,
                "passed": 0,
                "budget_usd": 0.0,
                "allocated_usd": 0.0,
                "ab_cases": 0,
                "creative_cases": 0,
                "sample_success_event": req.success_event,
                "sample_secondary_metric": req.secondary_metric,
            },
        )
        camp_stat["cases"] += 1
        camp_stat["budget_usd"] += req.budget_usd
        camp_stat["allocated_usd"] += alloc_usd
        if verdict == "PASS":
            camp_stat["passed"] += 1
        if has_ab:
            camp_stat["ab_cases"] += 1
        if has_cre:
            camp_stat["creative_cases"] += 1

        items.append({
            "case_id": req.case_id,
            "campaign_id": req.campaign_id,
            "brand": camp_stat["brand"],
            "objective": req.objective,
            "budget_usd": req.budget_usd,
            "allocated_usd": round(alloc_usd, 2),
            "as_of": req.as_of,
            "verdict": verdict,
            "has_ab": has_ab,
            "has_cre": has_cre,
            "retries": retries,
            "gold_match": gold_match,
            "question_preview": req.question[:130],
        })

    deliverables = {
        "output_csv": {"exists": OUTPUT_CSV_PATH.exists(), "size_kb": round(OUTPUT_CSV_PATH.stat().st_size / 1024, 1) if OUTPUT_CSV_PATH.exists() else 0},
        "evaluation_md": {"exists": (EVAL_DIR / "evaluation.md").exists(), "size_kb": round((EVAL_DIR / "evaluation.md").stat().st_size / 1024, 1) if (EVAL_DIR / "evaluation.md").exists() else 0},
        "usage_report_md": {"exists": (EVAL_DIR / "usage_report.md").exists(), "size_kb": round((EVAL_DIR / "usage_report.md").stat().st_size / 1024, 1) if (EVAL_DIR / "usage_report.md").exists() else 0},
        "code_zip": {"exists": (REPO_ROOT / "code.zip").exists(), "size_kb": round((REPO_ROOT / "code.zip").stat().st_size / 1024, 1) if (REPO_ROOT / "code.zip").exists() else 0},
        "chat_transcript_zip": {"exists": (REPO_ROOT / "chat_transcript.zip").exists(), "size_kb": round((REPO_ROOT / "chat_transcript.zip").stat().st_size / 1024, 1) if (REPO_ROOT / "chat_transcript.zip").exists() else 0},
    }

    return {
        "dataset_mode": dataset_mode,
        "total_requests": len(requests),
        "completed_requests": len(out_map),
        "counts": counts,
        "pillar_counts": pillar_counts,
        "self_healed_count": self_healed_count,
        "total_budget_usd": round(total_budget, 2),
        "total_allocated_usd": round(total_allocated, 2),
        "vlm_indexed_count": len(creative_index),
        "usage": usage_summary,
        "by_objective": list(by_objective.values()),
        "by_campaign": sorted(by_campaign.values(), key=lambda c: c["campaign_id"]),
        "deliverables": deliverables,
        "cases": items,
    }


@app.get("/api/insights")
def get_agency_insights(dataset_mode: str = "scored") -> dict[str, Any]:
    """Return A/B test pipeline, self-healing critic showcase, and unallocated capital opportunities."""
    req_file = DATASET_DIR / ("sample_marketing_requests.csv" if dataset_mode == "sample" else "marketing_requests.csv")
    requests = {r.case_id: r for r in load_requests(req_file)}
    out_file = (ARTIFACTS_DIR / "sample_run_output.csv") if dataset_mode == "sample" else OUTPUT_CSV_PATH
    out_map = _load_csv_map(out_file)

    ab_pipeline = []
    self_healed_showcase = []
    unalloc_opportunities = []

    for cid, row in out_map.items():
        req = requests.get(cid)
        if not req:
            continue
        plan = _parse_csv_plan(row)
        unalloc = plan["unallocated_budget_usd"]
        if unalloc >= 20:
            unalloc_opportunities.append({
                "case_id": cid,
                "campaign_id": req.campaign_id,
                "budget_usd": req.budget_usd,
                "unallocated_usd": unalloc,
                "objective": req.objective,
                "rationale": plan["rationale"],
            })
        for comp in plan["comparisons_json"]:
            if isinstance(comp, dict):
                ab_pipeline.append({
                    "case_id": cid,
                    "campaign_id": req.campaign_id,
                    "status": comp.get("status"),
                    "comparison_id": comp.get("comparison_id"),
                    "arms": comp.get("arms", []),
                    "varied": comp.get("varied", []),
                    "summary": comp.get("finding") or comp.get("decision_rule") or "",
                    "estimated_cost_usd": comp.get("estimated_cost_usd"),
                    "fits_budget": comp.get("fits_budget"),
                    "fits_deadline": comp.get("fits_deadline"),
                })

        trace_path = TRACE_DIR / f"{cid}.json"
        if trace_path.exists():
            tr = json.loads(trace_path.read_text(encoding="utf-8"))
            ch = tr.get("critic_history", [])
            if len(ch) > 1 and tr.get("final_critic_passed"):
                self_healed_showcase.append({
                    "case_id": cid,
                    "campaign_id": req.campaign_id,
                    "initial_errors": ch[0].get("errors", []),
                    "retries": len(ch) - 1,
                    "final_status": "PASS",
                    "rationale": plan["rationale"],
                })

    unalloc_opportunities.sort(key=lambda x: -x["unallocated_usd"])
    return {
        "ab_pipeline": ab_pipeline,
        "self_healed": self_healed_showcase,
        "unalloc_opportunities": unalloc_opportunities[:30],
    }


@app.get("/api/creatives")
def get_creative_gallery() -> dict[str, Any]:
    creative_index = load_creative_index()
    with sqlite3.connect(f"file:{DATASET_DIR / 'ads.sqlite'}?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute("SELECT * FROM ads ORDER BY campaign_id, ad_source, ad_id").fetchall()]
    for r in rows:
        mp = r.get("media_path", "")
        r["media_url"] = f"/{mp}" if mp else ""
        r["vlm_profile"] = creative_index.get(mp)
    return {"total": len(rows), "indexed": len(creative_index), "creatives": rows}


@app.post("/api/analyze_creative")
def analyze_uploaded_creative(body: LiveCreativeInput) -> dict[str, Any]:
    """Real-world tool: Upload any .jpg/.png/.mp4 creative and get instant Gemini VLM hook + A/B critique."""
    settings = Settings.from_env()
    if not settings.gemini_api_key:
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not configured.")
    raw_b64 = body.data_base64.split(",", 1)[-1]
    raw_bytes = base64.b64decode(raw_b64)
    if len(raw_bytes) > 18 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 18 MB inline upload limit.")

    prompt = (
        f"You are an agency Creative Director auditing `{body.filename}` for goal: {body.campaign_goal}.\n"
        "Provide a structured JSON report with keys:\n"
        "- `summary`: concise description of the ad\n"
        "- `opening_hook_0_3s`: what happens in the first 3 seconds (or focal point for image)\n"
        "- `on_screen_text`: list of exact visible text overlays\n"
        "- `cta_assessment`: strength and clarity of the call-to-action\n"
        "- `video_timeline`: list of {timestamp_range, scene_description} (empty [] for images)\n"
        "- `ab_test_ideas`: list of 3 concrete A/B edits (what to vary, what to hold fixed, expected impact)"
    )
    client = genai.Client(api_key=settings.gemini_api_key)
    models = [settings.vlm_model, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-4-hydrogen"]
    try:
        used_model, resp = call_with_model_fallback(
            models,
            lambda m: client.models.generate_content(
                model=m,
                contents=[types.Part.from_bytes(data=raw_bytes, mime_type=body.mime_type), prompt],
                config=types.GenerateContentConfig(temperature=0.2, response_mime_type="application/json"),
            ),
            pace_seconds=0.3,
        )
        return {"model": used_model, "filename": body.filename, "analysis": json.loads(resp.text)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Gemini VLM temporarily unavailable ({exc}). Please retry in a few seconds.")


@app.post("/api/run_live_case")
def run_live_case(body: LiveCaseInput) -> dict[str, Any]:
    """Live Agency Sandbox: Run the full tool-calling AdLedgerAgent + Critic on any custom budget request."""
    settings = Settings.from_env()
    if not settings.gemini_api_key:
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not configured.")

    # Infer representative case_id scopes from existing dataset for that campaign so the agent has real SQLite deliveries to reason over
    reqs = load_requests(DATASET_DIR / "marketing_requests.csv")
    camp_reqs = [r for r in reqs if r.campaign_id == body.campaign_id]
    if not camp_reqs:
        raise HTTPException(status_code=404, detail=f"No baseline deliveries found for {body.campaign_id}")
    template = camp_reqs[-1]

    live_req = MarketingRequest(
        case_id=template.case_id,
        campaign_id=body.campaign_id,
        question=body.question,
        as_of=body.as_of or template.as_of,
        decision_deadline=body.decision_deadline or template.decision_deadline,
        budget_usd=body.budget_usd,
        objective=body.objective or template.objective,
        success_event=body.success_event or template.success_event,
        outcome_value_usd=template.outcome_value_usd,
        incentive_cost_usd=template.incentive_cost_usd,
        secondary_metric=body.secondary_metric or template.secondary_metric,
        secondary_operator=body.secondary_operator or template.secondary_operator,
        secondary_limit_pct=body.secondary_limit_pct,
    )
    try:
        usage = UsageTracker()
        agent = AdLedgerAgent(store=_store, settings=settings, usage_tracker=usage)
        trace_obj = agent.solve_case(live_req, save_trace=False)
        ev = evaluate_single_case(req=live_req, store=_store, plan=trace_obj["plan"], trace=trace_obj)
        return {
            "request": trace_obj["request"],
            "plan": trace_obj["plan"],
            "tool_calls": trace_obj["tool_calls"],
            "critic_history": trace_obj["critic_history"],
            "evaluation": ev,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Live Gemini run hit a transient limit ({exc}). Please retry shortly.")


@app.post("/api/batch_csv")
def run_custom_batch_csv(body: BatchCsvInput) -> dict[str, Any]:
    """Upload any marketing_requests CSV text, run AdLedger live, and return downloadable output CSV."""
    import io
    settings = Settings.from_env()
    if not settings.gemini_api_key:
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not configured.")
    reader = csv.DictReader(io.StringIO(body.csv_text.strip()))
    reqs: list[MarketingRequest] = []
    for r in reader:
        reqs.append(
            MarketingRequest(
                case_id=r["case_id"].strip(),
                campaign_id=r["campaign_id"].strip(),
                question=r["question"].strip(),
                as_of=r["as_of"].strip(),
                decision_deadline=r["decision_deadline"].strip(),
                budget_usd=float(r["budget_usd"]),
                objective=r["objective"].strip(),
                success_event=r["success_event"].strip(),
                outcome_value_usd=float(r["outcome_value_usd"]) if r.get("outcome_value_usd", "").strip() else None,
                incentive_cost_usd=float(r["incentive_cost_usd"]) if r.get("incentive_cost_usd", "").strip() else None,
                secondary_metric=r["secondary_metric"].strip(),
                secondary_operator=r["secondary_operator"].strip(),
                secondary_limit_pct=float(r["secondary_limit_pct"]),
            )
        )
    if not reqs:
        raise HTTPException(status_code=400, detail="No rows parsed from CSV.")
    if len(reqs) > 15:
        raise HTTPException(status_code=400, detail="Browser batch upload supports up to 15 rows per live run (use CLI for 500+).")

    usage = UsageTracker()
    agent = AdLedgerAgent(store=_store, settings=settings, usage_tracker=usage)
    results = agent.solve_batch(reqs, save_trace=False)
    from adledger.agent import format_csv_row
    from main import CSV_COLUMNS
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for req_obj, res in zip(reqs, results):
        writer.writerow(format_csv_row(req_obj, res["plan"]))
    return {"processed": len(results), "output_csv": buf.getvalue(), "results": [{"case_id": r["case_id"], "passed": r["final_critic_passed"], "rationale": r["plan"].get("rationale", "")} for r in results]}


@app.get("/api/case/{case_id}")
def get_case_detail(case_id: str, dataset_mode: str = "scored") -> dict[str, Any]:
    req_file = DATASET_DIR / ("sample_marketing_requests.csv" if dataset_mode == "sample" else "marketing_requests.csv")
    reqs = {r.case_id: r for r in load_requests(req_file)}
    if case_id not in reqs:
        other_file = DATASET_DIR / ("marketing_requests.csv" if dataset_mode == "sample" else "sample_marketing_requests.csv")
        reqs = {r.case_id: r for r in load_requests(other_file)}
    if case_id not in reqs:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")

    req = reqs[case_id]
    ledger = _store.build_case_ledger(req)
    brief = _store.get_brief(req.campaign_id)
    creative_index = load_creative_index()
    peer_data = _store.get_peer_deliveries_for_campaign(req.campaign_id, req.as_of)

    ads_enriched = []
    for a in ledger["ads"]:
        item = dict(a)
        mp = a.get("media_path", "")
        item["media_url"] = f"/{mp}" if mp else ""
        item["vlm_profile"] = creative_index.get(mp)
        ads_enriched.append(item)

    out_file = (ARTIFACTS_DIR / "sample_run_output.csv") if dataset_mode == "sample" else OUTPUT_CSV_PATH
    out_map = _load_csv_map(out_file)
    trace_path = TRACE_DIR / f"{case_id}.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None

    plan = _parse_csv_plan(out_map[case_id]) if case_id in out_map else (trace.get("plan") if trace else None)
    evaluation = evaluate_single_case(req=req, store=_store, plan=plan, trace=trace) if plan else None

    sample_gold = None
    if dataset_mode == "sample":
        gold_map = load_sample_outputs()
        if case_id in gold_map:
            sample_gold = _parse_csv_plan(gold_map[case_id])

    return {
        "request": ledger["request"],
        "brief": brief,
        "scopes": ledger["scopes"],
        "ad_limits": ledger["ad_limits"],
        "ledger_rows": ledger["ledger_rows"],
        "scope_allocation_summary": ledger.get("scope_allocation_summary", []),
        "ab_tests": ledger["ab_tests"],
        "video_segment_metrics": ledger["video_segment_metrics"],
        "ads": ads_enriched,
        "peer_data": peer_data,
        "plan": plan,
        "evaluation": evaluation,
        "trace": trace,
        "sample_gold": sample_gold,
    }


@app.post("/api/simulate/{case_id}")
def simulate_what_if(case_id: str, sim: SimulationInput, dataset_mode: str = "scored") -> dict[str, Any]:
    req_file = DATASET_DIR / ("sample_marketing_requests.csv" if dataset_mode == "sample" else "marketing_requests.csv")
    reqs = {r.case_id: r for r in load_requests(req_file)}
    if case_id not in reqs:
        other_file = DATASET_DIR / ("marketing_requests.csv" if dataset_mode == "sample" else "sample_marketing_requests.csv")
        reqs = {r.case_id: r for r in load_requests(other_file)}
    if case_id not in reqs:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")

    orig = reqs[case_id]
    mod_req = MarketingRequest(
        case_id=orig.case_id,
        campaign_id=orig.campaign_id,
        question=orig.question,
        as_of=orig.as_of,
        decision_deadline=orig.decision_deadline,
        budget_usd=max(0.0, sim.budget_usd),
        objective=orig.objective,
        success_event=orig.success_event,
        outcome_value_usd=orig.outcome_value_usd,
        incentive_cost_usd=orig.incentive_cost_usd,
        secondary_metric=orig.secondary_metric,
        secondary_operator=orig.secondary_operator,
        secondary_limit_pct=sim.secondary_limit_pct,
    )
    ledger = _store.build_case_ledger(mod_req)
    excluded_scopes = set(sim.excluded_scopes)
    excluded_ads = set(sim.excluded_ads)

    remaining = max(0.0, sim.budget_usd)
    allocations = []
    projected_outcomes = 0.0

    for sc_sum in ledger.get("scope_allocation_summary", []):
        sid = sc_sum["scope_id"]
        if sid in excluded_scopes or remaining <= 0:
            continue
        scope_rem = float(sc_sum["scope_max_spend_usd"]) if sc_sum["scope_max_spend_usd"] is not None else remaining
        for cand in sc_sum["ranked_compliant_ads"]:
            aid = cand["ad_id"]
            if aid in excluded_ads or scope_rem <= 0 or remaining <= 0:
                continue
            eff_cap = cand["effective_max_allocation_usd"]
            ad_cap = float(eff_cap) if eff_cap is not None else scope_rem
            amt = round(min(remaining, scope_rem, ad_cap), 2)
            if amt <= 0:
                continue
            if mod_req.objective == "net_value" and cand.get("net_value_per_dollar") is not None and cand["net_value_per_dollar"] <= 0:
                continue
            allocations.append({
                "ad_variant_id": aid,
                "scope_id": sid,
                "location": sc_sum["location"],
                "allocation_usd": amt,
                "primary_value": cand["primary_value"],
                "secondary_pct": cand["secondary_pct"],
            })
            opd = cand.get("outcomes_per_dollar") or 0.0
            projected_outcomes += amt * opd
            remaining = round(remaining - amt, 2)
            scope_rem = round(scope_rem - amt, 2)

    return {
        "budget_usd": sim.budget_usd,
        "secondary_limit_pct": sim.secondary_limit_pct,
        "allocations": allocations,
        "allocated_usd": round(sim.budget_usd - remaining, 2),
        "unallocated_budget_usd": round(remaining, 2),
        "projected_qualifying_outcomes": round(projected_outcomes, 1),
    }


@app.post("/api/copilot/{case_id}")
def ask_copilot(case_id: str, body: CopilotInput) -> dict[str, Any]:
    settings = Settings.from_env()
    if not settings.gemini_api_key:
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY not configured.")
    detail = get_case_detail(case_id, dataset_mode=body.dataset_mode)
    context_obj = {
        "request": detail["request"],
        "brief": detail["brief"]["content"][:2000],
        "scope_allocation_summary": detail["scope_allocation_summary"],
        "plan": detail["plan"],
        "ab_tests": detail["ab_tests"],
        "video_segment_metrics": detail["video_segment_metrics"],
    }
    prompt = (
        "You are the AdLedger Senior Media Strategist Copilot. Answer concisely using ONLY the cutoff-verified context below.\n\n"
        f"CASE CONTEXT:\n{json.dumps(context_obj, ensure_ascii=False)}\n\n"
        f"USER QUESTION: {body.question}"
    )
    client = genai.Client(api_key=settings.gemini_api_key)
    models = [settings.agent_model, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-4-hydrogen"]
    used_model, resp = call_with_model_fallback(
        models,
        lambda m: client.models.generate_content(
            model=m,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        ),
        pace_seconds=0.3,
    )
    return {"model": used_model, "answer": resp.text or ""}


def start_server(host: str = "127.0.0.1", port: int = 8420) -> None:
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
