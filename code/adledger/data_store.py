"""Cutoff-enforced SQLite, campaign brief, and CSV data access layer for AdLedger."""

from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import BRIEFS_DIR, DATASET_DIR


@dataclass(frozen=True)
class MarketingRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


def _to_float(val: str | None) -> float | None:
    if val is None or str(val).strip() == "":
        return None
    return float(val)


def load_requests(csv_path: Path | None = None) -> list[MarketingRequest]:
    path = csv_path or (DATASET_DIR / "marketing_requests.csv")
    rows: list[MarketingRequest] = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(
                MarketingRequest(
                    case_id=r["case_id"].strip(),
                    campaign_id=r["campaign_id"].strip(),
                    question=r["question"].strip(),
                    as_of=r["as_of"].strip(),
                    decision_deadline=r["decision_deadline"].strip(),
                    budget_usd=float(r["budget_usd"]),
                    objective=r["objective"].strip(),
                    success_event=r["success_event"].strip(),
                    outcome_value_usd=_to_float(r.get("outcome_value_usd")),
                    incentive_cost_usd=_to_float(r.get("incentive_cost_usd")),
                    secondary_metric=r["secondary_metric"].strip(),
                    secondary_operator=r["secondary_operator"].strip(),
                    secondary_limit_pct=float(r["secondary_limit_pct"]),
                )
            )
    return rows


def load_sample_outputs() -> dict[str, dict[str, str]]:
    path = DATASET_DIR / "sample_output.csv"
    with open(path, encoding="utf-8", newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


class DatasetStore:
    """Thread-safe read-only query engine over the 8 SQLite databases and 30 campaign briefs."""

    def __init__(self, dataset_dir: Path = DATASET_DIR, briefs_dir: Path = BRIEFS_DIR):
        self.dataset_dir = dataset_dir
        self.briefs_dir = briefs_dir
        self._briefs_by_campaign = self._index_briefs()
        self._db_paths = {
            "case_scopes": dataset_dir / "case_scopes.sqlite",
            "ad_limits": dataset_dir / "ad_limits.sqlite",
            "ads": dataset_dir / "ads.sqlite",
            "delivery_report": dataset_dir / "delivery_report.sqlite",
            "outcome_reports": dataset_dir / "outcome_reports.sqlite",
            "secondary_reports": dataset_dir / "secondary_reports.sqlite",
            "ab_tests": dataset_dir / "ab_tests.sqlite",
            "video_segment_metrics": dataset_dir / "video_segment_metrics.sqlite",
        }

    def _connect(self, name: str) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{self._db_paths[name]}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

    def _index_briefs(self) -> dict[str, dict[str, str]]:
        mapping: dict[str, dict[str, str]] = {}
        for p in sorted(self.briefs_dir.glob("*.md")):
            text = p.read_text(encoding="utf-8")
            m = re.search(r"`(campaign_\d+)`", text)
            if m:
                mapping[m.group(1)] = {"filename": p.name, "path": str(p), "content": text}
        return mapping

    def get_brief(self, campaign_id: str) -> dict[str, str]:
        return self._briefs_by_campaign.get(
            campaign_id, {"filename": "", "path": "", "content": f"No brief found for {campaign_id}."}
        )

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        with self._connect("case_scopes") as con:
            rows = con.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (case_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_campaign_ads(self, campaign_id: str, include_peers: bool = True) -> list[dict[str, Any]]:
        with self._connect("ads") as con:
            if include_peers:
                rows = con.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_source, ad_id", (campaign_id,)
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'campaign' ORDER BY ad_id",
                    (campaign_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_ad_limits(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        with self._connect("ad_limits") as con:
            rows = con.execute(
                f"""
                SELECT * FROM ad_limits
                WHERE scope_id IN ({placeholders})
                  AND effective_on <= ?
                  AND reported_on <= ?
                ORDER BY limit_id
                """,
                (*scope_ids, as_of, as_of),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_deliveries_for_scopes(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        with self._connect("delivery_report") as con:
            rows = con.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({placeholders})
                  AND delivery_date <= ?
                ORDER BY delivery_id
                """,
                (*scope_ids, as_of),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_outcome_reports(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("outcome_reports") as con:
            rows = con.execute(
                f"""
                SELECT * FROM outcome_reports
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY delivery_id, stage, reported_on, report_id
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_secondary_reports(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("secondary_reports") as con:
            rows = con.execute(
                f"""
                SELECT * FROM secondary_reports
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY delivery_id, reported_on, report_id
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_ab_tests(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("ab_tests") as con:
            comp_ids = [
                r["comparison_id"]
                for r in con.execute(
                    f"""
                    SELECT DISTINCT comparison_id FROM ab_tests
                    WHERE delivery_id IN ({placeholders})
                      AND reported_on <= ?
                    """,
                    (*delivery_ids, as_of),
                ).fetchall()
            ]
            if not comp_ids:
                return []
            c_ph = ",".join("?" for _ in comp_ids)
            rows = con.execute(
                f"""
                SELECT * FROM ab_tests
                WHERE comparison_id IN ({c_ph})
                  AND reported_on <= ?
                ORDER BY comparison_id, arm_id, delivery_id
                """,
                (*comp_ids, as_of),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_video_segment_metrics(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("video_segment_metrics") as con:
            rows = con.execute(
                f"""
                SELECT * FROM video_segment_metrics
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY delivery_id, segment_start_ms
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_peer_deliveries_for_campaign(self, campaign_id: str, as_of: str) -> dict[str, Any]:
        """Fetch peer ads, peer scopes, and peer performance visible by as_of."""
        peer_ads = [a for a in self.get_campaign_ads(campaign_id, include_peers=True) if a["ad_source"] == "peer"]
        if not peer_ads:
            return {"peer_ads": [], "peer_scopes": [], "peer_deliveries": [], "peer_outcomes": [], "peer_secondary": [], "peer_video_segments": []}
        peer_ad_ids = [a["ad_id"] for a in peer_ads]
        ph = ",".join("?" for _ in peer_ad_ids)
        with self._connect("delivery_report") as con:
            deliveries = [
                dict(r)
                for r in con.execute(
                    f"SELECT * FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
                    (*peer_ad_ids, as_of),
                ).fetchall()
            ]
        scope_ids = sorted({d["scope_id"] for d in deliveries})
        peer_scopes: list[dict[str, Any]] = []
        if scope_ids:
            sph = ",".join("?" for _ in scope_ids)
            with self._connect("case_scopes") as con:
                peer_scopes = [
                    dict(r) for r in con.execute(f"SELECT * FROM case_scopes WHERE scope_id IN ({sph})", scope_ids).fetchall()
                ]
        deliv_ids = [d["delivery_id"] for d in deliveries]
        return {
            "peer_ads": peer_ads,
            "peer_scopes": peer_scopes,
            "peer_deliveries": deliveries,
            "peer_outcomes": self.get_outcome_reports(deliv_ids, as_of),
            "peer_secondary": self.get_secondary_reports(deliv_ids, as_of),
            "peer_video_segments": self.get_video_segment_metrics(deliv_ids, as_of),
        }

    def build_case_ledger(self, req: MarketingRequest) -> dict[str, Any]:
        """Construct the complete cutoff-enforced evidence ledger for a request."""
        scopes = self.get_case_scopes(req.case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        scope_by_id = {s["scope_id"]: s for s in scopes}

        deliveries = self.get_deliveries_for_scopes(scope_ids, req.as_of)
        deliv_ids = [d["delivery_id"] for d in deliveries]

        ads = self.get_campaign_ads(req.campaign_id, include_peers=True)
        ad_by_id = {a["ad_id"]: a for a in ads}

        ad_limits = self.get_ad_limits(scope_ids, req.as_of)
        outcomes = self.get_outcome_reports(deliv_ids, req.as_of)
        secondaries = self.get_secondary_reports(deliv_ids, req.as_of)
        ab_tests = self.get_ab_tests(deliv_ids, req.as_of)
        video_segments = self.get_video_segment_metrics(deliv_ids, req.as_of)

        # Group latest outcome & secondary reports per delivery_id
        outcomes_by_deliv: dict[str, list[dict[str, Any]]] = {}
        for o in outcomes:
            outcomes_by_deliv.setdefault(o["delivery_id"], []).append(o)

        sec_by_deliv: dict[str, list[dict[str, Any]]] = {}
        for s in secondaries:
            sec_by_deliv.setdefault(s["delivery_id"], []).append(s)

        limits_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for lim in ad_limits:
            limits_by_pair.setdefault((lim["scope_id"], lim["ad_id"]), []).append(lim)

        ledger_rows: list[dict[str, Any]] = []
        for d in deliveries:
            did = d["delivery_id"]
            sid = d["scope_id"]
            aid = d["ad_id"]
            sc = scope_by_id.get(sid, {})
            ad = ad_by_id.get(aid, {})

            d_outs = outcomes_by_deliv.get(did, [])
            qual_outs = [o for o in d_outs if o["stage"] == "outcome" and o["event"] == req.success_event]
            if not qual_outs:
                qual_outs = [o for o in d_outs if o["stage"] == "outcome"]
            funnel_outs = [o for o in d_outs if o["stage"] == "funnel"]

            # Use the latest report on or before as_of for the qualifying outcome
            latest_qual = qual_outs[-1] if qual_outs else None
            q_count = latest_qual["count"] if latest_qual else None

            d_secs = [s for s in sec_by_deliv.get(did, []) if s["metric"] == req.secondary_metric]
            if not d_secs:
                d_secs = sec_by_deliv.get(did, [])
            latest_sec = d_secs[-1] if d_secs else None

            spend = float(d["spend_usd"])
            primary_calc: dict[str, Any] = {
                "objective": req.objective,
                "spend_usd": spend,
                "qualifying_outcomes": q_count,
                "status": "unavailable",
                "value": None,
                "unit": "USD" if req.objective in ("cost_per_outcome", "net_value") else "count",
            }
            if latest_qual is None:
                primary_calc["status"] = "unavailable"
            elif q_count is None:
                primary_calc["status"] = "pending"
                primary_calc["settles_on"] = latest_qual.get("settles_on")
            else:
                primary_calc["status"] = "confirmed"
                if req.objective == "cost_per_outcome":
                    if q_count > 0:
                        primary_calc["value"] = round(spend / q_count, 2)
                    else:
                        primary_calc["status"] = "unavailable"
                        primary_calc["value"] = None
                elif req.objective == "max_confirmed_outcomes":
                    primary_calc["value"] = int(q_count)
                elif req.objective == "net_value":
                    if req.outcome_value_usd is not None:
                        inc = req.incentive_cost_usd or 0.0
                        primary_calc["value"] = round(q_count * (req.outcome_value_usd - inc) - spend, 2)
                    else:
                        primary_calc["value"] = None  # Brief/question defines custom contribution
            if spend > 0 and primary_calc["status"] == "confirmed":
                if q_count is not None:
                    primary_calc["outcomes_per_dollar"] = round(q_count / spend, 4)
                if primary_calc["value"] is not None and req.objective == "net_value":
                    primary_calc["net_value_per_dollar"] = round(primary_calc["value"] / spend, 4)

            sec_calc: dict[str, Any] = {
                "metric": req.secondary_metric,
                "status": "unavailable",
                "value_pct": None,
                "numerator": None,
                "denominator": None,
                "window_days": None,
                "operator": req.secondary_operator,
                "limit_pct": req.secondary_limit_pct,
                "meets_limit": None,
            }
            if latest_sec is not None:
                num = latest_sec["numerator"]
                den = latest_sec["denominator"]
                sec_calc["numerator"] = num
                sec_calc["denominator"] = den
                sec_calc["window_days"] = latest_sec["window_days"]
                sec_calc["report_id"] = latest_sec["report_id"]
                sec_calc["reported_on"] = latest_sec["reported_on"]
                sec_calc["settles_on"] = latest_sec["settles_on"]
                if num is None:
                    sec_calc["status"] = "pending"
                elif den == 0:
                    sec_calc["status"] = "unavailable"
                else:
                    pct = round((num / den) * 100.0, 2)
                    sec_calc["status"] = "confirmed"
                    sec_calc["value_pct"] = pct
                    if req.secondary_operator == "<=":
                        sec_calc["meets_limit"] = pct <= req.secondary_limit_pct
                    elif req.secondary_operator == ">=":
                        sec_calc["meets_limit"] = pct >= req.secondary_limit_pct

            # Compute exact effective max spend for this (ad, scope) from scope cap & active ad_limits
            pair_limits = limits_by_pair.get((sid, aid), [])
            eff_cap = sc.get("max_spend_usd")
            for lim in pair_limits:
                lmax = lim.get("max_spend_usd")
                if lmax is not None:
                    eff_cap = float(lmax) if eff_cap is None else min(float(eff_cap), float(lmax))

            eligible_and_compliant = (
                bool(sc.get("eligible"))
                and primary_calc["status"] == "confirmed"
                and sec_calc["meets_limit"] is True
                and (eff_cap is None or eff_cap > 0)
            )

            ledger_rows.append(
                {
                    "delivery_id": did,
                    "scope_id": sid,
                    "scope_eligible": bool(sc.get("eligible")),
                    "scope_max_spend_usd": sc.get("max_spend_usd"),
                    "effective_max_allocation_usd": eff_cap,
                    "eligible_and_compliant": eligible_and_compliant,
                    "scope_location": f"{sc.get('country', '')} / {sc.get('region') or ''}".strip(" /"),
                    "scope_audience": sc.get("audience"),
                    "scope_platform_channel": f"{sc.get('platform')} / {sc.get('channel')} ({sc.get('os') or sc.get('device') or 'all'}, {sc.get('language') or 'any'})",
                    "ad_id": aid,
                    "ad_source": ad.get("ad_source"),
                    "delivery_date": d["delivery_date"],
                    "impressions": d["impressions"],
                    "clicks": d["clicks"],
                    "interactions": d["interactions"],
                    "video_starts": d["video_starts"],
                    "spend_usd": spend,
                    "latest_outcome_report": latest_qual,
                    "all_outcome_reports": d_outs,
                    "funnel_reports": funnel_outs,
                    "latest_secondary_report": latest_sec,
                    "all_secondary_reports": d_secs,
                    "primary_calc": primary_calc,
                    "secondary_calc": sec_calc,
                    "ad_limits": limits_by_pair.get((sid, aid), []),
                }
            )

        # Build per-scope sorted compliant candidate guide (for clear, mistake-free reasoning)
        scope_summaries: list[dict[str, Any]] = []
        rows_by_scope: dict[str, list[dict[str, Any]]] = {}
        for lr in ledger_rows:
            rows_by_scope.setdefault(lr["scope_id"], []).append(lr)

        def _eff_score(lr: dict[str, Any]) -> tuple[float, float]:
            pc = lr["primary_calc"]
            val = pc.get("value")
            if req.objective == "cost_per_outcome":
                return (float(val) if val is not None else 1e12, -float(pc.get("qualifying_outcomes") or 0))
            if req.objective == "net_value":
                nvpd = pc.get("net_value_per_dollar")
                if nvpd is not None:
                    return (-float(nvpd), -(float(val) if val is not None else -1e12))
                return (-(float(val) if val is not None else -1e12), 0.0)
            # max_confirmed_outcomes: rank by outcomes_per_dollar then total outcomes
            opd = pc.get("outcomes_per_dollar") or 0.0
            return (-float(opd), -(float(val) if val is not None else 0.0))

        for sc in scopes:
            sid = sc["scope_id"]
            if not sc.get("eligible") or (sc.get("max_spend_usd") is not None and float(sc["max_spend_usd"]) <= 0):
                continue
            comp = [lr for lr in rows_by_scope.get(sid, []) if lr["eligible_and_compliant"]]
            comp.sort(key=_eff_score)
            scope_summaries.append({
                "scope_id": sid,
                "location": f"{sc.get('country', '')} / {sc.get('region') or ''}".strip(" /"),
                "scope_max_spend_usd": sc.get("max_spend_usd"),
                "_best_score": _eff_score(comp[0]) if comp else (1e15, 0.0),
                "ranked_compliant_ads": [
                    {
                        "ad_id": c["ad_id"],
                        "primary_value": c["primary_calc"]["value"],
                        "net_value_per_dollar": c["primary_calc"].get("net_value_per_dollar"),
                        "outcomes_per_dollar": c["primary_calc"].get("outcomes_per_dollar"),
                        "secondary_pct": c["secondary_calc"]["value_pct"],
                        "effective_max_allocation_usd": c["effective_max_allocation_usd"],
                    }
                    for c in comp
                ],
            })
        scope_summaries.sort(key=lambda s: s.pop("_best_score"))

        return {
            "request": {
                "case_id": req.case_id,
                "campaign_id": req.campaign_id,
                "question": req.question,
                "as_of": req.as_of,
                "decision_deadline": req.decision_deadline,
                "budget_usd": req.budget_usd,
                "objective": req.objective,
                "success_event": req.success_event,
                "outcome_value_usd": req.outcome_value_usd,
                "incentive_cost_usd": req.incentive_cost_usd,
                "secondary_metric": req.secondary_metric,
                "secondary_operator": req.secondary_operator,
                "secondary_limit_pct": req.secondary_limit_pct,
            },
            "scopes": scopes,
            "ad_limits": ad_limits,
            "ledger_rows": ledger_rows,
            "scope_allocation_summary": scope_summaries,
            "ab_tests": ab_tests,
            "video_segment_metrics": video_segments,
            "ads": ads,
        }
