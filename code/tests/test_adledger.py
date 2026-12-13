"""Automated reliability & contract test suite for AdLedger."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from fastapi.testclient import TestClient

from adledger.agent import format_csv_row, normalize_plan_schema
from adledger.config import DATASET_DIR, OUTPUT_CSV_PATH
from adledger.critic import verify_case_plan
from adledger.data_store import DatasetStore, load_requests, load_sample_outputs
from adledger.evaluator import evaluate_single_case
from prepare_submission import validate_output_csv
from ui.server import app


class AdLedgerReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = DatasetStore()
        cls.sample_reqs = load_requests(DATASET_DIR / "sample_marketing_requests.csv")
        cls.sample_gold = load_sample_outputs()
        cls.client = TestClient(app)

    def test_cutoff_enforcement_blocks_future_reports(self) -> None:
        """Reports with reported_on > as_of must never appear in build_case_ledger."""
        reqs = load_requests()
        for r in reqs[:40]:
            led = self.store.build_case_ledger(r)
            for row in led["ledger_rows"]:
                self.assertLessEqual(row["delivery_date"], r.as_of)
                for o in row["all_outcome_reports"]:
                    self.assertLessEqual(o["reported_on"], r.as_of)
                for s in row["all_secondary_reports"]:
                    self.assertLessEqual(s["reported_on"], r.as_of)
            for lim in led["ad_limits"]:
                self.assertLessEqual(lim["reported_on"], r.as_of)
                self.assertLessEqual(lim["effective_on"], r.as_of)

    def test_critic_passes_all_37_official_gold_samples(self) -> None:
        for req in self.sample_reqs:
            g = self.sample_gold[req.case_id]
            plan = {
                "allocations_json": json.loads(g["allocations_json"]),
                "unallocated_budget_usd": float(g["unallocated_budget_usd"]),
                "decision_metrics_json": json.loads(g["decision_metrics_json"]),
                "creative_recommendations_json": json.loads(g["creative_recommendations_json"]),
                "comparisons_json": json.loads(g["comparisons_json"]),
                "evidence_refs_json": json.loads(g["evidence_refs_json"]),
                "rationale": g["rationale"],
            }
            res = verify_case_plan(req, self.store.build_case_ledger(req), plan)
            self.assertTrue(res.passed, f"{req.case_id} failed critic: {res.errors}")

    def test_critic_rejects_budget_and_eligibility_violations(self) -> None:
        req = self.sample_reqs[0]  # case_01
        g = self.sample_gold[req.case_id]
        bad_plan = {
            "allocations_json": json.loads(g["allocations_json"]),
            "unallocated_budget_usd": 999.0,  # Wrong unallocated sum
            "decision_metrics_json": json.loads(g["decision_metrics_json"]),
            "creative_recommendations_json": json.loads(g["creative_recommendations_json"]),
            "comparisons_json": json.loads(g["comparisons_json"]),
            "evidence_refs_json": json.loads(g["evidence_refs_json"]),
            "rationale": g["rationale"],
        }
        res = verify_case_plan(req, self.store.build_case_ledger(req), bad_plan)
        self.assertFalse(res.passed)
        self.assertTrue(any("Budget reconciliation" in e for e in res.errors))

    def test_schema_normalizer_enforces_list_of_strings(self) -> None:
        raw = {
            "allocations_json": [],
            "unallocated_budget_usd": 100,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [
                {"status": "analyzed", "arms": [{"arm_id": "arm_01", "ad_id": "ad_1"}], "varied": "copy", "held_fixed": "audience"}
            ],
            "evidence_refs_json": [],
            "rationale": "ok",
        }
        norm = normalize_plan_schema(raw)
        c = norm["comparisons_json"][0]
        self.assertIsInstance(c["arms"], list)
        self.assertIsInstance(c["varied"], list)
        self.assertIsInstance(c["held_fixed"], list)
        self.assertTrue(all(isinstance(x, str) for x in c["arms"] + c["varied"] + c["held_fixed"]))

    def test_output_csv_500_rows_contract(self) -> None:
        issues = validate_output_csv()
        self.assertEqual(issues, [], f"output.csv validation issues: {issues}")
        with open(OUTPUT_CSV_PATH, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 500)
        for r in rows:
            allocs = json.loads(r["allocations_json"])
            seen = set()
            for a in allocs:
                key = (a["ad_variant_id"], a["scope"]["scope_id"])
                self.assertNotIn(key, seen, f"Duplicate allocation in {r['case_id']}")
                seen.add(key)

    def test_ui_endpoints_and_simulator(self) -> None:
        for path in ("/", "/api/health", "/api/storefront?dataset_mode=scored", "/api/overview?dataset_mode=scored", "/api/insights?dataset_mode=scored", "/api/creatives", "/api/case/case_36?dataset_mode=scored"):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200, f"GET {path} returned {resp.status_code}")
        sim = self.client.post("/api/simulate/case_36?dataset_mode=scored", json={"budget_usd": 200, "secondary_limit_pct": 10})
        self.assertEqual(sim.status_code, 200)
        self.assertIn("allocations", sim.json())


if __name__ == "__main__":
    unittest.main(verbosity=2)
