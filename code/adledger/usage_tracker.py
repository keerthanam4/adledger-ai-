"""Thread-safe Gemini token usage and cost tracking for usage_report.md."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import ARTIFACTS_DIR, EVAL_DIR, MODEL_PRICING_PER_M, USAGE_LOG_PATH


@dataclass
class UsageEvent:
    timestamp: float
    stage: str  # vlm_index | agent | agent_repair | on_demand_vlm | evaluator
    case_id: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class UsageTracker:
    """Accumulates token counts and costs across parallel workers and renders usage_report.md."""

    def __init__(self, log_path: Path = USAGE_LOG_PATH):
        self.log_path = log_path
        self._lock = threading.Lock()
        self._events: list[UsageEvent] = []
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    def reset(self) -> None:
        with self._lock:
            self._events.clear()
            if self.log_path.exists():
                self.log_path.unlink()

    def load_existing(self) -> None:
        with self._lock:
            self._events.clear()
            if not self.log_path.exists():
                return
            with open(self.log_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self._events.append(UsageEvent(**json.loads(line)))

    @staticmethod
    def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
        in_rate, out_rate = MODEL_PRICING_PER_M.get(model, (0.30, 2.50))
        return round((input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate, 8)

    def record_response(self, stage: str, case_id: str, model: str, response: Any, provider: str = "google-gemini") -> UsageEvent:
        meta = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
        tot_tok = int(getattr(meta, "total_token_count", in_tok + out_tok) or (in_tok + out_tok))
        # Include thinking tokens in output count if candidates_token_count omitted them
        thoughts_tok = int(getattr(meta, "thoughts_token_count", 0) or 0)
        if thoughts_tok and out_tok + in_tok < tot_tok:
            out_tok += thoughts_tok
        cost = self.estimate_cost(model, in_tok, out_tok)
        ev = UsageEvent(
            timestamp=time.time(),
            stage=stage,
            case_id=case_id,
            provider=provider,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            estimated_cost_usd=cost,
        )
        with self._lock:
            self._events.append(ev)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(ev)) + "\n")
        return ev

    def summarize(self, num_requests: int = 500, stages: set[str] | None = None) -> dict[str, Any]:
        with self._lock:
            events = [e for e in self._events if stages is None or e.stage in stages]
        by_model: dict[tuple[str, str], dict[str, Any]] = {}
        by_stage: dict[str, dict[str, Any]] = {}
        total_calls = 0
        total_in = 0
        total_out = 0
        total_tok = 0
        total_cost = 0.0
        for e in events:
            total_calls += 1
            total_in += e.input_tokens
            total_out += e.output_tokens
            total_tok += e.total_tokens
            total_cost += e.estimated_cost_usd

            mk = (e.provider, e.model)
            m = by_model.setdefault(
                mk, {"provider": e.provider, "model": e.model, "calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0}
            )
            m["calls"] += 1
            m["input_tokens"] += e.input_tokens
            m["output_tokens"] += e.output_tokens
            m["total_tokens"] += e.total_tokens
            m["estimated_cost_usd"] += e.estimated_cost_usd

            s = by_stage.setdefault(
                e.stage, {"stage": e.stage, "calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0}
            )
            s["calls"] += 1
            s["input_tokens"] += e.input_tokens
            s["output_tokens"] += e.output_tokens
            s["total_tokens"] += e.total_tokens
            s["estimated_cost_usd"] += e.estimated_cost_usd

        denom = max(1, num_requests)
        return {
            "num_requests": num_requests,
            "total_calls": total_calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tok,
            "avg_tokens_per_request": round(total_tok / denom, 2),
            "estimated_total_cost_usd": round(total_cost, 6),
            "estimated_cost_per_request_usd": round(total_cost / denom, 6),
            "by_model": list(by_model.values()),
            "by_stage": list(by_stage.values()),
        }

    def write_usage_report(self, num_requests: int = 500, out_path: Path | None = None) -> Path:
        path = out_path or (EVAL_DIR / "usage_report.md")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Production run stages exclude evaluator if separate, or include full breakdown
        prod = self.summarize(num_requests=num_requests, stages={"vlm_index", "agent", "agent_repair", "on_demand_vlm"})
        all_s = self.summarize(num_requests=num_requests, stages=None)

        lines = [
            "# Token Usage and Cost Report",
            "",
            f"Generated for the full-dataset run covering **{num_requests}** scored requests in `dataset/marketing_requests.csv`.",
            "",
            "## Overall Pipeline Totals (CSV Generation Run)",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Requests processed | {prod['num_requests']} |",
            f"| Total model calls | {prod['total_calls']} |",
            f"| Input tokens | {prod['total_input_tokens']:,} |",
            f"| Output tokens | {prod['total_output_tokens']:,} |",
            f"| Total tokens | {prod['total_tokens']:,} |",
            f"| Average tokens per request | {prod['avg_tokens_per_request']:,.2f} |",
            f"| Estimated total cost (USD) | ${prod['estimated_total_cost_usd']:.4f} |",
            f"| Estimated cost per request (USD) | ${prod['estimated_cost_per_request_usd']:.6f} |",
            "",
            "## Breakdown by Provider and Model (Generation Run)",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in prod["by_model"]:
            lines.append(
                f"| {m['provider']} | `{m['model']}` | {m['calls']} | {m['input_tokens']:,} | {m['output_tokens']:,} | {m['total_tokens']:,} | ${m['estimated_cost_usd']:.4f} |"
            )

        lines.extend([
            "",
            "## Breakdown by Pipeline Stage (All Recorded Stages)",
            "",
            "| Stage | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for s in all_s["by_stage"]:
            lines.append(
                f"| `{s['stage']}` | {s['calls']} | {s['input_tokens']:,} | {s['output_tokens']:,} | {s['total_tokens']:,} | ${s['estimated_cost_usd']:.4f} |"
            )

        lines.extend([
            "",
            "## Pricing Reference & Efficiency Notes",
            "",
            "- Token counts are recorded directly from Gemini API `usage_metadata` per call.",
            "- The 88 creative media files (`60 .jpg`, `28 .mp4`) are pre-indexed once into `artifacts/creative_index.json`, avoiding redundant multimodal uploads across the 500 requests while retaining on-demand VLM drill-down when needed.",
            f"- Including evaluator LLM calls (if enabled), combined total tokens were {all_s['total_tokens']:,} (${all_s['estimated_total_cost_usd']:.4f}).",
        ])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
