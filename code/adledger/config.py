"""Central configuration for AdLedger agent, VLM indexer, evaluator, and UI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"
MEDIA_DIR = DATASET_DIR / "media"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
EVAL_DIR = CODE_DIR / "evaluation"
ARTIFACTS_DIR = CODE_DIR / "artifacts"
VLM_CACHE_PATH = ARTIFACTS_DIR / "creative_index.json"
TRACE_DIR = ARTIFACTS_DIR / "traces"
USAGE_LOG_PATH = ARTIFACTS_DIR / "usage_events.jsonl"
OUTPUT_CSV_PATH = REPO_ROOT / "output.csv"

# Load .env from repo root or code dir without overwriting explicit shell env vars
load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(CODE_DIR / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    agent_model: str
    vlm_model: str
    eval_model: str
    concurrency: int
    max_critic_retries: int

    @classmethod
    def from_env(cls) -> "Settings":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        return cls(
            gemini_api_key=key,
            agent_model=os.environ.get("ADLEDGER_AGENT_MODEL", "gemini-3.5-flash-lite"),
            vlm_model=os.environ.get("ADLEDGER_VLM_MODEL", "gemini-3.5-flash-lite"),
            eval_model=os.environ.get("ADLEDGER_EVAL_MODEL", "gemini-3.1-flash-lite"),
            concurrency=max(1, int(os.environ.get("ADLEDGER_CONCURRENCY", "4"))),
            max_critic_retries=max(0, int(os.environ.get("ADLEDGER_MAX_CRITIC_RETRIES", "2"))),
        )


# Gemini Developer API pricing (USD per 1M tokens) - configurable & reported in usage_report.md
MODEL_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.30, 2.50),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-4-hydrogen": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
}
