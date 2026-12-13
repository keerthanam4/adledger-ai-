# AdLedger — Multimodal Evidence-Gated Campaign Orchestrator

Built for **HackerRank Orchestrate (December 2026): Are the Campaigns Working?**

## Architecture Overview

1. **Pre-Indexed VLM Creative Memory (`adledger/vlm_indexer.py`)**
   - Indexes all 88 creative assets (`60 .jpg`, `28 .mp4`) once with Gemini multimodal into `artifacts/creative_index.json`, extracting scene timelines (`MM:SS–MM:SS`), on-screen text, audio/voiceover, and CTA visuals.
   - Supports on-demand `inspect_media_visual` calls during agent reasoning for targeted frame/timestamp verification.

2. **Cutoff-Enforced Agentic Toolset (`adledger/data_store.py`, `adledger/agent.py`)**
   - Every SQLite query (`case_scopes`, `ad_limits`, `ads`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`) strictly enforces `reported_on <= as_of`, `delivery_date <= as_of`, and `effective_on <= as_of`.
   - Separates `stage='outcome'` (matching `success_event`) from `stage='funnel'` events and surfaces `confirmed`, `pending`, and `unavailable` states explicitly.

3. **Neuro-Symbolic Critic & Self-Healing Loop (`adledger/critic.py`)**
   - Verifies temporal non-leakage, scope eligibility (`eligible == 1`), scope and `ad_limits` caps, total budget reconciliation (`allocations + unallocated == budget_usd`), secondary metric compliance, and JSON schema invariants before accepting a plan, triggering targeted self-repair retries when needed.

4. **Three-Pillar Evaluator & Usage Report (`adledger/evaluator.py`, `evaluation/main.py`)**
   - Audits every scored `case_id` across **Evidence**, **Reasoning**, and **Decision**, generating `evaluation/evaluation.md` and `evaluation/usage_report.md`.
   - Supports calibration against the 37 worked `sample_output.csv` benchmarks.

5. **AdLedger War Room UI (`ui/server.py`, `ui/static/index.html`)**
   - Interactive local web workbench for portfolio auditing, budget waterfall visualization, playable `.mp4` / `.jpg` creatives with clickable timestamp seeking, and agent trace / critic inspection.

## Setup

```bash
pip install -r code/requirements.txt
```

Set `GEMINI_API_KEY` in your environment or in a `.env` file at the repository root (see `code/.env.example`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
ADLEDGER_AGENT_MODEL=gemini-3.5-flash-lite
ADLEDGER_VLM_MODEL=gemini-3.5-flash-lite
ADLEDGER_EVAL_MODEL=gemini-3.1-flash-lite
ADLEDGER_CONCURRENCY=4
```

## Run Commands (from repository root)

### 1. Calibrate on the 37 Sample Requests
```bash
python code/main.py --sample --resume
```

### 2. Reproduce Full 500-Case `output.csv`, `evaluation.md`, and `usage_report.md`
```bash
python code/main.py --resume
```

### 3. Re-run Standalone Evaluator
```bash
python code/evaluation/main.py
```

### 4. Launch AdLedger Storefront UI
```bash
uvicorn ui.server:app --app-dir code --host 127.0.0.1 --port 8420
```
Then open `http://127.0.0.1:8420`.

### 5. Run Automated Reliability & Contract Tests
```bash
python -m unittest discover -s code/tests -v
```

## Notes on Reproducibility & Nondeterminism
- Gemini model calls use low temperature (`0.1` for agent & VLM indexing, `0.05` for critic repair), though minor wording variations in `rationale` and proposed test phrasing can still occur across runs.
- Hard numerical and eligibility invariants are enforced deterministically by `adledger/critic.py` and the cutoff-enforced SQL queries.
- Token counts and cost estimates in `evaluation/usage_report.md` are recorded directly from Gemini API `usage_metadata` per call.
