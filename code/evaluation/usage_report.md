# Token Usage and Cost Report

Generated for the full-dataset run covering **500** scored requests in `dataset/marketing_requests.csv`.

## Overall Pipeline Totals (CSV Generation Run)

| Metric | Value |
| --- | --- |
| Requests processed | 500 |
| Total model calls | 185 |
| Input tokens | 4,634,320 |
| Output tokens | 551,758 |
| Total tokens | 5,186,078 |
| Average tokens per request | 10,372.16 |
| Estimated total cost (USD) | $0.7359 |
| Estimated cost per request (USD) | $0.001472 |

## Breakdown by Provider and Model (Generation Run)

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| google-gemini | `gemini-3.8-flash` | 20 | 27,574 | 22,006 | 49,580 | $0.0633 |
| google-gemini | `gemini-3.5-flash-lite` | 165 | 4,606,746 | 529,752 | 5,136,498 | $0.6726 |

## Breakdown by Pipeline Stage (All Recorded Stages)

| Stage | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vlm_index` | 32 | 123,391 | 43,968 | 167,359 | $0.0817 |
| `agent` | 141 | 4,404,008 | 495,329 | 4,899,337 | $0.6385 |
| `agent_repair` | 12 | 106,921 | 12,461 | 119,382 | $0.0157 |

## Pricing Reference & Efficiency Notes

- Token counts are recorded directly from Gemini API `usage_metadata` per call.
- The 88 creative media files (`60 .jpg`, `28 .mp4`) are pre-indexed once into `artifacts/creative_index.json`, avoiding redundant multimodal uploads across the 500 requests while retaining on-demand VLM drill-down when needed.
- Including evaluator LLM calls (if enabled), combined total tokens were 5,186,078 ($0.7359).
