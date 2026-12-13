"""Retry and model-fallback wrapper for Gemini API calls with RetryInfo parsing."""

from __future__ import annotations

import random
import re
import threading
import time
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")

_EXHAUSTED_MODELS: set[str] = set()
_LOCK = threading.Lock()


def is_daily_quota_error(msg: str) -> bool:
    low = msg.lower()
    return "generaterequestsperday" in low or "perday" in low or "per day limit" in low


def _parse_retry_delay_seconds(msg: str) -> float | None:
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", msg)
    if m:
        return float(m.group(1))
    m2 = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
    if m2:
        return float(m2.group(1))
    return None


def call_with_retry(fn: Callable[[], T], max_attempts: int = 6, base_delay: float = 4.0) -> T:
    """Execute a Gemini SDK call with RetryInfo-aware exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            low = msg.lower()
            if is_daily_quota_error(low) or "404" in low or "not_found" in low:
                raise
            transient = any(
                k in low for k in ("429", "resource_exhausted", "quota", "rate", "503", "unavailable", "timeout", "connection", "disconnected", "getaddrinfo")
            )
            if not transient or attempt == max_attempts - 1:
                raise
            parsed = _parse_retry_delay_seconds(msg)
            sleep_s = (parsed + random.uniform(1.0, 2.5)) if parsed is not None else min(base_delay * (2 ** attempt) + random.uniform(0.5, 2.0), 62.0)
            time.sleep(min(sleep_s, 68.0))
    assert last_exc is not None
    raise last_exc


def call_with_model_fallback(
    models: Sequence[str],
    fn_for_model: Callable[[str], T],
    pace_seconds: float = 1.5,
) -> tuple[str, T]:
    """Try candidate models in priority order, skipping only models with exhausted daily quota."""
    last_exc: Exception | None = None
    for model in models:
        with _LOCK:
            if model in _EXHAUSTED_MODELS:
                continue
        try:
            if pace_seconds > 0:
                time.sleep(pace_seconds)
            res = call_with_retry(lambda m=model: fn_for_model(m))
            return model, res
        except Exception as exc:
            last_exc = exc
            low = str(exc).lower()
            if is_daily_quota_error(low) or "404" in low or "not_found" in low:
                with _LOCK:
                    _EXHAUSTED_MODELS.add(model)
                continue
            if "429" in low or "503" in low or "unavailable" in low or "disconnected" in low:
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"All candidate Gemini models exhausted or unavailable: {models}")
