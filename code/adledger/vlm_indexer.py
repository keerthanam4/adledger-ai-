"""Batched VLM Creative Indexer + on-demand multimodal inspection for images and videos."""

from __future__ import annotations

import json
import mimetypes
import threading
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from .config import DATASET_DIR, Settings, VLM_CACHE_PATH
from .gemini_retry import call_with_model_fallback
from .usage_tracker import UsageTracker


class VideoScene(BaseModel):
    timestamp_range: str = Field(description="MM:SS-MM:SS format, e.g. 00:00-00:03")
    scene_description: str
    on_screen_text: str = ""
    product_or_app_demo_visible: bool = False


class CreativeVisualProfile(BaseModel):
    media_path: str
    media_type: str  # "image" or "video"
    summary: str
    visual_elements: list[str]
    on_screen_text: list[str]
    audio_or_voiceover: str = ""
    cta_visual: str = ""
    opening_hook: str = ""
    video_timeline: list[VideoScene] = Field(default_factory=list)
    notable_creative_details: list[str] = Field(default_factory=list)


class BatchCreativeProfiles(BaseModel):
    profiles: list[CreativeVisualProfile]


_CACHE_LOCK = threading.Lock()


def load_creative_index(cache_path: Path = VLM_CACHE_PATH) -> dict[str, dict[str, Any]]:
    if not cache_path.exists():
        return {}
    with _CACHE_LOCK:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if isinstance(v, dict) and v.get("media_type") in ("image", "video")}


def save_creative_index(index: dict[str, dict[str, Any]], cache_path: Path = VLM_CACHE_PATH) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with _CACHE_LOCK:
        cache_path.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")


def _mime_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _candidate_vlm_models(settings: Settings) -> list[str]:
    ordered = [settings.vlm_model, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-4-hydrogen"]
    dedup: list[str] = []
    for m in ordered:
        if m and m not in dedup:
            dedup.append(m)
    return dedup


def _analyze_media_batch(
    client: genai.Client,
    models: list[str],
    rel_paths: list[str],
    is_video_batch: bool,
    usage_tracker: UsageTracker | None = None,
) -> list[dict[str, Any]]:
    parts: list[Any] = []
    for idx, rel_p in enumerate(rel_paths, 1):
        abs_p = DATASET_DIR / rel_p
        parts.append(f"Asset #{idx}: media_path='{rel_p}'")
        parts.append(types.Part.from_bytes(data=abs_p.read_bytes(), mime_type=_mime_for(abs_p)))

    if is_video_batch:
        parts.append(
            "Analyze EACH video asset above individually and return one CreativeVisualProfile per asset in `profiles`, "
            "preserving its exact `media_path` and setting `media_type='video'`. "
            "For every video: transcribe exact on-screen text/captions, summarize audio/voiceover, identify visual CTA, "
            "describe the first 00:00-00:03 opening hook, and provide an exact chronological `video_timeline` in MM:SS-MM:SS ranges "
            "(especially product/app demos, phone shots, or key scenes). Never invent timestamps or text not observed."
        )
    else:
        parts.append(
            "Analyze EACH image asset above individually and return one CreativeVisualProfile per asset in `profiles`, "
            "preserving its exact `media_path` and setting `media_type='image'`. "
            "For every image: transcribe exact visible text, headlines, prices, offers, people/objects/setting, visual CTA, and notable details."
        )

    used_model, response = call_with_model_fallback(
        models,
        lambda m: client.models.generate_content(
            model=m,
            contents=parts,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=BatchCreativeProfiles,
            ),
        ),
        pace_seconds=1.5,
    )
    if usage_tracker is not None:
        usage_tracker.record_response(stage="vlm_index", case_id="batch", model=used_model, response=response)

    parsed = json.loads(response.text)
    profiles = parsed.get("profiles", [])
    by_path = {p.get("media_path"): p for p in profiles if isinstance(p, dict)}
    results: list[dict[str, Any]] = []
    for i, rel_p in enumerate(rel_paths):
        prof = by_path.get(rel_p) or (profiles[i] if i < len(profiles) else None)
        if prof:
            prof["media_path"] = rel_p
            prof["media_type"] = "video" if is_video_batch else "image"
            results.append(prof)
    return results


def build_or_update_creative_index(
    settings: Settings,
    usage_tracker: UsageTracker | None = None,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Index all unique media files in batches once and cache to artifacts/creative_index.json."""
    index = {} if force else load_creative_index()
    media_root = DATASET_DIR / "media"
    all_rel_paths = sorted(
        p.relative_to(DATASET_DIR).as_posix()
        for p in media_root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".mp4")
    )
    missing = [p for p in all_rel_paths if p not in index]
    if not missing:
        return index

    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required to index creative media assets.")

    client = genai.Client(api_key=settings.gemini_api_key)
    models = _candidate_vlm_models(settings)
    missing_imgs = [p for p in missing if not p.lower().endswith(".mp4")]
    missing_vids = [p for p in missing if p.lower().endswith(".mp4")]
    print(f"[VLM Indexer] Indexing {len(missing_imgs)} images + {len(missing_vids)} videos (cached: {len(index)}/{len(all_rel_paths)})...")

    # Batch images (10 per call) and videos (3 per call, keeping payload compact)
    batches: list[tuple[bool, list[str]]] = []
    for i in range(0, len(missing_imgs), 10):
        batches.append((False, missing_imgs[i : i + 10]))
    for i in range(0, len(missing_vids), 3):
        batches.append((True, missing_vids[i : i + 3]))

    for b_idx, (is_vid, chunk) in enumerate(batches, 1):
        try:
            profs = _analyze_media_batch(client, models, chunk, is_vid, usage_tracker)
            for p in profs:
                index[p["media_path"]] = p
            save_creative_index(index)
            print(f"[VLM Indexer] Batch {b_idx}/{len(batches)} complete -> {len(index)}/{len(all_rel_paths)} cached.")
        except Exception as exc:
            print(f"[VLM Indexer] Batch {b_idx} failed ({exc}); continuing with cached entries.")

    save_creative_index(index)
    return index


def inspect_media_on_demand(
    settings: Settings,
    rel_media_path: str,
    focus_question: str,
    usage_tracker: UsageTracker | None = None,
    case_id: str = "on_demand",
) -> str:
    """Inspect a specific .jpg or .mp4 directly with Gemini VLM to answer a targeted question."""
    abs_path = DATASET_DIR / rel_media_path
    if not abs_path.exists():
        return f"Media file not found: {rel_media_path}"
    client = genai.Client(api_key=settings.gemini_api_key)
    raw_bytes = abs_path.read_bytes()
    mime = _mime_for(abs_path)
    models = _candidate_vlm_models(settings)
    used_model, response = call_with_model_fallback(
        models,
        lambda m: client.models.generate_content(
            model=m,
            contents=[
                types.Part.from_bytes(data=raw_bytes, mime_type=mime),
                (
                    f"Inspect this ad creative ({rel_media_path}) carefully and answer strictly based on visual/audio evidence:\n"
                    f"{focus_question}\n"
                    "If citing a video scene, give exact MM:SS–MM:SS timestamps from the start of the video."
                ),
            ],
            config=types.GenerateContentConfig(temperature=0.1),
        ),
        pace_seconds=0.5,
    )
    if usage_tracker is not None:
        usage_tracker.record_response(stage="on_demand_vlm", case_id=case_id, model=used_model, response=response)
    return response.text or ""
