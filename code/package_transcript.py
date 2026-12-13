"""Stage Antigravity session trace with secret redaction and build agent-trace.zip + chat_transcript.zip."""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONV_ID = "af5417df-d2ff-442a-bd30-fc4cd7e7e570"
BRAIN_DIR = Path.home() / ".gemini" / "antigravity" / "brain" / CONV_ID


def redact_secrets(text: str) -> str:
    text = re.sub(r"AQ\.[A-Za-z0-9_\-]{20,}", "[REDACTED_GEMINI_API_KEY]", text)
    text = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED_GEMINI_API_KEY]", text)
    return text


def main() -> None:
    stage_root = REPO_ROOT / "agent-trace"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    dest_conv = stage_root / "antigravity" / CONV_ID
    src_transcript = BRAIN_DIR / ".system_generated" / "logs" / "transcript.jsonl"
    if not src_transcript.exists():
        raise SystemExit(f"Transcript not found at {src_transcript}")

    dest_log = dest_conv / ".system_generated" / "logs" / "transcript.jsonl"
    dest_log.parent.mkdir(parents=True, exist_ok=True)
    raw = src_transcript.read_text(encoding="utf-8")
    dest_log.write_text(redact_secrets(raw), encoding="utf-8")

    agent_trace_zip = REPO_ROOT / "agent-trace.zip"
    if agent_trace_zip.exists():
        agent_trace_zip.unlink()
    with zipfile.ZipFile(agent_trace_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(stage_root.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=fp.relative_to(REPO_ROOT).as_posix())
    with zipfile.ZipFile(agent_trace_zip, "r") as zf:
        assert zf.testzip() is None

    chat_zip = REPO_ROOT / "chat_transcript.zip"
    if chat_zip.exists():
        chat_zip.unlink()
    log_txt = REPO_ROOT / "log.txt"
    if not log_txt.exists():
        raise SystemExit("log.txt missing at repository root.")
    with zipfile.ZipFile(chat_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(log_txt, arcname="log.txt")
        zf.write(agent_trace_zip, arcname="agent-trace.zip")
    with zipfile.ZipFile(chat_zip, "r") as zf:
        assert zf.testzip() is None
        print("chat_transcript.zip members:", zf.namelist())

    print(f"Built {agent_trace_zip} and {chat_zip} (with secret redaction).")


if __name__ == "__main__":
    main()
