"""Usage logger that writes in Claude Code format for unified tracking."""

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import threading
import logging

logger = logging.getLogger(__name__)

# Default log directory - same structure as Claude Code
DEFAULT_LOG_DIR = Path.home() / ".config" / "claude" / "projects" / "codex-wrapper"
LOG_FILE_NAME = "usage.jsonl"

_log_lock = threading.Lock()


def _ensure_log_dir(log_dir: Path) -> None:
    """Ensure the log directory exists."""
    log_dir.mkdir(parents=True, exist_ok=True)


def _get_log_path() -> Path:
    """Get the path to the usage log file."""
    log_dir = Path(os.environ.get("WRAPPER_USAGE_LOG_DIR", str(DEFAULT_LOG_DIR)))
    _ensure_log_dir(log_dir)
    return log_dir / LOG_FILE_NAME


def log_usage(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_creation_tokens: int = 0,
    cache_read_tokens: int = 0,
    request_id: Optional[str] = None,
    message_id: Optional[str] = None,
    backend: str = "claude",
) -> None:
    """
    Log usage in Claude Code format for unified tracking.

    Format matches what count_tokens_batch_descending.js expects:
    {
        "timestamp": "ISO8601",
        "requestId": "req_xxx",
        "message": {
            "id": "msg_xxx",
            "model": "claude-sonnet-4-20250514",
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 500,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0
            }
        }
    }
    """
    timestamp = datetime.now(timezone.utc).isoformat()

    # Generate IDs if not provided
    if not request_id:
        request_id = f"req_{backend}_{uuid.uuid4().hex[:16]}"
    if not message_id:
        message_id = f"msg_{backend}_{uuid.uuid4().hex[:16]}"

    entry = {
        "timestamp": timestamp,
        "requestId": request_id,
        "message": {
            "id": message_id,
            "model": model,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_creation_input_tokens": cache_creation_tokens,
                "cache_read_input_tokens": cache_read_tokens,
            }
        }
    }

    log_path = _get_log_path()

    with _log_lock:
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            logger.debug(
                "Logged usage: %s - %d in, %d out tokens",
                model,
                input_tokens,
                output_tokens,
            )
        except Exception as e:
            logger.error("Failed to log usage: %s", e)


def log_claude_response(response: dict, backend: str = "claude") -> None:
    """
    Log usage from a Claude API response.

    Extracts usage info from the response and logs it.
    """
    try:
        usage = response.get("usage", {})
        model = response.get("model", "unknown")
        message_id = response.get("id")

        log_usage(
            model=model,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            cache_creation_tokens=usage.get("cache_creation_input_tokens", 0),
            cache_read_tokens=usage.get("cache_read_input_tokens", 0),
            message_id=message_id,
            backend=backend,
        )
    except Exception as e:
        logger.error("Failed to log Claude response: %s", e)


def log_codex_usage(
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    model: str = "codex-cli",
) -> None:
    """
    Log usage from Codex CLI execution.

    This is called after Codex CLI completes to track its usage.
    Note: Codex already logs to ~/.codex/log/ which the script reads,
    but we can also log here for redundancy/consistency.
    """
    log_usage(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cached_tokens,
        backend="codex",
    )
