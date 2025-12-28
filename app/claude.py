"""Claude CLI wrapper - calls Claude Code CLI directly (uses OAuth)."""

import asyncio
import json
import logging
import os
import shutil
from typing import AsyncIterator, Dict, List, Optional

from .config import settings
from .usage_logger import log_usage

logger = logging.getLogger(__name__)


class ClaudeError(Exception):
    """Custom error for Claude CLI failures."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# Claude model definitions (for reference/validation)
CLAUDE_MODELS = [
    "claude-opus-4-5-20251101",
    "claude-sonnet-4-20250514",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-20241022",
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229",
    "claude-3-haiku-20240307",
]

# Model aliases for convenience
CLAUDE_ALIASES = {
    "claude-opus": "claude-opus-4-5-20251101",
    "claude-sonnet": "claude-sonnet-4-20250514",
    "claude-4": "claude-sonnet-4-20250514",
    "claude-4-opus": "claude-opus-4-5-20251101",
    "claude-4-sonnet": "claude-sonnet-4-20250514",
    "claude-3.5-sonnet": "claude-3-5-sonnet-20241022",
    "claude-3.5-haiku": "claude-3-5-haiku-20241022",
}

DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-20250514"

# Async stream buffer size
_ASYNCIO_STREAM_LIMIT = 512 * 1024


def _resolve_claude_executable() -> str:
    """Return the resolved Claude CLI executable path or raise ClaudeError."""
    claude_exe = os.environ.get("CLAUDE_PATH", "claude")

    if os.path.isabs(claude_exe):
        if not (os.path.isfile(claude_exe) and os.access(claude_exe, os.X_OK)):
            raise ClaudeError(
                f"CLAUDE_PATH '{claude_exe}' is not executable or not found"
            )
        return claude_exe

    exe = shutil.which(claude_exe)
    if not exe:
        raise ClaudeError(
            f"claude binary not found in PATH. Install Claude Code or set CLAUDE_PATH."
        )
    return exe


def resolve_claude_model(requested: Optional[str]) -> str:
    """Resolve model name, handling aliases."""
    if not requested:
        return DEFAULT_CLAUDE_MODEL

    # Check aliases first
    if requested in CLAUDE_ALIASES:
        return CLAUDE_ALIASES[requested]

    # Check if it's a valid model
    if requested in CLAUDE_MODELS:
        return requested

    # Check if it starts with claude- (might be a new model)
    if requested.startswith("claude-"):
        return requested

    return DEFAULT_CLAUDE_MODEL


def is_claude_model(model: str) -> bool:
    """Check if a model name is a Claude model."""
    if not model:
        return False
    model_lower = model.lower()
    return (
        model_lower.startswith("claude-")
        or model_lower in CLAUDE_ALIASES
        or model_lower in [m.lower() for m in CLAUDE_MODELS]
    )


def _build_claude_cmd(
    prompt: str,
    model: Optional[str] = None,
    stream: bool = False,
) -> List[str]:
    """Build Claude CLI command."""
    exe = _resolve_claude_executable()

    cmd = [
        exe,
        "-p",  # Print mode (non-interactive)
        "--dangerously-skip-permissions",  # Skip permission prompts
    ]

    if stream:
        cmd.extend(["--output-format", "stream-json"])
    else:
        cmd.extend(["--output-format", "json"])

    # Add model selection if specified
    if model:
        resolved = resolve_claude_model(model)
        cmd.extend(["--model", resolved])

    # Add the prompt
    cmd.append(prompt)

    return cmd


def _parse_stream_json_line(line: str) -> Optional[Dict]:
    """Parse a line from stream-json output."""
    if not line.strip():
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


async def run_claude(
    prompt: str,
    overrides: Optional[Dict] = None,
    images: Optional[List[str]] = None,
    model: Optional[str] = None,
) -> AsyncIterator[str]:
    """
    Run Claude CLI as async generator yielding text chunks for SSE.

    Similar interface to run_codex() for drop-in replacement.
    """
    resolved_model = resolve_claude_model(model)
    cmd = _build_claude_cmd(prompt, model=resolved_model, stream=True)

    logger.debug("Running Claude CLI: %s", " ".join(cmd[:5]) + "...")

    total_input_tokens = 0
    total_output_tokens = 0

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_ASYNCIO_STREAM_LIMIT,
        )
    except FileNotFoundError as e:
        raise ClaudeError(
            f"Failed to launch claude: {e}. Check CLAUDE_PATH and PATH."
        )
    except Exception as e:
        raise ClaudeError(f"Unable to start claude process: {e}")

    try:
        while True:
            line = await proc.stdout.readline()
            if not line:
                break

            decoded = line.decode(errors="ignore").strip()
            if not decoded:
                continue

            event = _parse_stream_json_line(decoded)
            if not event:
                continue

            event_type = event.get("type")

            # Handle different event types from stream-json
            if event_type == "assistant":
                # Text content from assistant
                message = event.get("message", {})
                content = message.get("content", [])
                for block in content:
                    if block.get("type") == "text":
                        text = block.get("text", "")
                        if text:
                            yield text

            elif event_type == "content_block_delta":
                # Streaming delta
                delta = event.get("delta", {})
                if delta.get("type") == "text_delta":
                    text = delta.get("text", "")
                    if text:
                        yield text

            elif event_type == "result":
                # Final result with usage info
                usage = event.get("usage", {})
                total_input_tokens = usage.get("input_tokens", 0)
                total_output_tokens = usage.get("output_tokens", 0)

                # Also check for text in result
                result_text = event.get("result", "")
                if result_text and isinstance(result_text, str):
                    yield result_text

            elif event_type == "error":
                error_msg = event.get("error", {}).get("message", str(event))
                raise ClaudeError(error_msg, status_code=500)

        await asyncio.wait_for(proc.wait(), timeout=settings.claude_timeout_seconds)

        if proc.returncode != 0:
            stderr_text = (await proc.stderr.read()).decode(errors="ignore")
            raise ClaudeError(
                f"Claude CLI failed: {stderr_text or 'unknown error'}",
                status_code=500
            )

    except asyncio.TimeoutError:
        proc.kill()
        raise ClaudeError("Claude CLI execution timed out", status_code=504)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()

        # Log usage after completion
        if total_input_tokens > 0 or total_output_tokens > 0:
            log_usage(
                model=resolved_model,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                backend="claude",
            )


async def run_claude_last_message(
    prompt: str,
    overrides: Optional[Dict] = None,
    images: Optional[List[str]] = None,
    model: Optional[str] = None,
) -> str:
    """
    Run Claude CLI and return the complete response text.

    Similar interface to run_codex_last_message() for drop-in replacement.
    """
    resolved_model = resolve_claude_model(model)
    cmd = _build_claude_cmd(prompt, model=resolved_model, stream=False)

    logger.debug("Running Claude CLI (non-streaming): %s", " ".join(cmd[:5]) + "...")

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_ASYNCIO_STREAM_LIMIT,
        )

        stdout_data, stderr_data = await asyncio.wait_for(
            proc.communicate(),
            timeout=settings.claude_timeout_seconds
        )

        if proc.returncode != 0:
            stderr_text = stderr_data.decode(errors="ignore") if stderr_data else ""
            raise ClaudeError(
                f"Claude CLI failed: {stderr_text or 'unknown error'}",
                status_code=500
            )

        # Parse JSON output
        stdout_text = stdout_data.decode(errors="ignore") if stdout_data else ""

        try:
            data = json.loads(stdout_text)
        except json.JSONDecodeError:
            # If not JSON, return raw text
            return stdout_text.strip()

        # Extract text from response
        result_text = ""

        # Check for direct result field
        if "result" in data:
            result_text = data["result"]
        elif "message" in data:
            # Extract from message content
            content = data.get("message", {}).get("content", [])
            text_parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    text_parts.append(block)
            result_text = "".join(text_parts)
        elif "content" in data:
            # Direct content array
            content = data.get("content", [])
            text_parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
            result_text = "".join(text_parts)

        # Log usage
        usage = data.get("usage", {})
        if usage:
            log_usage(
                model=resolved_model,
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cache_creation_tokens=usage.get("cache_creation_input_tokens", 0),
                cache_read_tokens=usage.get("cache_read_input_tokens", 0),
                backend="claude",
            )

        return result_text if result_text else stdout_text.strip()

    except asyncio.TimeoutError:
        raise ClaudeError("Claude CLI execution timed out", status_code=504)


def list_claude_models() -> List[str]:
    """Return list of available Claude models."""
    return list(CLAUDE_MODELS) + list(CLAUDE_ALIASES.keys())
