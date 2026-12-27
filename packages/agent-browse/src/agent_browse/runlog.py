"""Run logs for browsing runs: one JSON trajectory file per run.

The file follows BaseAgent's log shape (settings, typed events, usage) so the
same kind of report script can read browsing and Jack runs, and keeps Pydantic
AI's own message history next to it under ``messages``.

Files go to ``runs/browse/<UTC date>/<run id>.json``, beside the chat room's own logs
in ``runs/`` (``BROWSE_RUNS_DIR`` changes the
root). They are committed and pushed for review, so the writer saves only the
fields below and scrubs anything that looks like a credential:

* the API key values it is given (``secrets``) are replaced before writing;
* key-like patterns (``hyi-...``, ``sk-...``, ``Bearer ...``) are replaced too;
* environment variables and HTTP headers are never recorded.

``python -m agent_browse.runlog check runs`` scans committed run files and
exits non-zero if any key-like text is left; CI runs it.

Like ``core``, this module imports nothing from BaseAgent itself.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORMAT_VERSION = 1
DEFAULT_RUNS_DIR = "runs/browse"  # BaseAgent keeps chat logs in runs/, so browsing runs get their own folder
REDACTED = "[redacted]"

# Key-like text that must never land in a committed run file.
SECRET_PATTERNS = (
    re.compile(r"hyi-[A-Za-z0-9_\-]{8,}"),  # FreeInference keys
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),  # OpenAI-style keys
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}"),
    re.compile(r"(?i)\"(?:authorization|x-api-key|api[_-]?key)\"\s*:\s*\"[^\"]+\""),
)


def find_secrets(text: str) -> list[str]:
    """Return the key-like strings found in ``text`` (shortened, for messages)."""
    found = []
    for pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            value = match.group(0)
            found.append(value[:12] + "...")
    return found


def scrub(text: str, secrets: list[str] | tuple[str, ...] = ()) -> str:
    for secret in secrets:
        if secret and len(secret) >= 8:
            text = text.replace(secret, REDACTED)
    for pattern in SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _slug(text: str, limit: int = 32) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:limit].rstrip("-")) or "run"


@dataclass
class Pricing:
    """Per-million-token prices used to estimate a run's cost."""

    input_per_million: float = 0.0
    output_per_million: float = 0.0
    source: str = ""

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_per_million + output_tokens * self.output_per_million
        ) / 1_000_000


@dataclass
class RunRecorder:
    """Collects one run's events and writes its trajectory file."""

    task: str
    settings: dict[str, Any] = field(default_factory=dict)
    pricing: Pricing = field(default_factory=Pricing)
    secrets: tuple[str, ...] = ()
    runs_dir: Path | None = None
    run_id: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    started_at: datetime = field(default_factory=_now)
    _t0: float = field(default_factory=time.monotonic)
    _open_tools: dict[str, float] = field(default_factory=dict)
    path: Path | None = None
    summary: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.run_id:
            stamp = self.started_at.strftime("%Y%m%dT%H%M%SZ")
            self.run_id = f"{stamp}-{_slug(self.task)}-{uuid.uuid4().hex[:6]}"
        if self.runs_dir is None:
            self.runs_dir = Path(os.getenv("BROWSE_RUNS_DIR", DEFAULT_RUNS_DIR))
        self.event("run_start", task=self.task)

    # -- events

    def event(self, kind: str, **data: Any) -> None:
        self.events.append(
            {"type": kind, "t": round(time.monotonic() - self._t0, 3), **data}
        )

    def tool_start(self, *, step: int, call_id: str, name: str, arguments: dict[str, Any]) -> None:
        self._open_tools[call_id] = time.monotonic()
        self.event("tool_start", step=step, call_id=call_id, name=name, arguments=arguments)

    def tool_end(
        self,
        *,
        step: int,
        call_id: str,
        name: str,
        content: str,
        is_error: bool = False,
        approx_tokens: int | None = None,
    ) -> None:
        started = self._open_tools.pop(call_id, time.monotonic())
        self.event(
            "tool_end",
            step=step,
            call_id=call_id,
            name=name,
            is_error=is_error,
            seconds=round(time.monotonic() - started, 3),
            approx_tokens=approx_tokens if approx_tokens is not None else max(1, len(content) // 4),
            content=content,
        )

    # -- finishing

    def finish(
        self,
        *,
        messages_json: bytes | str | None,
        stop_reason: str,
        answer: Any = None,
        error: str = "",
    ) -> Path:
        """Build the step table from the model's messages, write the file, return its path."""
        messages = _load_messages(messages_json)
        steps = _steps_from_messages(messages)
        input_tokens = sum(s["input_tokens"] for s in steps)
        output_tokens = sum(s["output_tokens"] for s in steps)
        self.event("run_end", stop_reason=stop_reason, error=error, answer=answer)
        self.summary = {
            "stop_reason": stop_reason,
            "steps": len(steps),
            "tool_calls": sum(1 for e in self.events if e["type"] == "tool_start"),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": round(self.pricing.cost(input_tokens, output_tokens), 6),
            "seconds": round(time.monotonic() - self._t0, 3),
        }
        record = {
            "format": "baseagent-run",
            "format_version": FORMAT_VERSION,
            "session": self.run_id,
            "agent": self.settings.get("agent", "browse"),
            "started_at": self.started_at.isoformat(),
            "task": self.task,
            "settings": self.settings,
            "pricing": {
                "input_per_million": self.pricing.input_per_million,
                "output_per_million": self.pricing.output_per_million,
                "source": self.pricing.source,
            },
            "summary": self.summary,
            "steps": steps,
            "events": self.events,
            "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                      "total_tokens": input_tokens + output_tokens},
            "messages": messages,
        }
        text = scrub(json.dumps(record, indent=2, ensure_ascii=False, default=str), self.secrets)
        day = self.started_at.strftime("%Y-%m-%d")
        folder = Path(self.runs_dir) / day
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{self.run_id}.json"
        self.path.write_text(text + "\n", encoding="utf-8")
        return self.path

    def summary_line(self) -> str:
        s = self.summary
        return (
            f"browse run {self.run_id}: {s.get('steps', 0)} steps, "
            f"{s.get('tool_calls', 0)} tool calls, "
            f"{s.get('input_tokens', 0):,} in / {s.get('output_tokens', 0):,} out tokens, "
            f"${s.get('cost_usd', 0):.4f}, {s.get('seconds', 0):.0f}s, {s.get('stop_reason', '?')}. "
            f"Saved {self.path}"
        )


def _load_messages(messages_json: bytes | str | None) -> list[Any]:
    if not messages_json:
        return []
    try:
        data = json.loads(messages_json)
    except (TypeError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _steps_from_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """One row per model response: tokens, seconds and the tools it called."""
    steps = []
    for message in messages:
        if not isinstance(message, dict) or message.get("kind") != "response":
            continue
        usage = message.get("usage") or {}
        parts = message.get("parts") or []
        steps.append(
            {
                "step": len(steps) + 1,
                "model": message.get("model_name"),
                "input_tokens": int(usage.get("input_tokens") or 0),
                "output_tokens": int(usage.get("output_tokens") or 0),
                "reasoning_tokens": int(usage.get("output_reasoning_tokens") or 0),
                "seconds": message.get("duration"),
                "tool_calls": [
                    p.get("tool_name") for p in parts if p.get("part_kind") == "tool-call"
                ],
                "finish_reason": message.get("finish_reason"),
            }
        )
    return steps


# ---------------------------------------------------------------------- check


def check_paths(paths: list[Path]) -> list[str]:
    """Return one problem line per run file that still holds key-like text."""
    problems = []
    for root in paths:
        files = [root] if root.is_file() else sorted(root.rglob("*.json")) if root.exists() else []
        for path in files:
            hits = find_secrets(path.read_text(encoding="utf-8", errors="replace"))
            if hits:
                problems.append(f"{path}: key-like text {', '.join(hits)}")
    return problems


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] != "check":
        print("usage: python -m agent_browse.runlog check [PATH ...]")
        return 2
    paths = [Path(p) for p in args[1:]] or [Path(os.getenv("BROWSE_RUNS_DIR", DEFAULT_RUNS_DIR))]
    problems = check_paths(paths)
    for line in problems:
        print(line)
    if problems:
        print(f"{len(problems)} run file(s) hold key-like text. Remove it before pushing.")
        return 1
    print("Run files are clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
