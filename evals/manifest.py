"""What a benchmark run ran on, so that continuing it can't silently mix two setups.

Shared by the batch runners (``evals/dabstep/run.py``, and ``evals/spider/`` next). A run
records its *conditions* in ``run.json`` when it starts; ``--run <folder>`` computes them
again and refuses to continue when any differ (``differences``):

* ``code``            the repo's commit, ``-dirty-<hash>`` with uncommitted edits
* ``skills``          the ``knowledge/`` submodule's commit, marked dirty the same way
* ``data``            a hash of the benchmark files' SHA-256 list (contents, not names)
* ``agent_prompt``    a hash of the full system prompt the agent gets (skills catalog included)
* ``agent_tools``     a hash of the tool schemas it gets
* ``agent_settings``  its effective settings (model, step limit, compaction, ...)

The commit already covers prompts and tools written in code. The two agent hashes also catch
what the commit can't see: a skills catalog or a dataset list that changes the prompt.

Review I, finding 5 and review II, finding 6 (``docs/review-and-reflection-2026121{2,3}.md``).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

UNKNOWN = "unknown"


def revision(repo: Path) -> str | None:
    """``repo``'s short commit, with ``-dirty-<hash>`` when it has uncommitted changes. The
    hash covers the diff of tracked files and the untracked files outside .gitignore, so two
    different sets of edits on one commit are two revisions, and so is a new untracked file
    (a helper the code imports)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              check=True).stdout

    try:
        sha = git("rev-parse", "--short", "HEAD").strip()
        if not sha:
            return None
        diff = git("diff", "HEAD")
        untracked = git("ls-files", "--others", "--exclude-standard").split()
    except (OSError, subprocess.CalledProcessError):
        return None
    if not diff and not untracked:
        return sha
    digest = hashlib.sha256(diff.encode())
    for name in sorted(untracked):
        digest.update(name.encode())
        try:
            digest.update((repo / name).read_bytes())
        except OSError:
            pass
    return f"{sha}-dirty-{digest.hexdigest()[:8]}"


def skills_revision(root: Path) -> str | None:
    """The commit of ``root/knowledge`` (the skills submodule), if it is checked out."""
    if not (root / "knowledge" / ".git").exists():
        return None
    return revision(root / "knowledge")


def digest(value: Any) -> str:
    """A short, stable hash of a string or of JSON-able data."""
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False,
                                                         default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def sha256_file(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


async def agent_fingerprint(agent: Any) -> dict[str, Any]:
    """Hashes of what the model is given (prompt, tool schemas) and the effective settings.

    Readies the agent (``ensure_ready``: setup, skills, tools) and closes it; no model call.
    """
    try:
        await agent.ensure_ready()
        return {
            "agent_prompt": digest(agent.full_system_prompt()),
            "agent_tools": digest([tool.schema() for tool in agent.tools.values()]),
            "agent_settings": agent.settings.model_dump(mode="json"),
        }
    finally:
        await agent.close()


async def fingerprint_of(agent_class: type, settings: Any) -> dict[str, Any]:
    """``agent_fingerprint`` of a fresh ``agent_class`` in a throwaway workspace."""
    from baseagent.core.llm import ScriptedLLM
    from baseagent.core.workspace import Workspace

    with tempfile.TemporaryDirectory(prefix="manifest-") as folder:
        agent = agent_class(ScriptedLLM([]), settings, workspace=Workspace(Path(folder)),
                            session_id="manifest")
        return await agent_fingerprint(agent)


def conditions(root: Path, data: str | None, agent: dict[str, Any]) -> dict[str, Any]:
    """Everything ``differences`` compares. ``data`` is a hash of the benchmark files (or None
    when they aren't there); ``agent`` comes from ``agent_fingerprint``."""
    return {"code": revision(root) or UNKNOWN, "skills": skills_revision(root), "data": data, **agent}


def differences(recorded: dict[str, Any] | None, now: dict[str, Any]) -> tuple[list[str], list[str]]:
    """``(changes, unchecked)`` between a run's recorded conditions and the current ones.

    A change blocks continuing. Something the run had and the checkout lost (skills, data)
    is a change too. ``unchecked`` names what can't be compared: a condition the run didn't
    record (it started before this manifest), or a code revision that is unknown (no git).
    """
    if not recorded:
        return [], ["all conditions (the run started before they were recorded)"]
    changes: list[str] = []
    unchecked: list[str] = []
    for key, current in now.items():
        if key not in recorded:
            unchecked.append(key)
            continue
        before = recorded[key]
        if key == "code" and UNKNOWN in (before, current):
            unchecked.append(key)
        elif key == "agent_settings" and isinstance(before, dict) and isinstance(current, dict):
            for name in sorted(set(before) | set(current)):
                if before.get(name) != current.get(name):
                    changes.append(f"setting {name}: {before.get(name)!r} -> {current.get(name)!r}")
        elif before != current:
            changes.append(f"{key} {before or 'missing'} -> {current or 'missing'}")
    return changes, unchecked
