"""Push a day's browsing run logs to a ``browse-runs/<date>`` branch for review.

    python -m agent_browse.push_runs              # today's runs (UTC)
    python -m agent_browse.push_runs 2026-12-27   # another day
    python -m agent_browse.push_runs --dry-run    # show what would go, push nothing

It commits only ``runs/browse/<date>/*.json`` onto that branch (starting it from
``origin/main`` the first time, adding to it after that) and pushes it. Your
checked-out branch, working tree and staged files are not touched, so you can
push mid-session and keep chatting.

Before anything is committed, every file must pass the key check
(``python -m agent_browse.runlog check``). A file that fails stops the push.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from agent_browse.runlog import DEFAULT_RUNS_DIR, check_paths


class PushError(RuntimeError):
    pass


def _git(*args: str, env: dict[str, str] | None = None, check: bool = True) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, env=env)
    if check and result.returncode != 0:
        raise PushError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def push_runs(day: str, *, runs_dir: Path = Path(DEFAULT_RUNS_DIR), remote: str = "origin",
              base: str = "main", dry_run: bool = False) -> str:
    folder = runs_dir / day
    files = sorted(folder.glob("*.json"))
    if not files:
        raise PushError(f"No run files in {folder}.")
    problems = check_paths(files)
    if problems:
        raise PushError("Key-like text found, nothing pushed:\n" + "\n".join(problems))

    branch = f"browse-runs/{day}"
    if dry_run:
        return f"Would push {len(files)} run files to {remote}/{branch}."

    _git("fetch", remote, base)
    has_branch = bool(_git("ls-remote", "--heads", remote, branch))
    if has_branch:
        _git("fetch", remote, f"+refs/heads/{branch}:refs/remotes/{remote}/{branch}")
        parent = f"{remote}/{branch}"
    else:
        parent = f"{remote}/{base}"
    parent_sha = _git("rev-parse", parent)

    # Build the commit in a scratch index, so the user's own index and files stay as they are.
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
        _git("read-tree", parent_sha, env=env)
        _git("add", "--force", "--", *[str(f) for f in files], env=env)
        tree = _git("write-tree", env=env)
    if tree == _git("rev-parse", f"{parent_sha}^{{tree}}"):
        return f"{remote}/{branch} already has these {len(files)} run files."
    message = f"Add {len(files)} browsing run logs for {day}"
    commit = _git("commit-tree", tree, "-p", parent_sha, "-m", message)
    _git("push", remote, f"{commit}:refs/heads/{branch}")
    return f"Pushed {len(files)} run files to {remote}/{branch} ({commit[:7]})."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Push a day's run logs for review.")
    parser.add_argument("day", nargs="?", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    parser.add_argument("--runs-dir", type=Path, default=Path(os.getenv("BROWSE_RUNS_DIR", DEFAULT_RUNS_DIR)))
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        print(push_runs(args.day, runs_dir=args.runs_dir, remote=args.remote, dry_run=args.dry_run))
    except PushError as exc:
        print(f"push_runs: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
