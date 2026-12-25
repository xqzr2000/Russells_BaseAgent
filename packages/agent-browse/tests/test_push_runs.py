import os
import subprocess

import pytest

from agent_browse.push_runs import PushError, main, push_runs


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for key, value in {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                       "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():
        monkeypatch.setenv(key, value)
    remote = tmp_path / "remote.git"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True)
    (work / "README.md").write_text("hi\n")
    git(work, "add", "README.md")
    git(work, "commit", "-q", "-m", "init")
    git(work, "remote", "add", "origin", str(remote))
    git(work, "push", "-q", "origin", "main")
    monkeypatch.chdir(work)
    return work, remote


def write_run(work, day, name, body='{"ok": true}'):
    folder = work / "runs" / "browse" / day
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(body)


def test_push_creates_then_extends_the_dated_branch(repo):
    work, remote = repo
    (work / "scratch.txt").write_text("not committed")
    write_run(work, "2026-12-27", "a.json")
    message = push_runs("2026-12-27")
    assert "Pushed 1 run files to origin/browse-runs/2026-12-27" in message
    files = git(remote, "ls-tree", "-r", "--name-only", "browse-runs/2026-12-27").splitlines()
    assert files == ["README.md", "runs/browse/2026-12-27/a.json"]

    write_run(work, "2026-12-27", "b.json")
    push_runs("2026-12-27")
    files = git(remote, "ls-tree", "-r", "--name-only", "browse-runs/2026-12-27").splitlines()
    assert "runs/browse/2026-12-27/b.json" in files
    assert git(remote, "rev-list", "--count", "browse-runs/2026-12-27") == "3"

    # The user's branch, index and files are untouched.
    assert git(work, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert git(work, "diff", "--cached", "--name-only") == ""
    assert (work / "scratch.txt").exists()
    assert "already has" in push_runs("2026-12-27")


def test_key_like_text_stops_the_push(repo):
    work, remote = repo
    write_run(work, "2026-12-27", "leak.json", '{"x": "hyi-abcdefghijk123"}')
    with pytest.raises(PushError, match="nothing pushed"):
        push_runs("2026-12-27")
    assert git(remote, "ls-remote", "--heads", str(remote), "browse-runs/2026-12-27") == ""


def test_missing_day_and_dry_run(repo, capsys):
    work, _ = repo
    assert main(["2026-01-01", "--runs-dir", "runs/browse"]) == 1
    assert "No run files" in capsys.readouterr().out
    write_run(work, "2026-12-27", "a.json")
    assert main(["2026-12-27", "--dry-run", "--runs-dir", "runs/browse"]) == 0
    assert "Would push 1 run files" in capsys.readouterr().out
