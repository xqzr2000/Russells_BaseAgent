"""Spider rounds: a version's repeat dev runs, compared and handed to review.

    uv run python evals/spider/rounds.py check                 # before a round: clean tree, pinned skills, locked data
    uv run python evals/spider/rounds.py list v1               # the finished dev runs of round v1
    uv run python evals/spider/rounds.py compare v1 v2         # round against round, question by question
    uv run python evals/spider/rounds.py bundle v1 [--repo ../jack-knows-it-all] [--no-push]
    uv run python evals/spider/rounds.py compare v1 final --held-out   # the held-out runs of two rounds

**A round** is one version run several times on dev with nothing changed between the runs
(four since v1: docs ``baseagent-spider-plan``). Its runs are the finished, full dev runs whose
tag is the round's name plus at most one letter: round ``v1`` is v1, v1r, v1c, v1d; round
``v2`` is v2a ... v2d (``make spider-round TAG=v2``). ``v10`` is not part of ``v1``.

**compare** pairs two rounds by question: each question's pass rate (right in k of n runs)
in each round, the questions that moved, and whether the mean score moved beyond noise. The
noise is computed from the pass rates, treating each question as a coin with its round's
pass rate: a round's mean varies by ``sum p(1-p) / (n - 1)``. (n - 1, not n: a pass rate estimated
from a few runs understates its own spread. Up to Spider v4 this divided by n, a threshold about
13% too small with four runs and 29% with two.) The gain is beyond noise when it is more than
twice the standard error of the difference (about 95%). One run has no measurable noise, so a
comparison with one says so instead of calling every difference real. A Wilcoxon signed-rank
test on the per-question pass-rate changes is printed too. On held-out runs that aren't spent
only totals and counts are printed, no question.

**bundle** copies a round into the skills repo for review, as ``eval-runs/spider/<round>/``
on a branch ``runs/spider-<round>``, and pushes it (Russell merges it like a PR). It holds
the trajectory report, each run's small files (run.json, summary, results, scores, submitted
SQL and tables) and the logs of the questions not right in every run, without the model's
encrypted reasoning (a third of a log, and unreadable). The report's health summary covers all
the logs. It is never written into BaseAgent's ``knowledge/`` submodule (that would move the
skills a run records). A held-out round (``--held-out``) is taken only once the held-out set is
spent (``held_out.json``), and goes into ``<round>-held-out/``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import health  # noqa: E402
import spider  # noqa: E402
import trajectories as traj  # noqa: E402

ROOT = HERE.parents[1]
KNOWLEDGE_REPO = ROOT.parent / "jack-knows-it-all"
BUNDLE_DIR = "eval-runs/spider"
MAX_TABLE_BYTES = 1_000_000  # a submitted table bigger than this is left out of the bundle


# ---------------------------------------------------------------- finding a round

def round_tag(name: str) -> re.Pattern:
    return re.compile(rf"^{re.escape(name)}[a-z]?$")


def find_round(name: str, runs_root: Path | None = None, split: str = "dev",
               partial: bool = False) -> list[Path]:
    """The finished, full runs of round ``name`` on ``split``, oldest first. ``partial`` also takes
    runs on some questions only (a rerun after a crash, a smoke run)."""
    root = runs_root or traj.RUNS
    pattern = round_tag(name)
    found = []
    for meta_path in sorted(root.glob("*/run.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("split") != split or not pattern.match(meta.get("tag", "")):
            continue
        if not partial and (meta.get("tasks") or meta.get("limit")):
            continue  # a run on some questions
        if traj.load_run(meta_path.parent).finished:
            found.append(meta_path.parent)
    return found


def load_round(name: str, runs_root: Path | None = None, split: str = "dev",
               partial: bool = False) -> list[traj.Run]:
    runs = [traj.load_run(p) for p in find_round(name, runs_root, split, partial)]
    if not runs:
        raise SystemExit(f"No finished {split} run of round {name} in {runs_root or traj.RUNS}.")
    return runs


# ---------------------------------------------------------------- comparing rounds

def rates(runs: list[traj.Run]) -> dict[str, float]:
    """Each question's pass rate (0..1) over the round's runs."""
    ids = traj.question_ids(runs)
    return {i: sum(r.scores.get(i, 0) for r in runs) / len(runs) for i in ids}


def mean_variance(p: dict[str, float], n: int) -> float:
    """Variance of the round's mean score, each question a coin with its pass rate, estimated from
    ``n`` runs. Infinite for one run: its spread can't be known."""
    return sum(x * (1 - x) for x in p.values()) / (n - 1) if n > 1 else math.inf


def compare(a: list[traj.Run], b: list[traj.Run]) -> dict:
    pa, pb = rates(a), rates(b)
    ids = sorted(set(pa) & set(pb))
    mean_a = sum(r.score for r in a) / len(a)
    mean_b = sum(r.score for r in b) / len(b)
    se = math.sqrt(mean_variance({i: pa[i] for i in ids}, len(a)) + mean_variance({i: pb[i] for i in ids}, len(b)))
    diff = mean_b - mean_a
    moved = [(i, pa[i], pb[i]) for i in ids if pa[i] != pb[i]]
    result = {
        "a": {"runs": [r.name for r in a], "scores": [r.score for r in a], "mean": round(mean_a, 2)},
        "b": {"runs": [r.name for r in b], "scores": [r.score for r in b], "mean": round(mean_b, 2)},
        "questions": len(ids), "difference": round(diff, 2),
        "noise_se": round(se, 2) if math.isfinite(se) else None,
        "threshold": round(2 * se, 2) if math.isfinite(se) else None,
        "beyond_noise": bool(se > 0 and abs(diff) > 2 * se) or (se == 0 and diff != 0),
        "gained": [(i, x, y) for i, x, y in moved if y > x],
        "lost": [(i, x, y) for i, x, y in moved if y < x],
        "wilcoxon_p": None,
    }
    changes = [pb[i] - pa[i] for i in ids if pb[i] != pa[i]]
    if changes:
        try:
            from scipy.stats import wilcoxon
            result["wilcoxon_p"] = round(float(wilcoxon(changes).pvalue), 4)
        except (ImportError, ValueError):
            pass
    return result


def compare_text(name_a: str, name_b: str, c: dict, details: bool = True) -> str:
    """``details=False`` (held-out, not spent) counts the questions that moved without naming them."""
    na, nb = len(c["a"]["runs"]), len(c["b"]["runs"])

    def rate(x: float, n: int) -> str:
        return f"{round(x * n)}/{n}"

    lines = [f"{name_a}: {c['a']['scores']} mean {c['a']['mean']} ({na} runs)",
             f"{name_b}: {c['b']['scores']} mean {c['b']['mean']} ({nb} runs)",
             f"Difference {c['difference']:+} of {c['questions']} questions; "
             + ("noise unknown: a round needs at least two runs" if c["threshold"] is None else
                f"noise (SE) {c['noise_se']}, threshold ±{c['threshold']}: "
                f"{'BEYOND' if c['beyond_noise'] else 'within'} noise")
             + (f"; Wilcoxon p = {c['wilcoxon_p']}" if c["wilcoxon_p"] is not None else "")]
    if not details:
        return "\n".join([*lines, f"Questions better: {len(c['gained'])}, worse: {len(c['lost'])}"])
    for label, items in (("Gained", c["gained"]), ("Lost", c["lost"])):
        lines.append(f"{label} ({len(items)}): " + (", ".join(
            f"{i} {rate(x, na)}→{rate(y, nb)}" for i, x, y in items) or "none"))
    return "\n".join(lines)


# ---------------------------------------------------------------- before a round

def git(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def check(root: Path = ROOT) -> list[str]:
    """What would make a round's runs not one version's repeats. Empty means go."""
    problems = []
    status = git("status", "--porcelain", "--untracked-files=no", cwd=root)
    if status.returncode == 0 and status.stdout.strip():
        problems.append("uncommitted changes in BaseAgent (commit or stash them):\n    "
                        + status.stdout.strip().replace("\n", "\n    "))
    sub = git("submodule", "status", "knowledge", cwd=root)
    line = sub.stdout.strip()
    if line.startswith("+"):
        problems.append("knowledge/ is not at the commit BaseAgent pins: git submodule update --init knowledge")
    elif line.startswith("U"):
        problems.append("knowledge/ has a merge conflict")
    problems += [f"data: {p}" for p in spider.verify()[:5]]
    return problems


# ---------------------------------------------------------------- bundling a round for review

def readable(value):
    """A log without the model's encrypted reasoning, which only the API can use."""
    if isinstance(value, dict):
        return {k: readable(v) for k, v in value.items() if k != "encrypted_content"}
    return [readable(v) for v in value] if isinstance(value, list) else value


def copy_run(run: traj.Run, dest: Path, logs_for: set[str]) -> list[str]:
    """Copy one run's small files and the logs of ``logs_for``. Returns what was left out."""
    left_out = []
    dest.mkdir(parents=True)
    for name in ("run.json", "summary.json", "results.jsonl", "scores.jsonl"):
        if (run.path / name).exists():
            shutil.copy2(run.path / name, dest / name)
    if (run.path / "sql").is_dir():
        shutil.copytree(run.path / "sql", dest / "sql")
    if (run.path / "exec_result").is_dir():
        (dest / "exec_result").mkdir()
        for table in sorted((run.path / "exec_result").glob("*.csv")):
            if table.stat().st_size > MAX_TABLE_BYTES:
                left_out.append(f"{run.name}/exec_result/{table.name} ({table.stat().st_size:,} bytes)")
            else:
                shutil.copy2(table, dest / "exec_result" / table.name)
    (dest / "logs").mkdir()
    for iid in sorted(logs_for):
        for log in sorted((run.path / "logs").glob(f"{iid}.*.json")):
            content = readable(json.loads(log.read_text(encoding="utf-8")))
            (dest / "logs" / log.name).write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    return left_out


def round_record(name: str, runs: list[traj.Run]) -> dict:
    p = rates(runs)
    return {
        "round": name, "split": runs[0].split,
        "runs": [{"name": r.name, "tag": r.tag, "model": r.model, "code": r.code,
                  "score": r.score, "cost": round(r.cost, 4)} for r in runs],
        "pass_rate": {i: f"{round(x * len(runs))}/{len(runs)}" for i, x in sorted(p.items())},
    }


def write_bundle(name: str, runs: list[traj.Run], dest: Path, spider2: Path) -> list[str]:
    """Write a round's review bundle into ``dest`` (which must not exist)."""
    traj.may_read(runs)
    p = rates(runs)
    not_always = {i for i, x in p.items() if x < 1}
    dest.mkdir(parents=True)
    (dest / "trajectories.md").write_text(traj.report(runs, spider2), encoding="utf-8")
    (dest / "round.json").write_text(json.dumps(round_record(name, runs), indent=2) + "\n")
    left_out = []
    for run in runs:
        left_out += copy_run(run, dest / run.name, not_always)
    return left_out


def is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def bundle(name: str, repo: Path, push: bool = True, runs_root: Path | None = None,
           spider2: Path | None = None, split: str = "dev", partial: bool = False) -> str:
    """Bundle round ``name`` into ``repo`` on branch ``runs/spider-<name>``; push unless told not to."""
    runs = load_round(name, runs_root, split, partial)
    traj.may_read(runs)
    if split != "dev":
        name = f"{name}-held-out"
    if is_inside(repo, ROOT):
        raise SystemExit(f"Refused: {repo} is inside BaseAgent (the knowledge/ submodule?). Use a separate "
                         "clone: git clone https://github.com/xqzr2000/jack-knows-it-all ../jack-knows-it-all")
    if not (repo / ".git").exists():
        raise SystemExit(f"{repo} is not a git clone. Clone it: "
                         f"git clone https://github.com/xqzr2000/jack-knows-it-all {repo}")
    origin = git("remote", "get-url", "origin", cwd=repo).stdout.strip()
    if "jack-knows-it-all" not in origin:
        raise SystemExit(f"{repo} is a clone of {origin or '?'}, not jack-knows-it-all.")
    if git("status", "--porcelain", cwd=repo).stdout.strip():
        raise SystemExit(f"{repo} has uncommitted changes: commit or stash them first.")
    branch = f"runs/spider-{name}"
    start = git("rev-parse", "--abbrev-ref", "HEAD", cwd=repo).stdout.strip() or "main"
    fetched = git("fetch", "origin", "main", cwd=repo)
    base = "origin/main" if fetched.returncode == 0 else "HEAD"
    made = git("checkout", "-B", branch, base, cwd=repo)
    if made.returncode != 0:
        raise SystemExit(f"Couldn't make branch {branch}: {made.stderr.strip()}")
    try:
        dest = repo / BUNDLE_DIR / name
        if dest.exists():
            shutil.rmtree(dest)  # a re-bundle of the same round replaces it on this branch
        try:
            left_out = write_bundle(name, runs, dest, spider2 or spider.SPIDER2)
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)  # no half-written bundle left in the clone
            raise
        git("add", BUNDLE_DIR, cwd=repo)
        scores = ", ".join(str(r.score) for r in runs)
        message = f"Spider round {name}: {len(runs)} {split.replace('_', '-')} runs (scores {scores})"
        committed = git("commit", "-m", message, cwd=repo)
        if committed.returncode != 0 and "nothing to commit" not in committed.stdout + committed.stderr:
            raise SystemExit(f"Commit failed: {committed.stderr.strip() or committed.stdout.strip()}")
        lines = [f"Bundled round {name} ({len(runs)} runs) into {dest} on branch {branch}.",
                 health.verdict(health.health(runs))]
        lines += [f"  left out (too big): {x}" for x in left_out]
        if push:
            pushed = git("push", "-u", "origin", branch, "--force-with-lease", cwd=repo)
            if pushed.returncode != 0:
                lines.append("Push failed:\n  " + pushed.stderr.strip().replace("\n", "\n  ") +
                             "\nIf it is a permission error, the Codespace's token may only read jack-knows-it-all: "
                             "see evals/spider/README.md (Pushing a round). The commit is kept on "
                             f"{branch}; push it with: git -C {repo} push -u origin {branch}")
            else:
                lines.append(f"Pushed. Open the PR: https://github.com/xqzr2000/jack-knows-it-all/compare/main...{branch}?expand=1")
        return "\n".join(lines)
    finally:
        git("checkout", start, cwd=repo)


# ---------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Spider rounds: check, list, compare, bundle.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="before a round: clean tree, pinned skills, locked data")
    p_list = sub.add_parser("list", help="the finished dev runs of a round")
    p_list.add_argument("name")
    p_cmp = sub.add_parser("compare", help="round A against round B, question by question")
    p_cmp.add_argument("a")
    p_cmp.add_argument("b")
    p_bun = sub.add_parser("bundle", help="copy a round into jack-knows-it-all for review and push it")
    p_bun.add_argument("name")
    p_bun.add_argument("--repo", type=Path, default=KNOWLEDGE_REPO)
    p_bun.add_argument("--no-push", action="store_true")
    for p in (p_list, p_cmp, p_bun):
        p.add_argument("--held-out", action="store_true", help="the held-out runs instead of the dev runs")
    for p in (p_list, p_bun):
        p.add_argument("--partial", action="store_true", help="also runs on some questions only (a rerun)")
    args = parser.parse_args(argv)
    split = "held_out" if getattr(args, "held_out", False) else "dev"

    if args.cmd == "check":
        problems = check()
        if problems:
            print("Not ready for a round:\n  " + "\n  ".join(problems))
            return 2
        print("Ready: clean tree, pinned skills, data matches the lock.")
        return 0
    if args.cmd == "list":
        runs = load_round(args.name, split=split, partial=args.partial)
        for r in runs:
            print(f"{r.name:<32} {r.model:<12} code {r.code:<10} {r.score}/{len(r.scores)}")
        return 0
    if args.cmd == "compare":
        print(compare_text(args.a, args.b, compare(load_round(args.a, split=split), load_round(args.b, split=split)),
                           details=split == "dev" or bool(spider.held_out_spent())))
        return 0
    print(bundle(args.name, args.repo.resolve(), push=not args.no_push, split=split, partial=args.partial))
    return 0


if __name__ == "__main__":
    sys.exit(main())
