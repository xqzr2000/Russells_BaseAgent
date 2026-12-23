"""Spider 2.0-Lite, SQLite part (eval case 3): the question list, our split, and the data lock.

    uv run python evals/spider/spider.py split [--force]
    uv run python evals/spider/spider.py lock [--zip PATH]
    uv run python evals/spider/spider.py check

The benchmark lives in a clone of github.com/xlang-ai/Spider2 *next to* this repo, not in it
(``../Spider2``, or set ``SPIDER2_DIR``), with the SQLite files unzipped into
``spider2-lite/resource/databases/spider2-localdb/`` (the Google Drive link in
``spider2-lite/README.md``). Its ``evaluation_suite/gold/`` holds every answer, so nothing
the agent can reach links to that clone as a whole: the runner gives the agent the
databases and the schema and knowledge documents only.

split   Split the 135 SQLite examples into dev and held-out **by database**, so held-out
        questions come from databases the agent never saw while we iterated. The rule is fixed
        before any run: databases in a seeded random order go to dev while dev stays at or
        under 45 questions; the rest are held out. Writes ``evals/spider/split.json``; commit
        it, and never regenerate it (``--force`` only to repair a broken file, with the same
        seed and target). Needs only ``spider2-lite/spider2-lite.jsonl``.
lock    Record the SHA-256 of what a run reads (the question list, every .sqlite file, the
        schema docs of the 30 databases, the knowledge documents the questions name) and the
        Spider2 commit in ``evals/spider/data.lock.json``. ``--zip`` adds the downloaded zip's
        size and SHA-256. Commit the lock.
check   Compare the files on disk with the lock: missing, changed, or not in the lock.

Rules (docs: ``baseagent-spider-plan`` in the Claude project):
* Held-out results are reported as totals only; nobody reads held-out trajectories until the
  final write-up. Held-out runs happen at the baseline and at the end, twice each.
* The 24 gold SQL queries are not used: not in prompts, not in our prompt-writing.
* ``external_knowledge`` is given with the question, as the benchmark does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPIDER2 = Path(os.environ.get("SPIDER2_DIR") or ROOT.parent / "Spider2")
LITE = "spider2-lite"
QUESTIONS = f"{LITE}/spider2-lite.jsonl"
DATABASES = f"{LITE}/resource/databases/spider2-localdb"
SCHEMA_DOCS = f"{LITE}/resource/databases/sqlite"
DOCUMENTS = f"{LITE}/resource/documents"
# Scoring only: never linked or named anywhere the agent can reach.
GOLD = f"{LITE}/evaluation_suite/gold"
EVALUATOR = f"{LITE}/evaluation_suite/evaluate.py"

SPLIT = HERE / "split.json"
LOCK = HERE / "data.lock.json"
HELD_OUT = HERE / "held_out.json"  # when the held-out set was spent, and why
DEV_TARGET = 45
SEED = 20261214  # the day the rule was fixed


def key(db: str) -> str:
    """Database names differ in case and dashes between the questions and the folders
    (``Db-IMDB`` vs ``DB_IMDB``, ``sqlite-sakila`` vs ``SQLITE_SAKILA``)."""
    return db.lower().replace("-", "_")


def load_examples(spider2: Path = SPIDER2) -> list[dict]:
    """The SQLite examples (``local*``): instance_id, db, question, external_knowledge."""
    path = spider2 / QUESTIONS
    if not path.exists():
        raise SystemExit(f"{path} not found: clone github.com/xlang-ai/Spider2 next to this repo "
                         "or set SPIDER2_DIR.")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r["instance_id"].startswith("local")]


def make_split(examples: list[dict], dev_target: int = DEV_TARGET, seed: int = SEED) -> dict:
    """Databases in a seeded random order join dev while dev stays within ``dev_target``
    questions; every other database is held out. Deterministic for the same inputs."""
    counts: dict[str, int] = {}
    for example in examples:
        counts[example["db"]] = counts.get(example["db"], 0) + 1
    order = sorted(counts)
    random.Random(seed).shuffle(order)
    dev_dbs: list[str] = []
    size = 0
    for db in order:
        if size + counts[db] <= dev_target:
            dev_dbs.append(db)
            size += counts[db]
    held = [db for db in order if db not in dev_dbs]

    def ids(dbs: list[str]) -> list[str]:
        chosen = set(dbs)
        return sorted(e["instance_id"] for e in examples if e["db"] in chosen)

    def knowledge(dbs: list[str]) -> int:
        chosen = set(dbs)
        return sum(1 for e in examples if e["db"] in chosen and e.get("external_knowledge"))

    return {
        "rule": f"databases in random order (seed {seed}) join dev while dev has at most "
                f"{dev_target} questions; the rest are held out",
        "seed": seed, "dev_target": dev_target,
        "dev": {"databases": sorted(dev_dbs), "questions": ids(dev_dbs),
                "with_external_knowledge": knowledge(dev_dbs)},
        "held_out": {"databases": sorted(held), "questions": ids(held),
                     "with_external_knowledge": knowledge(held)},
    }


def load_split(path: Path = SPLIT) -> dict:
    return json.loads(path.read_text())


def held_out_spent(path: Path | None = None) -> str | None:
    """The date the held-out set was spent, or None while its logs must stay unread. The file is
    committed, so opening held-out is a reviewed decision, not a flag on a command."""
    path = path or HELD_OUT
    return json.loads(path.read_text()).get("spent") if path.exists() else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def locked_files(spider2: Path, examples: list[dict]) -> list[Path]:
    """Every file a run reads: the questions, the .sqlite files, the schema docs of the
    examples' databases, and the knowledge documents the examples name. Never the gold."""
    files = [spider2 / QUESTIONS]
    files += sorted((spider2 / DATABASES).glob("*.sqlite"))
    wanted = {key(e["db"]) for e in examples}
    docs = spider2 / SCHEMA_DOCS
    if docs.exists():
        for folder in sorted(p for p in docs.iterdir() if p.is_dir() and key(p.name) in wanted):
            files += sorted(p for p in folder.rglob("*") if p.is_file())
    for name in sorted({e["external_knowledge"] for e in examples if e.get("external_knowledge")}):
        files.append(spider2 / DOCUMENTS / name)
    return files


def file_hashes(spider2: Path, files: list[Path]) -> dict[str, str]:
    return {p.relative_to(spider2).as_posix(): sha256(p) for p in files if p.is_file()}


def missing_databases(spider2: Path, examples: list[dict]) -> list[str]:
    have = {key(p.stem) for p in (spider2 / DATABASES).glob("*.sqlite")}
    return sorted({e["db"] for e in examples if key(e["db"]) not in have})


def database_paths(spider2: Path = SPIDER2) -> dict[str, Path]:
    """Each database's .sqlite file, by ``key`` of its name."""
    return {key(p.stem): p for p in sorted((spider2 / DATABASES).glob("*.sqlite"))}


def schema_dirs(spider2: Path = SPIDER2) -> dict[str, Path]:
    """Each database's folder of schema docs (one JSON file per table), by ``key``."""
    docs = spider2 / SCHEMA_DOCS
    return {key(p.name): p for p in sorted(docs.iterdir()) if p.is_dir()} if docs.is_dir() else {}


def knowledge_text(name: str, spider2: Path = SPIDER2) -> str:
    """An external-knowledge document, given with its question as the benchmark does."""
    return (spider2 / DOCUMENTS / name).read_text(encoding="utf-8")


def compare(expected: dict[str, str], actual: dict[str, str]) -> list[str]:
    problems = [f"missing: {path}" for path in sorted(set(expected) - set(actual))]
    problems += [f"not in the lock: {path}" for path in sorted(set(actual) - set(expected))]
    problems += [f"changed: {path}" for path in sorted(set(expected) & set(actual))
                 if expected[path] != actual[path]]
    return problems


def spider2_commit(spider2: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(spider2), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def data_digest(spider2: Path = SPIDER2, lock_path: Path = LOCK) -> str | None:
    """One hash of the locked files as they are on disk now (the runner's ``data`` condition),
    or None without a lock or without the files."""
    if not lock_path.exists():
        return None
    lock = json.loads(lock_path.read_text())
    actual = file_hashes(spider2, [spider2 / p for p in lock["files"]])
    if not actual:
        return None
    return hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- commands

def cmd_split(force: bool) -> int:
    if SPLIT.exists() and not force:
        print(f"{SPLIT.relative_to(ROOT)} exists and is fixed: it is not regenerated.")
        return 1
    split = make_split(load_examples())
    SPLIT.write_text(json.dumps(split, indent=2) + "\n")
    for part in ("dev", "held_out"):
        p = split[part]
        print(f"{part}: {len(p['questions'])} questions over {len(p['databases'])} databases "
              f"({p['with_external_knowledge']} with external knowledge)")
    print(f"Wrote {SPLIT.relative_to(ROOT)}; commit it before any run.")
    return 0


def cmd_lock(zip_path: Path | None) -> int:
    examples = load_examples()
    missing = missing_databases(SPIDER2, examples)
    if missing:
        print(f"No .sqlite file for: {', '.join(missing)} (unzip into {DATABASES}/).")
        return 1
    files = locked_files(SPIDER2, examples)
    absent = [p.relative_to(SPIDER2).as_posix() for p in files if not p.is_file()]
    if absent:
        print("Missing: " + ", ".join(absent))
        return 1
    lock = {"repo": "xlang-ai/Spider2", "commit": spider2_commit(SPIDER2),
            "files": file_hashes(SPIDER2, files)}
    if zip_path:
        lock["zip"] = {"name": zip_path.name, "bytes": zip_path.stat().st_size, "sha256": sha256(zip_path)}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    size = sum((SPIDER2 / p).stat().st_size for p in lock["files"])
    print(f"Locked {len(lock['files'])} files ({size / 1e6:,.0f} MB) at Spider2 {lock['commit']}; "
          f"commit {LOCK.relative_to(ROOT)}.")
    return 0


def verify(spider2: Path | None = None, lock_path: Path | None = None) -> list[str]:
    """What differs between the files on disk and the lock (empty: the data matches)."""
    spider2, lock_path = spider2 or SPIDER2, lock_path or LOCK
    if not lock_path.exists():
        return ["no lock yet: run `make spider-lock` first"]
    lock = json.loads(lock_path.read_text())
    actual = file_hashes(spider2, locked_files(spider2, load_examples(spider2)))
    problems = compare(lock["files"], actual)
    commit = spider2_commit(spider2)
    if lock.get("commit") and commit != lock["commit"]:
        problems.append(f"Spider2 commit {lock['commit']} -> {commit}")
    return problems


def cmd_check() -> int:
    if not LOCK.exists():
        print("No lock yet: run `make spider-lock` first.")
        return 1
    problems = verify()
    for problem in problems:
        print(problem)
    print("Data matches the lock." if not problems else f"{len(problems)} problem(s).")
    return 0 if not problems else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser("split")
    split.add_argument("--force", action="store_true")
    lock = sub.add_parser("lock")
    lock.add_argument("--zip", type=Path)
    sub.add_parser("check")
    args = parser.parse_args(argv)
    if args.command == "split":
        return cmd_split(args.force)
    if args.command == "lock":
        return cmd_lock(args.zip)
    return cmd_check()


if __name__ == "__main__":
    sys.exit(main())
