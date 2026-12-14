"""evals/spider/spider.py: the fixed dev / held-out split and the data lock. No real data."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("spider_data", ROOT / "evals" / "spider" / "spider.py")
spider = importlib.util.module_from_spec(SPEC)
sys.modules["spider_data"] = spider
SPEC.loader.exec_module(spider)


def examples(counts: dict[str, int], knowledge: set[str] = frozenset()) -> list[dict]:
    rows, n = [], 0
    for db, count in counts.items():
        for _ in range(count):
            n += 1
            rows.append({"instance_id": f"local{n:03d}", "db": db, "question": "q",
                         "external_knowledge": f"{db}.md" if db in knowledge else None})
    return rows


def test_split_is_by_database_deterministic_and_within_target():
    rows = examples({"a": 15, "b": 11, "c": 10, "d": 9, "e": 8, "f": 7, "g": 5, "h": 3, "i": 2, "j": 1})
    split = spider.make_split(rows, dev_target=20, seed=1)
    assert spider.make_split(rows, dev_target=20, seed=1) == split
    dev, held = split["dev"], split["held_out"]
    assert not set(dev["databases"]) & set(held["databases"])
    assert len(dev["questions"]) <= 20
    assert sorted(dev["questions"] + held["questions"]) == sorted(r["instance_id"] for r in rows)
    by_id = {r["instance_id"]: r["db"] for r in rows}
    assert {by_id[i] for i in dev["questions"]} == set(dev["databases"])


def test_the_committed_split_follows_its_rule():
    split = spider.load_split()
    dev, held = split["dev"], split["held_out"]
    assert (len(dev["questions"]), len(held["questions"])) == (45, 90)
    assert len(dev["databases"]) + len(held["databases"]) == 30
    assert not set(dev["databases"]) & set(held["databases"])
    assert not set(dev["questions"]) & set(held["questions"])
    assert split["seed"] == spider.SEED and split["dev_target"] == spider.DEV_TARGET


def test_database_names_match_their_folders():
    assert spider.key("Db-IMDB") == spider.key("DB_IMDB")
    assert spider.key("sqlite-sakila") == spider.key("SQLITE_SAKILA")


def fake_spider2(tmp_path: Path, rows: list[dict]) -> Path:
    root = tmp_path / "Spider2"
    (root / spider.QUESTIONS).parent.mkdir(parents=True)
    (root / spider.QUESTIONS).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (root / spider.DATABASES).mkdir(parents=True)
    (root / spider.DATABASES / "Db_IMDB.sqlite").write_bytes(b"SQLite format 3\0")
    (root / spider.SCHEMA_DOCS / "DB_IMDB").mkdir(parents=True)
    (root / spider.SCHEMA_DOCS / "DB_IMDB" / "DDL.csv").write_text("table,ddl\n")
    (root / spider.SCHEMA_DOCS / "other_db").mkdir(parents=True)
    (root / spider.SCHEMA_DOCS / "other_db" / "DDL.csv").write_text("x\n")
    (root / spider.DOCUMENTS).mkdir(parents=True)
    (root / spider.DOCUMENTS / "Db-IMDB.md").write_text("notes\n")
    gold = root / spider.LITE / "evaluation_suite" / "gold" / "exec_result"
    gold.mkdir(parents=True)
    (gold / "local001.csv").write_text("answer\n")
    return root


def test_the_lock_covers_what_a_run_reads_and_never_the_gold(tmp_path):
    rows = examples({"Db-IMDB": 2}, knowledge={"Db-IMDB"})
    root = fake_spider2(tmp_path, rows)
    files = [p.relative_to(root).as_posix() for p in spider.locked_files(root, rows)]
    assert files == [spider.QUESTIONS, f"{spider.DATABASES}/Db_IMDB.sqlite",
                     f"{spider.SCHEMA_DOCS}/DB_IMDB/DDL.csv", f"{spider.DOCUMENTS}/Db-IMDB.md"]
    assert not any("gold" in f or "evaluation_suite" in f for f in files)
    assert spider.missing_databases(root, rows) == []
    assert spider.missing_databases(root, examples({"chinook": 1})) == ["chinook"]


def test_data_digest_changes_with_the_contents(tmp_path):
    rows = examples({"Db-IMDB": 1})
    root = fake_spider2(tmp_path, rows)
    lock = tmp_path / "lock.json"
    hashes = spider.file_hashes(root, spider.locked_files(root, rows))
    lock.write_text(json.dumps({"files": hashes}))
    before = spider.data_digest(root, lock)
    assert before and spider.data_digest(root, lock) == before
    (root / spider.DATABASES / "Db_IMDB.sqlite").write_bytes(b"SQLite format 3\0changed")
    assert spider.data_digest(root, lock) != before
    actual = spider.file_hashes(root, spider.locked_files(root, rows))
    assert spider.compare(hashes, actual) == [f"changed: {spider.DATABASES}/Db_IMDB.sqlite"]
    assert spider.data_digest(root, tmp_path / "no-lock.json") is None
