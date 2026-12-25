import json

from agent_browse.runlog import Pricing, RunRecorder, check_paths, find_secrets, main, scrub


def test_scrub_replaces_given_keys_and_key_patterns():
    text = 'key hyi-abcdefgh1234 and sk-ABCDEFGHIJKLMNOPQRST and Bearer abcdefghijklmnopqrstuvwx "api_key": "zzz" and mysecretvalue'
    out = scrub(text, secrets=("mysecretvalue",))
    assert "hyi-abcdefgh1234" not in out and "sk-ABCDEF" not in out
    assert "Bearer abcdef" not in out and '"api_key": "zzz"' not in out
    assert "mysecretvalue" not in out
    assert find_secrets(out) == []


def test_short_secrets_are_not_used_for_replacement():
    assert scrub("the cat", secrets=("", "cat")) == "the cat"


def test_recorder_writes_dated_file_without_messages(tmp_path):
    rec = RunRecorder(task="Try a thing!", pricing=Pricing(1.0, 2.0), runs_dir=tmp_path)
    rec.tool_start(step=1, call_id="c1", name="web_search", arguments={"query": "x"})
    rec.tool_end(step=1, call_id="c1", name="web_search", content="Page: x")
    path = rec.finish(messages_json=None, stop_reason="error", error="no model")
    data = json.loads(path.read_text())
    assert path.parent.name == rec.started_at.strftime("%Y-%m-%d")
    assert "try-a-thing" in rec.run_id
    assert data["summary"] == {**data["summary"], "stop_reason": "error", "steps": 0, "tool_calls": 1, "cost_usd": 0.0}
    assert data["steps"] == [] and data["messages"] == []


def test_check_command_flags_key_like_text(tmp_path, capsys):
    day = tmp_path / "2026-12-27"
    day.mkdir()
    (day / "clean.json").write_text('{"ok": true}')
    assert main(["check", str(tmp_path)]) == 0
    (day / "leak.json").write_text('{"x": "hyi-abcdefghijk123"}')
    assert main(["check", str(tmp_path)]) == 1
    assert "leak.json" in capsys.readouterr().out
    assert len(check_paths([tmp_path])) == 1


def test_check_command_accepts_a_missing_folder(tmp_path):
    assert main(["check", str(tmp_path / "none")]) == 0
    assert main([]) == 2
