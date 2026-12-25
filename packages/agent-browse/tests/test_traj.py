from agent_browse.runlog import Pricing, RunRecorder
from agent_browse.traj import load_runs, main, report


def make_run(root, query, stop="answered", snapshot="Page: x\n" * 40, error_tool=False):
    rec = RunRecorder(task=f"Research {query}", settings={"search_query": query, "model": "glm-5.3-flash"},
                      pricing=Pricing(0.15, 0.50), runs_dir=root)
    rec.tool_start(step=1, call_id="a", name="web_search", arguments={"query": query})
    rec.tool_end(step=1, call_id="a", name="web_search", content=snapshot)
    if error_tool:
        rec.tool_start(step=2, call_id="b", name="click", arguments={"ref": 9})
        rec.tool_end(step=2, call_id="b", name="click", content="Error: Element [9] is not in the latest snapshot.", is_error=True)
    messages = b'[{"kind":"response","usage":{"input_tokens":1000,"output_tokens":200},"parts":[{"part_kind":"tool-call","tool_name":"web_search"}]}]'
    rec.finish(messages_json=messages, stop_reason=stop,
               answer={"summary": "s", "sources": ["u1", "u2"], "kept_sources": ["u1"]} if stop == "answered" else None,
               error="" if stop == "answered" else "limit")
    return rec


def test_report_lists_each_run_and_totals(tmp_path):
    make_run(tmp_path, "Acme X1")
    make_run(tmp_path, "Sony XM6", stop="step_cap", error_tool=True)
    text = report([tmp_path])
    assert "2 runs (1 answered, 1 step_cap)" in text
    assert "| Acme X1 | answered | 1 | 1 | 1,000 | 200 |" in text
    assert "1/2" in text  # sources kept / claimed
    assert "Sony XM6: Error: Element [9]" in text
    assert "Sony XM6: run stopped: limit" in text


def test_compare_matches_runs_by_query(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    make_run(a, "Acme X1", stop="step_cap")
    make_run(b, "Acme X1")
    make_run(b, "Only in b")
    text = report([a, b])
    comparison = text[text.index(f"## {a} vs {b}"):]
    assert "| Acme X1 | step_cap -> answered |" in comparison
    # "Only in b" is listed in its own batch, not in the comparison.
    assert "Only in b" in text[: text.index(f"## {a} vs {b}")]
    assert "Only in b" not in comparison


def test_load_runs_and_cli_out(tmp_path, capsys):
    make_run(tmp_path, "Acme X1")
    assert len(load_runs([tmp_path])) == 1
    out = tmp_path / "report.md"
    assert main([str(tmp_path), "--out", str(out)]) == 0
    assert out.read_text().startswith("# Browsing run report")
    assert "Acme X1" in capsys.readouterr().out


def test_empty_folder(tmp_path):
    assert "No run files found." in report([tmp_path])
