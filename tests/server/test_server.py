"""API tests: sessions, SSE streaming, settings, using a scripted model."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import threading
import time

import httpx
import uvicorn
from fastapi.testclient import TestClient

from baseagent.core.llm import FAKE_MODEL, FakeLLM, ScriptedLLM
from baseagent.server.app import create_app


def parse_sse(text: str) -> list[dict]:
    events = []
    for block in text.strip().split("\n\n"):
        data = [line[6:] for line in block.splitlines() if line.startswith("data: ")]
        if data:
            events.append(json.loads("".join(data)))
    return events


def client_with(llm, tmp_path) -> TestClient:
    return TestClient(create_app(llm=llm, log_dir=tmp_path, workspace_dir=tmp_path / "workspace"))


def test_agents_and_config(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-6.2-sol")  # ignored without a key
    with client_with(FakeLLM(), tmp_path) as client:
        agents = client.get("/api/agents").json()
        assert any(a["name"] == "general" for a in agents)
        config = client.get("/api/config").json()
        assert config["openai_key_configured"] is False and config["default_model"] == FAKE_MODEL
        assert config["default_agent"] == "coordinator"
        assert {"coordinator", "data_science"} <= {a["name"] for a in agents}
        # A viewer sees one data analyst: the lesson agent has the same name and no entry of its own.
        analysts = {a["name"]: a["listed"] for a in agents if a["title"] == "Data analyst"}
        assert analysts == {"analyst": True, "analyst_lesson": False}


def test_gpt6_options_and_default(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    with client_with(FakeLLM(), tmp_path) as client:
        config = client.get("/api/config").json()
        assert config["suggested_models"] == ["gpt-6-luna", "gpt-6.2-sol", "gpt-6.2-astra"]
        assert config["default_model"] == "gpt-6-luna"
        assert all(a["default_settings"]["model"] == "gpt-6-luna" for a in client.get("/api/agents").json())
        assert client.post("/api/sessions", json={}).json()["settings"]["model"] == "gpt-6-luna"

        monkeypatch.setenv("OPENAI_MODEL", "gpt-6.2-sol")
        assert client.get("/api/config").json()["default_model"] == "gpt-6.2-sol"
        assert client.post("/api/sessions", json={}).json()["settings"]["model"] == "gpt-6.2-sol"

        monkeypatch.setenv("OPENAI_MODEL", "gpt-5-mini")  # not a GPT-6 model: ignored
        assert client.get("/api/config").json()["default_model"] == "gpt-6-luna"
        assert client.post("/api/sessions", json={}).json()["settings"]["model"] == "gpt-6-luna"


def test_only_gpt6_models_are_accepted(tmp_path):
    with client_with(FakeLLM(), tmp_path) as client:
        refused = client.post("/api/sessions", json={"settings": {"model": "gpt-5-mini"}})
        assert refused.status_code == 422 and "only gpt-6-luna" in refused.text
        sid = client.post("/api/sessions", json={"settings": {"model": FAKE_MODEL}}).json()["id"]
        assert client.patch(f"/api/sessions/{sid}/settings", json={"model": "gpt-4.1"}).status_code == 422
        assert client.get(f"/api/sessions/{sid}").json()["settings"]["model"] == FAKE_MODEL


def test_chat_turn_streams_events_and_persists(tmp_path):
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "calculator", "arguments": json.dumps({"expression": "6*7"})}}]},
        {"content": "It is **42**."},
    ])
    with client_with(llm, tmp_path) as client:
        session = client.post("/api/sessions", json={"agent": "general",
                                                     "settings": {"model": "gpt-6-luna"}}).json()
        response = client.post(f"/api/sessions/{session['id']}/messages", json={"content": "6 times 7?"})
        assert response.headers["content-type"].startswith("text/event-stream")
        events = parse_sse(response.text)
        types = [e["type"] for e in events]
        assert types[0] == "turn_start" and types[-1] == "turn_end"
        assert next(e for e in events if e["type"] == "tool_end")["content"] == "42"
        assert events[-1]["final_text"] == "It is **42**."

        detail = client.get(f"/api/sessions/{session['id']}").json()
        assert detail["settings"]["model"] == "gpt-6-luna"
        assert [e["type"] for e in detail["events"]][-1] == "turn_end"
        assert (tmp_path / f"{session['id']}.json").is_file()
        assert client.get("/api/sessions").json()[0]["title"] == "6 times 7?"


def test_settings_patch_switches_model(tmp_path):
    with client_with(FakeLLM(), tmp_path) as client:
        sid = client.post("/api/sessions", json={"agent": "general"}).json()["id"]
        updated = client.patch(f"/api/sessions/{sid}/settings",
                               json={"model": "gpt-6.2-astra", "reasoning_effort": "low", "max_steps": 5}).json()
        assert updated["model"] == "gpt-6.2-astra" and updated["reasoning_effort"] == "low"
        assert client.patch(f"/api/sessions/{sid}/settings", json={"bogus": 1}).status_code == 422
        assert client.post("/api/sessions", json={"agent": "nope"}).status_code == 404


def test_fake_model_end_to_end(tmp_path):
    with client_with(FakeLLM(), tmp_path) as client:
        sid = client.post("/api/sessions", json={"agent": "general",
                                                 "settings": {"model": FAKE_MODEL}}).json()["id"]
        events = parse_sse(client.post(f"/api/sessions/{sid}/messages",
                                       json={"content": "what is 2+2*10"}).text)
        assert "22" in events[-1]["final_text"]
        assert any(e["type"] == "text_delta" for e in events)


CSV = "name,kind,age\nRex,dog,3\nTom,cat,\nRex,dog,3\n"


def test_upload_eda_and_download_notebook(tmp_path):
    """The chat-room flow offline: drop a CSV, ask for EDA, download the notebook."""
    import nbformat

    with client_with(FakeLLM(), tmp_path) as client:
        sid = client.post("/api/sessions", json={"settings": {"model": FAKE_MODEL}}).json()["id"]
        uploaded = client.put(f"/api/sessions/{sid}/files/my pets.csv", content=CSV.encode()).json()
        assert uploaded == {"name": "my_pets.csv", "path": "data/my_pets.csv", "size": len(CSV)}

        events = parse_sse(client.post(f"/api/sessions/{sid}/messages", json={
            "content": "do EDA on it", "files": [uploaded["path"]]}).text)
        start = events[0]
        assert start["agent"] == "coordinator"
        assert start["user_message"] == "do EDA on it\n\nAttached file: data/my_pets.csv"
        delegate = next(e for e in events if e["type"] == "tool_end" and e["name"] == "delegate")
        assert not delegate["is_error"], delegate["content"]
        assert "Rows: 3  Columns: 3  Duplicate rows: 1" in delegate["content"]
        notebook = delegate["attachments"][0]
        assert notebook["url"] == f"/api/sessions/{sid}/files/my_pets_eda.ipynb"
        assert any(e["type"] == "tool_progress" for e in events)
        assert events[-1]["type"] == "turn_end" and events[-1]["stop_reason"] == "final"
        assert client.get("/api/sessions").json()[0]["title"] == "do EDA on it"

        response = client.get(notebook["url"])
        assert response.status_code == 200
        assert 'attachment; filename="my_pets_eda.ipynb"' in response.headers["content-disposition"]
        nb = nbformat.reads(response.text, as_version=4)
        nbformat.validate(nb)
        assert any("pd.read_csv('data/my_pets.csv')" in c.source for c in nb.cells)
        assert (tmp_path / f"{sid}.data_science.json").is_file()  # the specialist's own log


def test_file_endpoints_reject_bad_input(tmp_path):
    with client_with(FakeLLM(), tmp_path) as client:
        sid = client.post("/api/sessions", json={"agent": "general"}).json()["id"]
        assert client.put(f"/api/sessions/{sid}/files/run.exe", content=b"MZ").status_code == 415
        assert client.put(f"/api/sessions/{sid}/files/main.py", content=b"print(1)").status_code == 415  # data files only
        assert client.put(f"/api/sessions/{sid}/files/empty.csv", content=b"").status_code == 422
        # uploads can't escape data/: "/" never reaches the handler, other names are flattened
        assert client.put(f"/api/sessions/{sid}/files/..%2F..%2Fx.csv", content=b"a\n1\n").status_code == 405
        escaped = client.put(f"/api/sessions/{sid}/files/..%5C..%5Cx.csv", content=b"a\n1\n").json()
        assert escaped["path"] == "data/x.csv"
        assert not list(tmp_path.glob("**/x.csv"))[1:]  # exactly one copy, inside data/
        (tmp_path / "secret.txt").write_text("secret")
        for traversal in ("..%2F..%2F..%2Fsecret.txt", "%2E%2E/%2E%2E/%2E%2E/secret.txt"):
            assert client.get(f"/api/sessions/{sid}/files/{traversal}").status_code == 404
        assert client.get(f"/api/sessions/{sid}/files/data/missing.csv").status_code == 404
        assert client.get(f"/api/sessions/{sid}/files/data/x.csv").status_code == 200
        missing = client.post(f"/api/sessions/{sid}/messages",
                              json={"content": "hi", "files": ["data/nope.csv"]})
        assert missing.status_code == 422 and "not found" in missing.json()["detail"]
        outside = client.post(f"/api/sessions/{sid}/messages",
                              json={"content": "hi", "files": ["../../secret.csv"]})
        assert outside.status_code == 422
        assert client.put("/api/sessions/nope/files/a.csv", content=b"a").status_code == 404


def test_health_boot_id_identifies_the_server_run(tmp_path):
    """The UI compares boot ids to tell that a restarted server has lost its chats."""
    first = client_with(None, tmp_path / "a")
    again = first.get("/api/health").json()
    assert first.get("/api/health").json() == again and again["ok"] is True
    assert len(again["boot_id"]) == 32
    other = client_with(None, tmp_path / "b").get("/api/health").json()
    assert other["boot_id"] != again["boot_id"]



class GatedLLM(ScriptedLLM):
    """A scripted model that waits until the test opens the gate before answering."""

    def __init__(self, script):
        super().__init__(script)
        self.gate = threading.Event()

    async def chat(self, messages, settings, tools=None, on_text=None):
        while not self.gate.is_set():
            await asyncio.sleep(0.01)
        return await super().chat(messages, settings, tools, on_text)


@contextlib.contextmanager
def live_server(llm, tmp_path):
    """The app on a real local port: TestClient buffers whole responses, so it can't drop a stream."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = create_app(llm=llm, log_dir=tmp_path, workspace_dir=tmp_path / "workspace")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(500):
            if server.started:
                break
            time.sleep(0.01)
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5) as client:
            yield client
    finally:
        llm.gate.set()
        server.should_exit = True
        thread.join(5)


def start_and_drop(client) -> str:
    """Send a message, read the first event, then close the connection like a tab going away."""
    session = client.post("/api/sessions", json={"agent": "general", "settings": {"model": "gpt-6-luna"}}).json()
    url = f"/api/sessions/{session['id']}"
    with client.stream("POST", f"{url}/messages", json={"content": "a long task"}) as response:
        next(response.iter_lines())
    return url


def wait_until_idle(client, url) -> dict:
    for _ in range(300):
        detail = client.get(url).json()
        if not detail["busy"]:
            return detail
        time.sleep(0.02)
    raise AssertionError("the turn never ended")


def test_dropped_stream_does_not_cancel_the_turn(tmp_path):
    llm = GatedLLM([{"content": "Done after the tab came back."}])
    with live_server(llm, tmp_path) as client:
        url = start_and_drop(client)
        time.sleep(0.2)  # give the server time to notice the closed connection
        assert client.get(url).json()["busy"] is True
        llm.gate.set()
        detail = wait_until_idle(client, url)
        assert detail["events"][-1]["type"] == "turn_end"
        assert detail["events"][-1]["final_text"] == "Done after the tab came back."


def test_stop_still_cancels_a_running_turn(tmp_path):
    llm = GatedLLM([{"content": "never sent"}])
    with live_server(llm, tmp_path) as client:
        url = start_and_drop(client)
        assert client.post(f"{url}/stop").json()["stopped"] is True
        wait_until_idle(client, url)
        assert llm.script  # the model was never asked to answer
