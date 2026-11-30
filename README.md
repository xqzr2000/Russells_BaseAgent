# Russell's BaseAgent

A small [ReAct](https://arxiv.org/pdf/2210.03629) agent framework in Python, designed to be subclassed into specialized agents, with a web chat room to try them in.

```python
class YourAgent(BaseAgent):
    # your tools, instructions, and domain magic
```

It grew out of the [CMU 11-768 AI Agents assignment](https://www.cmu-agents.com/#/assignments) and borrows ideas from [smolagents](https://github.com/huggingface/smolagents) (typed tools, small core), [OpenManus](https://github.com/FoundationAgents/OpenManus) (agent state, cleanup), and [Microsoft Agent Framework](https://github.com/microsoft/agent-framework) (composition, events for a dev UI).

**Where it's going:** Jack, the coordinator, will represent me to recruiters at a public URL by summer 2027. The data scientist behind him is being built task by task on real data-science work: a Kaggle competition, then the DABStep and Spider 2.0 benchmarks. See the [roadmap](docs/roadmap.md) and the [showcase](showcase/).

## What does `BaseAgent` do?

`BaseAgent` is the shared runtime, so a specialized agent only describes what makes it different: its instructions, its tools and its domain behaviour. The base class handles the conversation loop, LLM calls, tool calling and validation, memory and long-context compaction, event streaming, step limits, usage tracking and logging.

This is the shape of the real data scientist in [`agents/data_science/agent.py`](src/baseagent/agents/data_science/agent.py):

```python
@register_agent
class DataScienceAgent(BaseAgent):
    name = "data_science"
    title = "Data scientist"
    description = "Explores tabular data files in a persistent Jupyter kernel ..."
    delegatable = True  # the coordinator can hand it tasks

    async def setup(self):  # one kernel + one notebook per chat
        self.notebook = NotebookSession(self.workspace, title=...)
        await self.notebook.start()

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def get_tools(self):
        return [run_cell, inspect_dataset, ...]  # notebook cells, dataset probe, Colab runs
```

## Agents in the chat room

| Agent | What it does | Docs |
|---|---|---|
| **Jack (the coordinator)** | The default chat. Answers simple things and routes the rest: delegates tasks to specialists, hands the chat to the chess coach | [coordinator](docs/agents/coordinator.md) |
| **Data scientist** | EDA in a Jupyter kernel, or a model trained on a Colab T4 after a CPU smoke run; returns a summary and a downloadable `.ipynb` | [data scientist](docs/agents/data-scientist.md) |
| **Chess coach** | Say *teach me chess* for a guided board with Stockfish hints, or *let's play chess* to play as White | [chess coach](docs/agents/chess-coach.md) |
| **General assistant** | The base agent with a calculator, a clock and notes, for testing the loop | |

> Jack the coordinator is named after a Jack Russell Terrier.

https://github.com/user-attachments/assets/57b80f7d-bdc9-4745-9fb1-bfad1a152d7d

## Quick start

1. Create a GitHub Codespace on this repo (the dev container installs everything).
2. Add `OPENAI_API_KEY` as a Codespaces secret. Without it, the chat room runs on an offline model.
3. Open the **Chat room** port (5173). Drag a CSV in and ask *do EDA on it*, or say *teach me chess*.

With an API key, **Settings → Model** offers GPT-6 Luna (the low-cost default),
GPT-6.2 Sol (everyday work), and GPT-6.2 Astra (the most capable).

Details: [Codespaces setup](docs/setup/codespaces.md) · [Colab T4 setup](docs/setup/colab.md) · `make test` runs the offline tests.

## Repo tree

```
src/baseagent/
  core/
    agent.py               ReAct loop, step limits, and tool execution
    llm.py                 OpenAI Chat Completions client and offline chat model
    tools.py               function schemas and argument validation
    builtin_tools.py       shared tools, including the calculator and clock
    memory.py              conversation history and context compaction
    events.py              streamed agent events and token usage
    skills.py              skill discovery and loading
    delegation.py          runs a specialist task in its own context
    handoff.py             switches the active agent in a chat
    workspace.py           per-chat files and output paths
  agents/
    coordinator.py         Jack, the default agent
    general.py             general assistant for trying the loop
    chess_coach/           chess lessons, board state, and Stockfish hints
    data_science/          Jupyter notebooks and Colab T4 runs
    _template.py           starting point for a new agent
  server/
    app.py                 FastAPI routes for streaming, uploads, and chess
    sessions.py            chat sessions and settings
  sandbox/                 integration with the locked-down Docker runner
web/src/
  App.tsx                  React chat room
  api.ts                   HTTP and event-stream client
  components/              settings, chat history, turn views, and chess board
tests/                     offline tests for the framework, agents, server, runner, and grader
evals/card_cnn/             grader for executed card-classifier notebooks
showcase/
  BUILD_LOG.md             dated project changes
  01-card-cnn/             task brief, harness changes, and results
docs/                      architecture, agent guides, setup, and roadmap
skills/                    public SKILL.md playbooks
knowledge/                 private skills submodule
packages/
  agent-sandbox-runtime/   reusable Docker sandbox package and its tests
docker/runner/             Dockerfile for the sandbox image
scripts/                   development server and background startup
.devcontainer/             GitHub Codespaces setup
Makefile                   development, test, and build commands
pyproject.toml             Python project metadata and dependencies
```

Start with [the architecture](docs/architecture.md), or build your own agent with [adding an agent](docs/adding-an-agent.md).
