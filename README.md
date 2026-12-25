# Russell's BaseAgent

A small [ReAct](https://arxiv.org/pdf/2210.03629) agent framework in Python, designed to be subclassed into specialized agents, with a web chat room to try them in.

```python
class YourAgent(BaseAgent):
    # your tools, instructions, and domain magic
```

It grew out of the [CMU 11-768 AI Agents assignments](https://www.cmu-agents.com/#/assignments) (my reproductions: [the harness](https://github.com/xqzr2000/cmu-11-768-assignment-1), [evaluating an agent](https://github.com/xqzr2000/cmu-11-768-assignment-2)) and borrows ideas from [smolagents](https://github.com/huggingface/smolagents) (typed tools, small core), [OpenManus](https://github.com/FoundationAgents/OpenManus) (agent state, cleanup), and [Microsoft Agent Framework](https://github.com/microsoft/agent-framework) (composition, events for a dev UI).

**Where it's going:** Jack, the coordinator, will represent me to recruiters at a public URL by summer 2027. The data scientist behind him is being built task by task on real data-science work: a Kaggle image task, the DABStep benchmark (51.1% → 79.3% over five measured rounds), and Spider 2.0-Lite, where the agent improved on the databases we worked on and [a held-out test](showcase/03-spider/) could not show the same on new ones. Next: a Kaggle Playground competition and DABStep's new version. See the [roadmap](docs/roadmap.md) and the [showcase](showcase/).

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
| **Data scientist** | EDA in a Jupyter kernel, or a model trained on a Colab T4 after a CPU smoke run; returns a summary and a downloadable `.ipynb` ([recorded run](showcase/01-card-cnn/)) | [data scientist](docs/agents/data-scientist.md) |
| **Data analyst** | Answers one precise data question (e.g. a DABStep question) with a short, exact answer in the required format, checked against its guidelines and the code's outputs. Say *show me a data analyst task* to watch him solve a random one step by step ([recorded lessons](showcase/04-lessons/)) | [data analyst](docs/agents/analyst.md) |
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

```text
.
|-- src/
|   \-- baseagent/
|       |-- core/         ReAct loop, model clients, tools, and memory
|       |-- agents/       Jack, general assistant, chess coach, and data scientist
|       |-- server/       FastAPI routes, chat sessions, and event streaming
|       \-- sandbox/      Docker runner integration
|-- web/                  React chat UI
|-- tests/                Offline tests
|-- evals/                Graders for agent runs
|-- showcase/             Tasks, results, and build log
|-- docs/                 Architecture, setup guides, and roadmap
|-- skills/               Public skill playbooks
|-- knowledge/            Private skills submodule
|-- packages/             Reusable Docker sandbox runtime and agentic browsing
|-- docker/               Sandbox image definition
|-- scripts/              Development and startup scripts
|-- .devcontainer/        GitHub Codespaces setup
|-- Makefile              Development, test, and build commands
\-- pyproject.toml        Python project metadata and dependencies
```
Start with [the architecture](docs/architecture.md), or build your own agent with [adding an agent](docs/adding-an-agent.md).
