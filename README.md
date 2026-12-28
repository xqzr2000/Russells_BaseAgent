# Russell's BaseAgent

A small [ReAct](https://arxiv.org/pdf/2210.03629) agent framework in Python, designed to be subclassed into specialized agents, with a web chat room to try them in.

```python
class YourAgent(BaseAgent):
    # your tools, instructions, and domain magic
```

It grew out of the [CMU 11-768 AI Agents assignments](https://www.cmu-agents.com/#/assignments) (my reproductions: [the harness](https://github.com/xqzr2000/cmu-11-768-assignment-1), [evaluating an agent](https://github.com/xqzr2000/cmu-11-768-assignment-2)) and borrows ideas from [smolagents](https://github.com/huggingface/smolagents) (typed tools, small core), [OpenManus](https://github.com/FoundationAgents/OpenManus) (agent state, cleanup), and [Microsoft Agent Framework](https://github.com/microsoft/agent-framework) (composition, events for a dev UI).

**Where it's going:** this project is about improving an agent and measuring whether it really got better, not about beating the best agent on the market. Its data scientist and data analyst are being built task by task on real data-science work: a Kaggle image task, the DABStep benchmark (51.1% → 79.3% over five measured rounds), and Spider 2.0-Lite, where the agent improved on the databases we worked on and [a held-out test](showcase/03-spider/) could not show the same on new ones. Next: teaching the analyst how I judge laboratory data, and measuring what that adds; then DABStep's new version when it is released. For a quick visual tour, [Ask Jack](https://xqzr2000.github.io/ask-jack/). See the [roadmap](docs/roadmap.md) and the [showcase](showcase/).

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

## See Jack in action. 

> outdated demo, but the ideas stay.

https://github.com/user-attachments/assets/57b80f7d-bdc9-4745-9fb1-bfad1a152d7d

