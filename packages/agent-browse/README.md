# agent-browse

Agentic browsing on public pages for BaseAgent: a headless Chromium browser
(Playwright) that shows the model trimmed page snapshots, a step-capped
Pydantic AI loop on GPT-6, a run log for every run, and a fixed-page bench.
It was built and benchmarked in the Shopper (xqzr2000/Vibe_Coded_Shopper,
PRs 2 to 9) and moved here for Jack.

Jack uses it through one tool, `read_kaggle_page(url)`
(`src/baseagent/core/browse_tools.py`). Give him one Kaggle link:

- a **competition**: he reads its Overview, Data and Rules tabs into a
  `CompetitionBrief` (task, metric, data files, linked datasets, submission
  format, rules, sources)
- a **dataset**: he reads its page into a `DatasetBrief` (what it is, files,
  splits, labels, format, licence, trained models that come with it, what the
  page leaves unclear, sources)

He then writes the data scientist's task prompt, lists the choices he made, and
waits: `delegate` is refused until you answer.

## Run it in the Codespace

The Codespace setup installs Chromium. In an older Codespace, run once:

```bash
uv run python -m playwright install --with-deps chromium
```

Then, with `OPENAI_API_KEY` set:

```bash
uv run python -m agent_browse.bench --list     # the 9 tasks
uv run python -m agent_browse.bench            # run them on GPT-6, pass or fail each
uv run python -m agent_browse.kaggle https://www.kaggle.com/competitions/titanic   # or a dataset link
uv run python -m agent_browse.traj runs/browse/$(date -u +%F)
```

Run logs hold the full text of the pages read, so push them to a private repo:

```bash
git remote add private https://github.com/xqzr2000/jack-knows-it-all   # once
uv run python -m agent_browse.push_runs --remote private   # today's runs, to browse-runs/<date>
```

Kaggle's terms forbid crawling and scraping. Read one page you chose at a time; 8
of the 9 bench tasks open Kaggle, so run single tasks (`--task`) rather than the
whole bench.

## Settings

| Variable | Default | What it does |
|---|---|---|
| `OPENAI_API_KEY` | (required) | The same key as the chat room |
| `BROWSE_MODEL` | `OPENAI_MODEL`, else `gpt-6-luna` | One of gpt-6-luna, gpt-6.2-sol, gpt-6.2-astra; anything else is refused |
| `BROWSE_REASONING_EFFORT` | the model's default | Passed through as the Responses API's reasoning effort |
| `BROWSE_STEPS` | `8` | Most model calls per run |
| `BROWSE_RUNS_DIR` | `runs/browse` | Where run logs are written (gitignored; pushed with `push_runs`) |

## What the browser will and won't do

It refuses private and local addresses, never lists or fills password fields,
only submits search boxes, opens only links it has seen on a page (or the page
it was given), and starts each run with a fresh browser and no saved cookies.
Pages that build themselves with JavaScript get up to 8 seconds to settle.
Run logs never record environment variables, HTTP headers or keys, and
`push_runs` refuses any file with key-like text.

## Tests

`uv run pytest packages/agent-browse/tests` runs offline. The real-browser
tests run when Chromium is installed and are skipped otherwise, unless
`BROWSE_REQUIRE_BROWSER=1`.
