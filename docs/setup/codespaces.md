# Run it in GitHub Codespaces

## 1. Create a Codespace

Fork or clone the repository, then create a Codespace on it. The dev container installs
Python 3.12, Node.js 22, `uv`, Stockfish and Docker, then runs `uv sync` and `npm ci`.

`uv sync` also installs the data science stack the data scientist's kernel uses (pandas,
numpy, scipy, matplotlib, seaborn, scikit-learn, statsmodels, pyarrow, openpyxl, and CPU
builds of torch and torchvision for smoke runs). In an existing Codespace, run `uv sync`
once after pulling.

## 2. Add `OPENAI_API_KEY` as a Codespaces secret

- In GitHub, go to **Settings → Codespaces → New secret**.
- Name it `OPENAI_API_KEY` and grant access to this repository.
- BaseAgent uses only GPT-6 models: `gpt-6-luna` (default), `gpt-6.2-sol` and `gpt-6.2-astra`.
  `OPENAI_MODEL` can pick one of those as the default; any other value is ignored.
- Without a key, new chats use the offline `fake-echo` model and the GPT-6 picker is disabled.

## 3. Open the chat room

- The Codespace starts the chat room by itself every time it starts or resumes. Open the
  **Chat room** port (5173) from the Ports tab.
- In **Settings → Model**, pick GPT-6 Luna, GPT-6.2 Sol, or GPT-6.2 Astra and save.
  The selection applies to this chat and becomes your browser's default for new chats.
- Older browser-saved model IDs outside these three fall back to the server default
  for new chats. The server refuses any other model (HTTP 422), and only the offline
  `fake-echo` model works without a key.
- Requests go to the OpenAI Responses API, so every model can reason and call tools in
  the same step. Reasoning effort **Default** leaves it to the model; **None** is
  offered for Luna only, since GPT-6.2 Sol and Astra reject it. Sol and Astra use their
  API defaults for temperature.
- Nothing is stored on OpenAI's side (`store: false`). Each step's reasoning comes back
  encrypted and is sent with the next step of the same turn, so the agent keeps its train
  of thought between tool calls. A custom `OPENAI_BASE_URL` must serve `/v1/responses`.
- `make dev-log` follows its log, `make stop` stops it and `make start` starts it again.
- `make dev` runs it in your terminal instead (it stops the background copy first). Set
  `BASEAGENT_AUTOSTART=0` as a Codespaces variable to turn auto-start off.
- Chats live in the agent server's memory, so they don't survive a restart. A tab left
  open from before tells you so and starts a new chat with your next message.

## Useful commands

| Command | What it does |
| --- | --- |
| `make test` | Offline Python tests (no API calls) |
| `make typecheck` | TypeScript check for the UI |
| `make knowledge` | Pull the latest private skills into `knowledge/` |
| `devlog run -- <command>` | Run a command and send its output to the private `dev-log` repo |
| `make eval-card` | Grade the newest card-classifier Colab run |
| `make sandbox-images` / `make test-docker` | Build the code runner's image, and test it in real containers |
| `make serve` | One port: the server also serves the built UI on 8000 |

For Colab T4 runs, see [Colab setup](colab.md).
