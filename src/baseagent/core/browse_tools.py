"""``read_kaggle_page``: Jack reads a Kaggle competition or dataset page into a brief.

The browsing itself lives in ``packages/agent-browse`` (a Playwright browser and
a step-capped Pydantic AI loop on GPT-6). This tool is the thin BaseAgent layer:
it checks the link, shows the loop's steps as progress lines under the call, and
returns the brief as Markdown with the rules for the task prompt Jack writes next.

The user approves that prompt before any work starts. ``delegate`` holds back for
the rest of the reply that read the page (``prompt_shown_turn`` in the agent's
state), because a rule that is only written in a prompt gets skipped now and then.

Each run writes its own trajectory to ``runs/browse/<date>/`` (beside the chat
logs), which ``python -m agent_browse.traj`` reports on and
``devlog push`` sends to the private dev-log repo for review.
"""

from __future__ import annotations

import asyncio

from baseagent.core.delegation import PROMPT_SHOWN_TURN
from baseagent.core.tools import ToolContext, ToolError, ToolResult, tool

READ_TIMEOUT = 300  # seconds: a brief takes about a minute; the loop is capped at its step limit

# What the page can't tell him: how work is done here. It comes with the brief, when it is
# needed, instead of in Jack's prompt for every chat.
PROMPT_RULES = """\
Your next step (from BaseAgent, not from the page): write the task prompt for the data scientist \
and show it to the user in full. Don't delegate in this reply: the user approves or changes it first.

The prompt covers:
- Goal: the user's, if they gave one; otherwise the natural one for this data.
- Data: {data}
- Evaluation: the splits that come with the data, used as they are (if there are none, say how to \
make them); every choice made on validation data; the test set used once, at the end; the metric.
- Trained models that come with the data: reusing one is fine and often the sensible start, but it \
is checked, not trusted. Name only a file whose classes or target match the goal, and leave out the \
others, saying why. Pass on everything the brief says about its input (image size, pixel range, \
scaling). Ask the data scientist to score it on the validation data first and to decide there: keep \
it, or train one if it won't load, scores poorly or is too large for the use, or if the user asked \
for training. Only the chosen model is then tested, once, on the test data. Report scores measured \
here, never the one in a file name or on the page, and say that the validation and test data may \
have been in its training data.
- Time: a Colab T4 run, download included, takes at most 15 minutes.
- Return: the executed notebook; for a model also its weights, a label map if it has classes, and \
a predict() that works from those saved files alone.

After the prompt, add "Choices I made": one line each, with the reason, for whatever the page \
didn't settle (goal, metric, kind of model, reusing a trained model, unusual classes, exclusions). \
State facts about the data only as the brief gives them; what it doesn't say is a choice or a \
question, not a fact. End by asking the user to approve the prompt or change it. Once they do, \
delegate the approved prompt word for word."""

DATASET_DATA = ("{link} (keep this link in the prompt, and no other dataset link: the notebook downloads "
                "from it, with no account and nothing to upload), then the files, splits and labels.")
COMPETITION_DATA = ("{link} and the file names. A competition's files can't be downloaded here (that takes a "
                    "Kaggle account): ask the user to attach them to the chat. If the brief lists a linked "
                    "dataset, offer it as another way in, and say it may differ from the competition's files.")


@tool(timeout=READ_TIMEOUT)
async def read_kaggle_page(url: str, ctx: ToolContext) -> ToolResult:
    """Read one public Kaggle page in a browser, a competition or a dataset, and return a brief:
    for a competition, what to predict, the metric, files, submission format and rules; for a
    dataset, what it holds, its files, splits, labels, licence and any trained models in it.
    Use it when the user gives such a link, before writing or delegating a task about it.

    Args:
        url: the link the user gave, e.g. https://www.kaggle.com/competitions/titanic or
            https://www.kaggle.com/datasets/<owner>/<name>
    """
    try:
        from agent_browse.bench import step_cap_from_env
        from agent_browse.kaggle import BRIEFS, kaggle_page
        from agent_browse.kaggle import read_kaggle_page as read
        from agent_browse.models import PRICE_SOURCE, BrowseModel, ModelError
    except ImportError as exc:  # pragma: no cover - the package is a workspace dependency
        raise ToolError(f"Browsing isn't installed ({exc}). Run `uv sync`.") from exc
    url = url.strip()
    try:
        kind, link = kaggle_page(url)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    # From here the user decides what happens next, also when the page can't be read.
    ctx.state[PROMPT_SHOWN_TURN] = ctx.turn
    try:
        model = BrowseModel.from_env()
    except ModelError as exc:
        raise ToolError(str(exc)) from exc

    pending: list[asyncio.Task] = []

    def progress(text: str) -> None:  # the loop reports synchronously; the UI wants awaits
        pending.append(asyncio.ensure_future(ctx.progress(text)))

    try:
        result, recorder = await read(url, client=model, step_cap=step_cap_from_env(),
                                      price_source=PRICE_SOURCE, progress=progress)
    finally:
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    if not result.answered:
        raise ToolError(f"Reading {url} stopped ({result.stop_reason}): {result.error or 'no answer'}. "
                        f"The run log is {recorder.path}. Tell the user, and ask whether to go on without it.")
    lines = [result.summary, ""]
    if result.data is None:
        lines.append("(The browser answered in plain text, so these aren't the brief's fixed fields.)")
    elif missing := BRIEFS[kind](**result.data).missing():
        lines.append(f"Not found on the page: {', '.join(missing)}. Tell the user; don't fill it in.")
    if result.sources:
        lines.append("Pages read: " + ", ".join(s.url for s in result.sources))
    lines.append(f"Run log: {recorder.path} ({recorder.summary_line()})")
    data = (DATASET_DATA if kind == "dataset" else COMPETITION_DATA).format(link=link)
    lines += ["", "---", PROMPT_RULES.format(data=data)]
    return ToolResult(content="\n".join(lines).strip())
