"""A fixed-field Kaggle competition brief, read from the competition's public pages.

This is the piece Jack needs: one run starts on a competition page, reads the
Overview and Data tabs (and Rules if the steps allow), and returns a
``CompetitionBrief`` with set fields that a planner can turn into prompts for
the data-science and data-analyst agents.

    python -m agent_browse.kaggle https://www.kaggle.com/competitions/titanic

It prints the brief as Markdown and writes the usual run log, with the brief's
fields under ``answer.data``.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timezone
from collections.abc import Callable
from typing import Any, ClassVar
from urllib.parse import urlparse
from uuid import uuid4

from pydantic import BaseModel, Field

from agent_browse.agent import BrowseAnswer, BrowseResult, run_browse
from agent_browse.runlog import Pricing, RunRecorder

BRIEF_TASK = (
    "Write a competition brief for a data scientist from this Kaggle competition's own pages. "
    "Read the Overview and the Data tab (click the tabs), and the Rules tab if you have steps "
    "left. Fill each field only with what you read on those pages: what to predict, the "
    "evaluation metric, the data file names, the submission file's format, and key rules such "
    "as team size or daily submission limits. Leave a field empty rather than guess, and use "
    "notes to keep facts as you move between tabs."
)


class CompetitionBrief(BaseModel):
    """What a planner needs to know about a Kaggle competition before delegating work."""

    competition: str = Field(description="The competition's name as the page shows it.")
    task: str = Field(description="What to predict, from what, in one or two sentences.")
    metric: str = Field(description="The evaluation metric, as the Evaluation section states it.")
    data_files: list[str] = Field(default_factory=list,
                                  description="File names listed on the Data tab.")
    submission_format: str = Field(
        default="", description="The submission file's columns or the example file to follow.")
    rules: list[str] = Field(default_factory=list,
                             description="Key rules you read (team size, daily submissions). "
                                         "Empty if you didn't read the Rules tab.")
    sources: list[str] = Field(default_factory=list, description="URLs of the pages used.")

    REQUIRED: ClassVar[tuple[str, ...]] = ("competition", "task", "metric", "data_files", "submission_format")

    def missing(self) -> list[str]:
        return [name for name in self.REQUIRED if not getattr(self, name)]

    def to_markdown(self) -> str:
        files = ", ".join(self.data_files) or "(not read)"
        rules = "\n".join(f"  - {r}" for r in self.rules) or "  - (not read)"
        return (
            f"## {self.competition or 'Kaggle competition'}\n"
            f"- Task: {self.task or '(not read)'}\n"
            f"- Metric: {self.metric or '(not read)'}\n"
            f"- Data files: {files}\n"
            f"- Submission format: {self.submission_format or '(not read)'}\n"
            f"- Rules:\n{rules}"
        )

    def as_answer(self) -> BrowseAnswer:
        return BrowseAnswer(summary=self.to_markdown(), sources=list(self.sources))


def brief_prompt(url: str) -> str:
    return f"{BRIEF_TASK}\nStarting page: {url}"


async def read_competition(url: str, *, client: Any, step_cap: int, price_source: str,
                           out=print, progress: Callable[[str], None] | None = None,
                           **browse_kwargs) -> tuple[BrowseResult, RunRecorder]:
    """One browsing run that returns a CompetitionBrief (as ``result.data``) for ``url``.

    ``progress`` gets one short line per step; without it the lines are printed with ``out``.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = urlparse(url).path.rstrip("/").split("/")[-1] or "competition"
    input_price, output_price = client.prices()
    recorder = RunRecorder(
        task=brief_prompt(url),
        run_id=f"{stamp}-kaggle-brief-{slug[:32]}-{uuid4().hex[:6]}",
        settings={"agent": "kaggle-brief", "provider": client.provider.name,
                  "model": client.model, "reasoning_effort": client.reasoning_effort,
                  "step_cap": step_cap, "start_url": url, "search_query": slug},
        pricing=Pricing(input_price, output_price, price_source),
        secrets=(client.api_key,),
    )
    result = await run_browse(
        brief_prompt(url), model=client.pydantic_model(), recorder=recorder, step_cap=step_cap,
        model_settings=client.pydantic_settings(),
        progress=progress or (lambda text: out(f"brief> … {text}")),
        start_urls=(url,), output_type=CompetitionBrief, **browse_kwargs,
    )
    return result, recorder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read a Kaggle competition into a brief.")
    parser.add_argument("url", help="a public Kaggle competition page")
    args = parser.parse_args(argv)
    if urlparse(args.url).netloc.lower().split(":")[0] not in {"kaggle.com", "www.kaggle.com"}:
        print("Give a kaggle.com competition page, e.g. https://www.kaggle.com/competitions/titanic")
        return 2

    from dotenv import load_dotenv

    from agent_browse.bench import step_cap_from_env
    from agent_browse.models import PRICE_SOURCE, BrowseModel, ModelError

    load_dotenv()
    try:
        client = BrowseModel.from_env()
    except ModelError as exc:
        print(f"Setup error: {exc}")
        return 2
    result, recorder = asyncio.run(read_competition(
        args.url, client=client, step_cap=step_cap_from_env(), price_source=PRICE_SOURCE))
    print()
    print(result.summary or f"No brief: the run stopped ({result.stop_reason}). {result.error}")
    if result.data is None and result.answered:
        print("\n(The model answered in plain text, so the fields above aren't structured.)")
    print()
    print(f"brief> {recorder.summary_line()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
