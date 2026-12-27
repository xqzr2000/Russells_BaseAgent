"""A fixed-field brief of a Kaggle page: a competition or a dataset.

This is the piece Jack needs: one run starts on the page he was given and returns
set fields that he can turn into a task prompt for the data-science agent. A
competition (Overview and Data tabs, and Rules if the steps allow) gives a
``CompetitionBrief``; a dataset's page gives a ``DatasetBrief``.

    python -m agent_browse.kaggle https://www.kaggle.com/competitions/titanic
    python -m agent_browse.kaggle https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification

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
from agent_browse.core import Browser
from agent_browse.runlog import Pricing, RunRecorder

KAGGLE_HOSTS = {"kaggle.com", "www.kaggle.com"}
DATASET_TEXT_CHARS = 8_000  # a dataset's description is one page; the default 3,000 can cut its file notes

BRIEF_TASK = (
    "Write a competition brief for a data scientist from this Kaggle competition's own pages. "
    "Read the Overview and the Data tab (click the tabs), and the Rules tab if you have steps "
    "left. Fill each field only with what you read on those pages: what to predict, the "
    "evaluation metric, the data file names, any dataset the pages link to, the submission "
    "file's format, and key rules such as team size or daily submission limits. Leave a field "
    "empty rather than guess, and use notes to keep facts as you move between tabs."
)

DATASET_TASK = (
    "Write a brief of this Kaggle dataset for a data scientist, from the dataset's own page (its "
    "Data Card). The starting page usually has everything: answer from it, and don't open the "
    "Code or Discussion tabs. Fill each field only with what the page says: what the data is, "
    "its files and folders, the splits and their sizes, the labels or target, the format, the "
    "licence, and any trained model files that come with it (with what the page claims about "
    "them). Under unclear, list what a data scientist would need that the page doesn't say. "
    "Leave a field empty rather than guess."
)


def kaggle_page(url: str) -> tuple[str, str]:
    """``("competition" | "dataset", link)`` for one Kaggle competition or dataset page.

    The link is the page's own address without a tab, query or fragment. Anything else is a
    ``ValueError`` that says what is accepted.
    """
    parsed = urlparse(url.strip())
    parts = [p for p in parsed.path.split("/") if p]
    if parsed.scheme == "https" and (parsed.hostname or "").lower() in KAGGLE_HOSTS and parts:
        if parts[0] in {"competitions", "c"} and len(parts) >= 2:
            return "competition", f"https://www.kaggle.com/competitions/{parts[1]}"
        if parts[0] == "datasets" and len(parts) >= 3:
            return "dataset", f"https://www.kaggle.com/datasets/{parts[1]}/{parts[2]}"
        if parts[0] in {"competitions", "c", "datasets"}:
            raise ValueError("That's one of Kaggle's lists; give the link of one competition or dataset.")
    raise ValueError("Give a kaggle.com competition page or dataset page, e.g. "
                     "https://www.kaggle.com/competitions/titanic or "
                     "https://www.kaggle.com/datasets/<owner>/<name>")


class CompetitionBrief(BaseModel):
    """What a planner needs to know about a Kaggle competition before delegating work."""

    competition: str = Field(description="The competition's name as the page shows it.")
    task: str = Field(description="What to predict, from what, in one or two sentences.")
    metric: str = Field(description="The evaluation metric, as the Evaluation section states it.")
    data_files: list[str] = Field(default_factory=list,
                                  description="File names listed on the Data tab.")
    linked_datasets: list[str] = Field(
        default_factory=list, description="URLs of datasets these pages link to as a data source, "
                                          "copied from the page. Empty if there are none.")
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
            + (f"- Linked datasets: {', '.join(self.linked_datasets)}\n" if self.linked_datasets else "")
            + f"- Submission format: {self.submission_format or '(not read)'}\n"
            f"- Rules:\n{rules}"
        )

    def as_answer(self) -> BrowseAnswer:
        return BrowseAnswer(summary=self.to_markdown(), sources=list(self.sources))


class DatasetBrief(BaseModel):
    """What a planner needs to know about a Kaggle dataset before writing a task for it."""

    dataset: str = Field(description="The dataset's name as the page shows it.")
    about: str = Field(description="What the data is, in one to three sentences.")
    files: list[str] = Field(default_factory=list, description="Files and folders the page lists.")
    splits: str = Field(default="", description="The splits it ships with and their sizes, if stated.")
    labels: str = Field(default="", description="The classes or target column, as the page states them.")
    data_format: str = Field(default="", description="File type, image size, columns: what the page says.")
    licence: str = Field(default="", description="The licence shown on the page.")
    trained_models: list[str] = Field(
        default_factory=list, description="Trained model files that come with the dataset, each with "
                                          "what the page claims about it. Empty if there are none.")
    unclear: list[str] = Field(default_factory=list,
                               description="What a data scientist needs that the page doesn't say.")
    sources: list[str] = Field(default_factory=list, description="URLs of the pages used.")

    REQUIRED: ClassVar[tuple[str, ...]] = ("dataset", "about", "files", "labels")

    def missing(self) -> list[str]:
        return [name for name in self.REQUIRED if not getattr(self, name)]

    def to_markdown(self) -> str:
        def bullets(items: list[str], empty: str) -> str:
            return "\n".join(f"  - {item}" for item in items) or f"  - {empty}"

        return (
            f"## {self.dataset or 'Kaggle dataset'}\n"
            f"- About: {self.about or '(not read)'}\n"
            f"- Files: {', '.join(self.files) or '(not read)'}\n"
            f"- Splits: {self.splits or '(not stated)'}\n"
            f"- Labels: {self.labels or '(not read)'}\n"
            f"- Format: {self.data_format or '(not stated)'}\n"
            f"- Licence: {self.licence or '(not stated)'}\n"
            f"- Trained models in the dataset:\n{bullets(self.trained_models, '(none listed)')}\n"
            f"- Not clear from the page:\n{bullets(self.unclear, '(nothing noted)')}"
        )

    def as_answer(self) -> BrowseAnswer:
        return BrowseAnswer(summary=self.to_markdown(), sources=list(self.sources))


BRIEFS: dict[str, type[CompetitionBrief] | type[DatasetBrief]] = {
    "competition": CompetitionBrief, "dataset": DatasetBrief}


def brief_prompt(url: str, kind: str = "competition") -> str:
    return f"{DATASET_TASK if kind == 'dataset' else BRIEF_TASK}\nStarting page: {url}"


async def read_kaggle_page(url: str, *, client: Any, step_cap: int, price_source: str,
                           out=print, progress: Callable[[str], None] | None = None,
                           **browse_kwargs) -> tuple[BrowseResult, RunRecorder]:
    """One browsing run that returns a brief of the page at ``url`` (its fields as ``result.data``).

    A competition gives a ``CompetitionBrief``, a dataset a ``DatasetBrief``; any other link is a
    ``ValueError``. ``progress`` gets one short line per step; without it the lines are printed with ``out``.
    """
    kind, link = kaggle_page(url)
    if kind == "dataset":
        browse_kwargs.setdefault("browser_factory", lambda: Browser(max_text_chars=DATASET_TEXT_CHARS))
    prompt = brief_prompt(url, kind)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = link.split("/")[-1]
    input_price, output_price = client.prices()
    recorder = RunRecorder(
        task=prompt,
        run_id=f"{stamp}-kaggle-brief-{slug[:32]}-{uuid4().hex[:6]}",
        settings={"agent": "kaggle-brief", "page": kind, "provider": client.provider.name,
                  "model": client.model, "reasoning_effort": client.reasoning_effort,
                  "step_cap": step_cap, "start_url": url, "search_query": slug},
        pricing=Pricing(input_price, output_price, price_source),
        secrets=(client.api_key,),
    )
    result = await run_browse(
        prompt, model=client.pydantic_model(), recorder=recorder, step_cap=step_cap,
        model_settings=client.pydantic_settings(),
        progress=progress or (lambda text: out(f"brief> … {text}")),
        start_urls=(url,), output_type=BRIEFS[kind], **browse_kwargs,
    )
    return result, recorder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read a Kaggle competition or dataset into a brief.")
    parser.add_argument("url", help="a public Kaggle competition or dataset page")
    args = parser.parse_args(argv)
    try:
        kaggle_page(args.url)
    except ValueError as exc:
        print(exc)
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
    result, recorder = asyncio.run(read_kaggle_page(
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
