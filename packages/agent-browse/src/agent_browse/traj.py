"""Read browsing run logs: one line per run, totals, and a comparison of two batches.

    python -m agent_browse.traj runs/browse/2026-12-27            # one batch
    python -m agent_browse.traj runs/browse/2026-12-27 runs/browse/2026-12-28   # compare two
    python -m agent_browse.traj runs/browse/2026-12-27 --out report.md

A run's ``answer`` is the model's own account; its ``events`` are what it did.
This report puts the second next to the first: steps, tool calls, the size of
each page snapshot, errors the browser returned, and why the run stopped.
In a comparison, runs are matched by search query, so the same items can be
compared before and after a change to the harness.

Like ``core`` and ``runlog``, it imports nothing from BaseAgent itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Run:
    path: Path
    run_id: str
    query: str
    model: str
    stop_reason: str
    steps: int
    tool_calls: int
    tools: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    snapshot_tokens: list[int] = field(default_factory=list)
    tool_errors: list[str] = field(default_factory=list)
    sources_kept: int = 0
    sources_claimed: int = 0
    error: str = ""
    bench_passed: bool | None = None  # set for bench runs only
    bench_reasons: list[str] = field(default_factory=list)


def load_run(path: Path) -> Run:
    data = json.loads(path.read_text(encoding="utf-8"))
    settings = data.get("settings") or {}
    summary = data.get("summary") or {}
    events = data.get("events") or []
    ends = [e for e in events if e.get("type") == "tool_end"]
    answer = next((e.get("answer") for e in events if e.get("type") == "run_end"), None) or {}
    error = next((e.get("error") for e in events if e.get("type") == "run_end"), "") or ""
    return Run(
        path=path,
        run_id=data.get("session", path.stem),
        query=settings.get("search_query") or data.get("task", ""),
        model=settings.get("model", "?"),
        stop_reason=summary.get("stop_reason", "?"),
        steps=int(summary.get("steps", 0)),
        tool_calls=int(summary.get("tool_calls", 0)),
        tools=[e.get("name", "?") for e in events if e.get("type") == "tool_start"],
        input_tokens=int(summary.get("input_tokens", 0)),
        output_tokens=int(summary.get("output_tokens", 0)),
        reasoning_tokens=sum(int(s.get("reasoning_tokens") or 0) for s in data.get("steps") or []),
        cost_usd=float(summary.get("cost_usd", 0.0)),
        seconds=float(summary.get("seconds", 0.0)),
        snapshot_tokens=[int(e.get("approx_tokens") or 0) for e in ends if not e.get("is_error")],
        tool_errors=[str(e.get("content", ""))[:120] for e in ends if e.get("is_error")],
        sources_kept=len(answer.get("kept_sources") or []),
        sources_claimed=len(answer.get("sources") or []),
        error=error,
        bench_passed=(data.get("bench") or {}).get("passed"),
        bench_reasons=list((data.get("bench") or {}).get("reasons") or []),
    )


def load_runs(paths: list[Path]) -> list[Run]:
    files: list[Path] = []
    for path in paths:
        files.extend([path] if path.is_file() else sorted(path.rglob("*.json")))
    return [load_run(f) for f in files]


def _row(run: Run) -> str:
    snap = f"{max(run.snapshot_tokens):,}" if run.snapshot_tokens else "-"
    mark = "" if run.bench_passed is None else ("PASS " if run.bench_passed else "FAIL ")
    return (
        f"| {mark}{run.query[:40]} | {run.stop_reason} | {run.steps} | {run.tool_calls} | "
        f"{run.input_tokens:,} | {run.output_tokens:,} | {snap} | {len(run.tool_errors)} | "
        f"{run.sources_kept}/{run.sources_claimed} | ${run.cost_usd:.4f} | {run.seconds:.0f}s |"
    )


HEADER = (
    "| Item | Stop | Steps | Tools | In tokens | Out tokens | Largest page | Tool errors | "
    "Sources kept | Cost | Time |\n|---|---|---|---|---|---|---|---|---|---|---|"
)


def batch_section(name: str, runs: list[Run]) -> list[str]:
    lines = [f"## {name}", ""]
    if not runs:
        return lines + ["No run files found.", ""]
    stops: dict[str, int] = {}
    for run in runs:
        stops[run.stop_reason] = stops.get(run.stop_reason, 0) + 1
    total_in = sum(r.input_tokens for r in runs)
    total_out = sum(r.output_tokens for r in runs)
    snaps = [t for r in runs for t in r.snapshot_tokens]
    lines.append(
        f"{len(runs)} runs ({', '.join(f'{v} {k}' for k, v in sorted(stops.items()))}); "
        f"{total_in:,} in / {total_out:,} out tokens; ${sum(r.cost_usd for r in runs):.4f}; "
        f"average page snapshot {sum(snaps) // len(snaps) if snaps else 0:,} tokens."
    )
    bench = [r for r in runs if r.bench_passed is not None]
    if bench:
        failed = [r for r in bench if not r.bench_passed]
        line = f"Bench: {len(bench) - len(failed)}/{len(bench)} passed."
        if failed:
            line += " Failed: " + "; ".join(
                f"{r.query} ({', '.join(r.bench_reasons) or 'no reason'})" for r in failed) + "."
        lines += ["", line]
    lines += ["", HEADER] + [_row(r) for r in runs] + [""]
    problems = [r for r in runs if r.tool_errors or r.error]
    if problems:
        lines.append("Errors:")
        for run in problems:
            if run.error:
                lines.append(f"- {run.query[:40]}: run stopped: {run.error[:160]}")
            for err in run.tool_errors:
                lines.append(f"- {run.query[:40]}: {err}")
        lines.append("")
    return lines


def compare_section(name_a: str, a: list[Run], name_b: str, b: list[Run]) -> list[str]:
    by_a = {r.query: r for r in a}
    by_b = {r.query: r for r in b}
    shared = [q for q in by_a if q in by_b]
    lines = [f"## {name_a} vs {name_b}", ""]
    if not shared:
        return lines + ["No items appear in both batches.", ""]
    lines += ["| Item | Stop | Steps | In tokens | Cost |", "|---|---|---|---|---|"]
    for q in shared:
        ra, rb = by_a[q], by_b[q]
        lines.append(
            f"| {q[:40]} | {ra.stop_reason} -> {rb.stop_reason} | {ra.steps} -> {rb.steps} | "
            f"{ra.input_tokens:,} -> {rb.input_tokens:,} | ${ra.cost_usd:.4f} -> ${rb.cost_usd:.4f} |"
        )
    return lines + [""]


def report(paths: list[Path]) -> str:
    batches = [(str(p), load_runs([p])) for p in paths]
    lines = ["# Browsing run report", ""]
    for name, runs in batches:
        lines += batch_section(name, runs)
    if len(batches) == 2:
        lines += compare_section(batches[0][0], batches[0][1], batches[1][0], batches[1][1])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Browsing run report.")
    parser.add_argument("paths", nargs="+", type=Path, help="run folders or files (runs/browse/<date>)")
    parser.add_argument("--out", type=Path, help="also write the report to this file")
    args = parser.parse_args(argv)
    text = report(args.paths)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
