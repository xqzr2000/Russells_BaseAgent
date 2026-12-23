"""Every score on the Spider pages, computed from the two score files, and the chart.

    uv run --with matplotlib python showcase/03-spider/figures/make.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e8e8e8"


def load(name: str) -> dict[str, dict[str, int]]:
    """{run: {question: right}}; a question a run didn't include is left out."""
    with open(HERE.parent / name, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {run: {r["question"]: int(r[run]) for r in rows if r[run] != ""}
            for run in rows[0] if run not in ("question", "database")}


dev, held = load("scores-dev.csv"), load("scores-held-out.csv")
# The rerun of the crashed database completes each final run (rules written before it).
repaired = [held["final"] | held["fix"], held["finalr"] | held["fixr"]]


def variance(runs: list[dict[str, int]]) -> float:
    """Of a version's mean score: each question is a coin with its own pass rate. Divided by
    runs - 1, because a rate estimated from two or four runs understates its own spread."""
    rates = [sum(r[q] for r in runs) / len(runs) for q in runs[0]]
    return sum(p * (1 - p) for p in rates) / (len(runs) - 1)


def compare(label: str, a: list[dict[str, int]], b: list[dict[str, int]]) -> None:
    diff = {q: sum(r[q] for r in b) / len(b) - sum(r[q] for r in a) / len(a) for q in a[0]}
    noise = 2 * (variance(a) + variance(b)) ** 0.5
    print(f"{label:34} {sum(diff.values()):+.2f}, noise ±{noise:.2f}; "
          f"{sum(d > 0 for d in diff.values())} questions better, {sum(d < 0 for d in diff.values())} worse")


def version(name: str) -> list[dict[str, int]]:
    tags = ["v1", "v1r", "v1c", "v1d"] if name == "v1" else [t for t in dev if t[:-1] == name]
    return [dev[t] for t in tags]


V = {n: version(n) for n in ("v1", "v2", "v3", "v4", "mcp", "solv4")}
H = {"v1": [held["v1"], held["v1r"]], "final": [held["final"], held["finalr"]], "repaired": repaired}
for name, runs in [*V.items(), *((f"held-out {k}", v) for k, v in H.items())]:
    scores = [sum(r.values()) for r in runs]
    print(f"{name:20} {scores}  mean {sum(scores) / len(scores):.2f} of {len(runs[0])}")
for a, b in (("v1", "v2"), ("v2", "v3"), ("v3", "v4"), ("v1", "v4"), ("v4", "mcp"), ("v4", "solv4")):
    compare(f"dev {a} -> {b}", V[a], V[b])
compare("held-out v1 -> v4, as scored", H["v1"], H["final"])
compare("held-out v1 -> v4, repaired", H["v1"], H["repaired"])
untouched = set(held["final"]) - set(held["fix"])
cut = {k: [{q: r[q] for q in untouched} for r in H[k]] for k in ("v1", "final")}
compare("held-out, the 82 untouched", cut["v1"], cut["final"])

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.3), sharey=True, width_ratios=[4, 3], layout="constrained")
panels = [
    (axes[0], "Dev: 45 questions we worked on", [
        ("v1\nbaseline", V["v1"]), ("v2\n+ skills", V["v2"]), ("v3\nskills fixed", V["v3"]),
        ("v4\n+ column check", V["v4"])]),
    (axes[1], "Held-out: 90 questions, new databases", [
        ("v1\nbaseline", H["v1"]), ("v4\nas scored", H["final"]), ("v4\nafter crash rerun", H["repaired"])]),
]
for ax, title, groups in panels:
    for x, (_, runs) in enumerate(groups):
        n = len(runs[0])
        rates = [100 * sum(r.values()) / n for r in runs]
        mean = sum(rates) / len(rates)
        ax.plot([x - 0.24, x + 0.24], [mean, mean], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
        seen: dict[float, int] = {}
        for rate in rates:  # equal runs side by side
            k = seen.get(rate, 0)
            seen[rate] = k + 1
            ax.scatter(x + 0.09 * k - 0.045 * (rates.count(rate) - 1), rate, s=42, color=BLUE,
                       edgecolor="white", linewidth=1.2, zorder=3)
        ax.annotate(f"{mean:.1f}%", (x, max(rates)), xytext=(0, 9), textcoords="offset points", ha="center")
    ax.set_title(title, loc="left", fontsize=11, color=MUTED, pad=10)
    ax.set_xticks(range(len(groups)), [label for label, _ in groups], color=MUTED, fontsize=9.5)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(40, 100)
    ax.set_yticks(range(40, 101, 10))
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
axes[0].set_ylabel("questions right, %", color=MUTED)
fig.suptitle("Better on the databases we worked on; not shown on new ones\n"
             "Each dot is one run, each line the mean of the runs", x=0.01, ha="left", fontsize=13)
fig.savefig(HERE / "dev-vs-held-out.png", dpi=200, facecolor="white")
