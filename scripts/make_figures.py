"""Draw the README figures.

    pip install matplotlib==3.10.3
    python scripts/make_figures.py

Every number in the charts is read from docs/results.json. The picture of the spending page is a browser
screenshot of the page that `python benchmarks/replay.py --html replay.html` writes.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DOCS = Path(__file__).resolve().parents[1] / "docs"
OUT = DOCS / "figures"

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b4b4b4"
PALE_BLUE, PALE_GRAY = "#e8f1fd", "#f5f5f5"

plt.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
    }
)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=180, metadata={"Software": None})
    plt.close(fig)


def heading(fig, title, subtitle):
    fig.text(0.02, 0.955, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.02, 0.865, subtitle, fontsize=10.5, color=SOFT, va="top")


def bars(ax, values, labels, colors, title, limit):
    """Horizontal bars with the value written at the end of each one."""
    for y, (value, label, color) in enumerate(zip(values, labels, colors, strict=True)):
        ax.barh(y, value, height=0.56, color=color)
        weight = "bold" if color == BLUE else "normal"
        ax.text(value + limit * 0.015, y, label, va="center", fontweight=weight)
    ax.set_title(title, loc="left", fontsize=10.5, pad=8)
    ax.set_xlim(0, limit)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)


def live_test(data):
    rows = [
        ("sol", "gpt-6.2-sol for everything"),
        ("mix", "Mix: gpt-6-luna, then\ngpt-6.2-sol for the report"),
        ("luna", "gpt-6-luna for everything"),
        ("groq", "gpt-oss-120b on Groq\n(4 questions only)"),
    ]
    colors = [BLUE if key == "mix" else GRAY for key, _ in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    fig.subplots_adjust(left=0.225, right=0.97, top=0.69, bottom=0.1, wspace=0.1)
    heading(
        fig,
        "The mix cost 82% less than the strong model alone",
        "Real reports on five medical questions. Statements were counted by an AI reader, not a clinician.",
    )
    cents = [100 * data[key]["cost_per_report"] for key, _ in rows]
    bars(axes[0], cents, [f"{c:.1f}¢" for c in cents], colors, "Cost per report, US cents, list price", 6.8)
    counts = [data[key]["unsupported_statements"] for key, _ in rows]
    bars(
        axes[1], counts, [str(n) for n in counts], colors, "Unsupported statements, all reports together", 34
    )
    axes[0].set_yticks(range(len(rows)), [label for _, label in rows])
    axes[0].get_yticklabels()[1].set_fontweight("bold")
    axes[0].invert_yaxis()
    save(fig, "live_test.png")


def checks(data):
    kept, passed = data["kept"], data["passed_on"]
    total = kept["abstracts"] + passed["abstracts"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    fig.subplots_adjust(left=0.225, right=0.97, top=0.63, bottom=0.12, wspace=0.1)
    fig.text(
        0.02,
        0.945,
        "The checks caught most of the missed control groups",
        fontsize=15,
        fontweight="bold",
        va="top",
    )
    subtitle = f"Answers of my fine-tuned local model for {total} validation abstracts."
    fig.text(0.02, 0.835, subtitle, fontsize=10.5, color=SOFT, va="top")
    groups = [kept, passed]
    colors = [GRAY, BLUE]
    counts = [g["abstracts"] for g in groups]
    labels = [f"{n} ({n / total:.0%})" for n in counts]
    bars(axes[0], counts, labels, colors, "Answers", 470)
    shares = [100 * g["missed"] / g["control_groups"] for g in groups]
    labels = [f"{g['missed']} of {g['control_groups']}" for g in groups]
    bars(axes[1], shares, labels, colors, "Labelled control groups that were missed, %", 108)
    axes[0].set_yticks([0, 1], ["Kept by the checks", "Passed on to a\nstronger model"])
    axes[0].get_yticklabels()[1].set_fontweight("bold")
    axes[0].invert_yaxis()
    save(fig, "checks.png")


def local_model(data):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    fig.subplots_adjust(left=0.225, right=0.97, top=0.63, bottom=0.12, wspace=0.1)
    fig.text(
        0.02, 0.945, "A free model can make the whole job dearer", fontsize=15, fontweight="bold", va="top"
    )
    subtitle = (
        "Estimated cost in US dollars, from list prices and token counts. Hidden reasoning is not included."
    )
    fig.text(0.02, 0.835, subtitle, fontsize=10.5, color=SOFT, va="top")
    panels = [("100_reports", "100 full reports"), ("10000_abstracts", "Facts from 10,000 abstracts")]
    for ax, (key, title) in zip(axes, panels, strict=True):
        values = [data[key]["without_local"], data[key]["with_local"]]
        bars(ax, values, [f"${v:.2f}" for v in values], [GRAY, BLUE], title, 1.95)
    axes[0].set_yticks([0, 1], ["Hosted models only", "Free local model\nfor extraction"])
    axes[0].get_yticklabels()[1].set_fontweight("bold")
    axes[0].invert_yaxis()
    save(fig, "local_model.png")


def box(ax, x, y, width, height, title, lines, fill=PALE_GRAY, edge="#d0d0d0"):
    shape = "round,pad=0,rounding_size=0.12"
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle=shape, facecolor=fill, edgecolor=edge))
    ax.text(x + 0.16, y + height - 0.2, title, fontsize=11.5, fontweight="bold", va="top")
    text = "\n".join(lines)
    ax.text(x + 0.16, y + height - 0.58, text, fontsize=9.6, color="#444444", va="top", linespacing=1.5)


def arrow(ax, points, label=None, at=None):
    """Line through the points, with a head at the last one."""
    for start, end in zip(points[:-2], points[1:-1], strict=True):
        ax.plot(*zip(start, end, strict=True), color=SOFT, linewidth=1.4, solid_capstyle="round")
    style = {"arrowstyle": "-|>", "mutation_scale": 14, "color": SOFT, "linewidth": 1.4}
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], shrinkA=0, shrinkB=0, **style))
    if label:
        ax.text(*at, label, fontsize=9.6, color=INK, ha="center", va="center")


def how_it_works():
    fig = plt.figure(figsize=(10, 4.7))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.7)
    ax.axis("off")
    ax.text(0.2, 4.5, "The way of one request", fontsize=15, fontweight="bold", va="top")
    w, h, top, low = 2.0, 1.3, 2.55, 0.35
    xs = [0.2, 2.73, 5.26, 7.8]
    box(ax, xs[0], top, w, h, "1. Trim", ["Compact JSON,", "drop repeated text"])
    box(ax, xs[1], top, w, h, "2. Cache", ["Same request", "answered before?"])
    box(ax, xs[2], top, w, h, "3. Budget", ["Reserve the worst", "possible price"])
    box(ax, xs[3], top, w, h, "4. Model", ["Cheapest one on", "the route first"], PALE_BLUE, BLUE)
    box(ax, xs[3], low, w, h, "5. Checks", ["Valid, complete and", "backed by the source?"], PALE_BLUE, BLUE)
    box(ax, xs[1], low, w, h, "Answer", ["Cost and tokens go", "into the ledger"])
    mid, base = top + h / 2, low + h / 2
    arrow(ax, [(xs[0] + w + 0.05, mid), (xs[1] - 0.05, mid)])
    arrow(ax, [(xs[1] + w + 0.05, mid), (xs[2] - 0.05, mid)], "no", (xs[1] + w + 0.25, mid + 0.17))
    arrow(ax, [(xs[2] + w + 0.05, mid), (xs[3] - 0.05, mid)])
    arrow(ax, [(xs[3] + w / 2, top - 0.05), (xs[3] + w / 2, low + h + 0.05)])
    arrow(
        ax,
        [(xs[1] + w / 2, top - 0.05), (xs[1] + w / 2, low + h + 0.05)],
        "yes, $0",
        (xs[1] + w / 2 + 0.42, 2.1),
    )
    arrow(ax, [(xs[3] - 0.05, base - 0.25), (xs[1] + w + 0.05, base - 0.25)], "passed", (6.25, base - 0.42))
    turn = xs[2] + w / 2
    arrow(ax, [(xs[3] - 0.05, base + 0.25), (turn, base + 0.25), (turn, top - 0.05)])
    ax.text(turn - 0.1, 2.05, "failed: next model", fontsize=9.6, ha="right", va="center")
    save(fig, "how_it_works.png")


if __name__ == "__main__":
    results = json.loads((DOCS / "results.json").read_text(encoding="utf-8"))
    live_test(results["live_test"])
    checks(results["checks"])
    local_model(results["estimates"])
    how_it_works()
