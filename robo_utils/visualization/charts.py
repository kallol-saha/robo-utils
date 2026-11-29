"""Matplotlib charts of experiment results (no point clouds): success against a cost, per method.

`budget_panels` draws one panel per setting (e.g., a task or a team size), each a scatter of points
(x: a cost such as simulator steps, y: a success rate with its standard error), one marker and
colour per group (e.g., a search method), an optional short note next to each point, and the upper
frontier (the best success for at most that cost) as a light step line. Apply the project's style
(fonts, math text) before calling it.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt

MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*", "<", ">")


@dataclass(frozen=True)
class Point:
    """One result: its group (legend entry), cost x, success y and its standard error."""

    group: str
    x: float
    y: float
    yerr: float = 0.0
    note: str = ""  # drawn next to the marker (e.g., the run's settings)


def frontier(points: list[Point]) -> list[tuple[float, float]]:
    """The upper frontier: for each cost in increasing order, the best success at most that cost."""
    out: list[tuple[float, float]] = []
    best = float("-inf")
    for p in sorted(points, key=lambda q: (q.x, -q.y)):
        if p.y > best:
            best = p.y
            out.append((p.x, p.y))
    return out


def budget_panels(
    panels: dict[str, list[Point]],
    xlabel: str,
    ylabel: str,
    colors: dict[str, str] | None = None,
    logx: bool = True,
    size: tuple[float, float] = (7.0, 2.6),
    note_size: float = 5.5,
    legend: str = "right",
) -> plt.Figure:
    """One scatter panel per entry of `panels` (module docstring); groups keep the order in which
    they first appear, and the same marker and colour in every panel. `legend`: right (a column
    beside the panels) or below (rows under them)."""
    groups: list[str] = []
    for pts in panels.values():
        for p in pts:
            if p.group not in groups:
                groups.append(p.group)
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    color = {g: (colors or {}).get(g, cycle[i % len(cycle)]) for i, g in enumerate(groups)}
    marker = {g: MARKERS[i % len(MARKERS)] for i, g in enumerate(groups)}
    fig, axes = plt.subplots(1, len(panels), figsize=size, sharey=True, squeeze=False)
    for ax, (title, pts) in zip(axes[0], panels.items(), strict=True):
        front = frontier(pts)
        if front:
            xs, ys = zip(*front, strict=True)
            ax.step(xs, ys, where="post", color="0.75", lw=1.0, zorder=0)
        for g in groups:
            sel = [p for p in pts if p.group == g]
            if not sel:
                continue
            ax.errorbar(
                [p.x for p in sel],
                [p.y for p in sel],
                yerr=[p.yerr for p in sel],
                fmt=marker[g],
                color=color[g],
                ms=4.5,
                lw=0.8,
                capsize=1.5,
                label=g,
            )
            for p in sel:
                if p.note:
                    ax.annotate(
                        p.note,
                        (p.x, p.y),
                        xytext=(3, -7),
                        textcoords="offset points",
                        fontsize=note_size,
                        color=color[g],
                    )
        if logx:
            ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.3, lw=0.5)
    axes[0][0].set_ylabel(ylabel)
    handles, labels = [], []
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    if legend == "below":
        ncol = (len(labels) + 1) // 2
        fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=7)
        fig.tight_layout(rect=(0, 0.17, 1, 1))
    else:
        fig.legend(handles, labels, loc="center right", frameon=False, fontsize=7)
        fig.tight_layout(rect=(0, 0, 0.82, 1))
    return fig
