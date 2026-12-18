"""Matplotlib charts of experiment results (no point clouds): success against a cost, per method.

`budget_panels` draws one panel per setting (e.g., a task or a team size), each a scatter of points
(x: a cost such as simulator steps, y: a success rate with its standard error), one marker and
colour per group (e.g., a search method), an optional short note next to each point, and the upper
frontier (the best success for at most that cost) as a light step line. Apply the project's style
(fonts, math text) before calling it.

`bar_panel` and `line_panel` draw one results panel on a given axis (bars per method with their values
written on top, or one line per method with its last value written at its end); `shared_legend`
puts one legend for all panels in a dotted box below them. A bar whose value is None is an experiment
not run yet: a dashed empty bar labelled "TBD". Hatched groups mark references (e.g., a method that
uses information the others may not).
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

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


@dataclass(frozen=True)
class Bar:
    """One bar of a results panel: its group (legend entry and colour), value (None: not run yet) and
    standard error."""

    group: str
    y: float | None
    yerr: float = 0.0


@dataclass(frozen=True)
class Series:
    """One line of a results panel: its group, x values, y values and their standard errors."""

    group: str
    xs: tuple[float, ...]
    ys: tuple[float, ...]
    yerrs: tuple[float, ...] = ()


def bar_panel(
    ax: plt.Axes,
    bars: list[Bar],
    colors: dict[str, str],
    hatched: frozenset[str] = frozenset(),
    reference: tuple[str, float] | None = None,
    ymax: float = 100.0,
    label_size: float = 5.5,
) -> None:
    """Bars side by side on `ax`, in the given order, each value written above it; `reference`: a
    dashed horizontal line (label, y) drawn across the panel."""
    for i, b in enumerate(bars):
        c = colors[b.group]
        if b.y is None:
            ax.bar(i, 0.12 * ymax, width=0.8, color="none", edgecolor=c, linestyle="--", lw=0.8)
            ax.text(i, 0.14 * ymax, "TBD", ha="center", va="bottom", fontsize=label_size, color=c)
            continue
        hatch = "////" if b.group in hatched else None
        ax.bar(i, b.y, width=0.8, color=c, hatch=hatch, edgecolor="white" if hatch else c, lw=0.0)
        if b.yerr > 0:
            ax.errorbar(i, b.y, yerr=b.yerr, fmt="none", ecolor="0.15", lw=0.7, capsize=1.5)
        ax.text(
            i,
            b.y + b.yerr + 0.02 * ymax,
            f"{b.y:.1f}",
            ha="center",
            va="bottom",
            fontsize=label_size,
            zorder=3,  # over a reference line, which its background hides
            bbox={"boxstyle": "square,pad=0.05", "fc": ax.get_facecolor(), "ec": "none"},
        )
    if reference is not None:
        label, y = reference
        ax.axhline(y, color="0.35", lw=0.8, ls=(0, (3, 2)), zorder=0.5)
        above = (
            y < 0.85 * ymax
        )  # near the top: under the line at the left, clear of the bars' values
        heights = [b.y or 0.0 for b in bars]
        right = max(heights[-2:]) <= max(
            heights[:2]
        )  # above the line: at the end with the lower bars
        ax.text(
            (len(bars) - 0.45 if right else -0.45) if above else -0.45,
            y + (0.015 if above else -0.02) * ymax,
            label,
            ha="right" if above and right else "left",
            va="bottom" if above else "top",
            fontsize=label_size,
            color="0.3",
        )
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(bars) - 0.4)
    ax.set_ylim(0, ymax * 1.08)


def line_panel(
    ax: plt.Axes,
    series: list[Series],
    colors: dict[str, str],
    logx: bool = False,
    label_size: float = 5.5,
    end_labels: bool = True,
) -> None:
    """One line with markers per series (a single point: its marker alone), its last value written
    (`end_labels`) to the right of its last point (alternately a little above and below, so close
    ends stay apart). A group's marker is fixed by its position in `colors`, as in `shared_legend`."""
    order = list(colors)
    for k, s in enumerate(series):
        c = colors[s.group]
        ax.errorbar(
            s.xs,
            s.ys,
            yerr=list(s.yerrs) if s.yerrs else None,
            color=c,
            marker=MARKERS[order.index(s.group) % len(MARKERS)],
            ms=3.5,
            lw=1.2,
            capsize=1.5,
            elinewidth=0.6,
            label=s.group,
        )
        if not end_labels:
            continue
        ax.annotate(
            f"{s.ys[-1]:.1f}",
            (s.xs[-1], s.ys[-1]),
            xytext=(4, 3 if k % 2 == 0 else -3),
            textcoords="offset points",
            va="center",
            fontsize=label_size,
            color=c,
        )
    if logx:
        ax.set_xscale("log")
        ax.grid(False, which="minor")


def shared_legend(
    fig: plt.Figure,
    colors: dict[str, str],
    lines: frozenset[str] = frozenset(),
    hatched: frozenset[str] = frozenset(),
    ncol: int = 4,
) -> None:
    """One legend for all panels, in the order of `colors` (group -> colour), in a dotted box below
    them: a line with a marker for groups in `lines`, a swatch (hatched for groups in `hatched`) for
    the others."""
    handles = []
    for k, (g, c) in enumerate(colors.items()):  # k: the marker slot line_panel uses too
        if g in lines:
            handles.append(
                Line2D([], [], color=c, marker=MARKERS[k % len(MARKERS)], ms=3.5, lw=1.2, label=g)
            )
        else:
            hatch = "////" if g in hatched else None
            handles.append(
                Patch(facecolor=c, edgecolor="white" if hatch else c, hatch=hatch, lw=0.0, label=g)
            )
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        ncol=ncol,
        frameon=True,
        fontsize=6.5,
        handlelength=1.6,
        columnspacing=1.2,
    )
    frame = leg.get_frame()
    frame.set_facecolor("white")
    frame.set_linestyle((0, (1, 1.5)))
    frame.set_edgecolor("0.2")
    frame.set_linewidth(0.8)
