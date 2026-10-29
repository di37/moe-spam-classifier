"""The charts on the right of the last scenes: capacity against compute, and the experts' shares.

The tradeoff chart is drawn by ``why_moe.diagram.draw_tradeoff`` on a matplotlib axes first, and
its frame, labels and arrows are read off that axes (see ``measure``); its points come from
the layers' counts. The shares heatmap is ``panels.draw_shares`` ported: each cell is shaded by
its share and written with it, and its tick labels and title are read off a real axes too.
"""

import math

import numpy as np
from manim import DOWN, Create, FadeIn, GrowFromCenter, LaggedStart, VGroup

from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT
from moe_spam.viz.manim_kit.layout import Panel
from moe_spam.viz.manim_kit.marks import circle, rect
from moe_spam.viz.manim_kit.stage import window
from moe_spam.viz.panels import draw_shares
from moe_spam.viz.style import EXPERT_COLORS, INK, LAYER_COLORS, MUTED, blend, ink_on
from moe_spam.viz.why_moe.diagram import LAYER_NAMES, draw_tradeoff
from moe_spam.viz.why_moe.video import SHARES_RECT, TRADEOFF_RECT
from moe_spam.viz.why_moe_manim.bars import INTRO, NUDGE, Act
from moe_spam.viz.why_moe_manim.chart_frame import axes_frame
from moe_spam.viz.why_moe_manim.measure import arrow_strokes, drawn, measured_text

POINT_Z = 3  # mirrors draw_tradeoff: the points' zorder, over the grid
ARROW_Z = POINT_Z + 1  # its annotations' arrows draw over the points
POINTS_END, ARROWS, NOTES = 0.78, (0.78, 0.92), (0.84, 1.0)  # when the tradeoff's parts come in
# the video's title over the shares, and draw_shares' cells, which they write inline
SHARES_TITLE, SHARES_TITLE_SIZE = "Layer 1: share of each kind of token sent to each expert", 12
CELL_X, CELL_Y, CELL_W, CELL_H = 0.03, 0.06, 0.94, 0.88  # a cell inside its unit square
SHARE_SIZE, NO_TOKENS = 10, "–"
CELLS_END = 0.42  # the shares are all in by then (matplotlib draws them at once)


def tradeoff(costs, fade):
    """Each layer as a point: weights stored (capacity) against multiply-adds (compute).

    The points come in one by one with their names, as matplotlib fades them in, and the two
    arrows that compare the MoE layer with the dense and wide ones are drawn in at the end.

    Returns:
        An ``Act``; its points are named ``"points"``, its arrows ``"arrows"`` and its panel
        ``"tradeoff panel"``.
    """
    with drawn(TRADEOFF_RECT) as (axes, draw):
        draw_tradeoff(axes, costs, 1.0)
        renderer = draw()
        panel = Panel(TRADEOFF_RECT, axes.get_xlim(), axes.get_ylim())
        frame = axes_frame(axes, panel, renderer)
        names = {t.get_text(): measured_text(t, renderer) for t in axes.texts
                 if t.get_text() in LAYER_NAMES.values()}
        arrows = [arrow_strokes(t.arrow_patch).set_z_index(ARROW_Z) for t in axes.texts
                  if not t.get_text()]
        notes = [measured_text(t, renderer) for t in axes.texts
                 if t.get_text() and t.get_text() not in names]
        sizes = [(float(c.get_sizes()[0]), float(c.get_linewidths()[0]))
                 for c in axes.collections]
    points, labels = [], []
    for (name, cost), (area, lw) in zip(costs.items(), sizes, strict=True):
        radius = math.sqrt(area) / 2 / POINTS_PER_UNIT / panel.dx(1)  # s is the marker's area
        points.append(circle(panel, cost.weights, cost.macs_per_token, radius,
                             LAYER_COLORS[name], LAYER_COLORS[name], lw).set_z_index(POINT_Z))
        labels.append(names[LAYER_NAMES[name]])
    moves = [frame_in(frame, fade)]
    for k, (point, label) in enumerate(zip(points, labels, strict=True)):
        start, end = max(fade, k * POINTS_END / len(points)), (k + 1) * POINTS_END / len(points)
        moves += [window(GrowFromCenter(point), start, end),
                  window(FadeIn(label, shift=DOWN * NUDGE), start, end)]
    moves += [window(Create(arrow), *ARROWS) for arrow in arrows]
    moves += [window(FadeIn(VGroup(*notes)), *NOTES)]
    shown = [frame, *points, *labels, *arrows, *notes]
    return Act(shown, moves, {"points": points, "arrows": arrows, "tradeoff panel": panel})


def shares(story, fade):
    """How each kind of token is shared out among the layer-1 experts, as ``draw_shares``.

    Returns:
        An ``Act``; its cells are named ``"cells"``, by ``(group, expert)``.
    """
    values = np.asarray(story.shares, dtype=float)
    n_groups, n_experts = values.shape
    with drawn(SHARES_RECT) as (axes, draw):
        draw_shares(axes, values, story.group_labels)
        axes.set_title(SHARES_TITLE, fontsize=SHARES_TITLE_SIZE, color=INK, loc="right")
        renderer = draw()
        panel = Panel(SHARES_RECT, axes.get_xlim(), axes.get_ylim())
        frame = axes_frame(axes, panel, renderer)
    cells, pops = {}, []
    for e in range(n_experts):  # an expert's column at a time
        for g in range(n_groups):
            cell, words = _share(panel, g, e, values[g, e])
            if cell is not None:
                cells[g, e] = cell
            pops.append(VGroup(*(m for m in (cell, words) if m is not None)))
    moves = [frame_in(frame, fade),
             window(LaggedStart(*(FadeIn(p, scale=0.8) for p in pops), lag_ratio=0.15), fade,
                     CELLS_END)]
    return Act([frame, *pops], moves, {"cells": cells})


def _share(panel, g, e, share):
    """Group ``g``'s share for expert ``e``: ``(cell, its words)``; no cell without tokens."""
    words = {"ha": "center", "va": "center"}
    if np.isnan(share):
        return None, panel.text(e + 0.5, g + 0.5, NO_TOKENS, SHARE_SIZE, MUTED, **words)
    fill = blend(EXPERT_COLORS[e], share)
    # the y axis runs top down, so a cell's bottom on screen is its larger y
    cell = rect(panel, e + CELL_X, g + CELL_Y + CELL_H, CELL_W, CELL_H, fill)
    return cell, panel.text(e + 0.5, g + 0.5, f"{share:.2f}", SHARE_SIZE, ink_on(fill), **words)


def frame_in(frame, fade):
    """A chart's frame fades in as the last scene's drawing fades out."""
    return window(FadeIn(frame), fade / 2, fade + INTRO)
