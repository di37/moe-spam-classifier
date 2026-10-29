"""The last two scenes' charts: why ``p_i`` is there, and every expert's ``f_i`` and ``P_i``.

They are drawn as ``router_panels`` draws them: two plots against expert i's score, then the
bars of the load-balancing loss. A plot is drawn like a matplotlib axes in the project's style
(a thin frame, a light grid, ticks, a title on the left and an x label). Its ticks and their
labels are the ones matplotlib picks for an axes of the same size, so they match the matplotlib
frames.
"""

import numpy as np
from manim import (
    DOWN,
    UP,
    Create,
    FadeIn,
    GrowFromCenter,
    GrowFromEdge,
    LaggedStart,
    Line,
    VGroup,
)

from moe_spam.viz.canvas import Canvas
from moe_spam.viz.how_it_works.router_panels import BALANCE_HEIGHT
from moe_spam.viz.how_it_works.router_panels import LEFT as DRAW_X
from moe_spam.viz.how_it_works.script import ROUTING
from moe_spam.viz.how_it_works_manim.router_marks import INTRO, Act
from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT, text
from moe_spam.viz.manim_kit.layout import Panel, stroke_width
from moe_spam.viz.manim_kit.marks import circle, polyline, rect
from moe_spam.viz.manim_kit.stage import window
from moe_spam.viz.style import AXIS, EXPERT_COLORS, INK, INK_2, MUTED, blend

TICK_LENGTH, TICK_PAD, LABEL_PAD, TITLE_PAD = 3.5, 3.5, 4.0, 6.0  # points, as matplotlib's
SPINE_LW, GRID_LW, GRID_ALPHA = 0.8, 0.5, 0.6
TICK_SIZE, LABEL_SIZE, TITLE_SIZE = 10, 10, 12
CURVE_LW, TANGENT_LW, MARKER_SIZE, MARKER_Z = 2.0, 1.2, 9, 5
TANGENT_DASHES = (4.0, 3.0)  # matplotlib's (0, (4, 3))
SCORE_SPAN, CURVE_POINTS = 4, 400  # the plots run 4 either side of the real score
CURVES_END, MARK_AT = 1 / 1.4, 0.6  # as the matplotlib scene: curves drawn, then marked
BAR_GROUP, BAR_STEP, BAR_W, BASE, VALUE_LIFT = 10, 3.6, 3.2, 4.5, 0.4
LAYER_PITCH, HEADING_Y, EXPERT_Y, LEGEND_Y, MEAN_FADE = 33, 23.3, 3.4, 0.6, 0.45
BALANCE_LEGEND = ("dark: $f_i$, the share of tokens sent to expert $i$      light: $P_i$, the "
                  "router's mean probability for it")


class Plot:
    """A matplotlib-style plot at a layout rectangle.

    Attributes:
        panel: Its data box (a ``Panel``).
    """

    def __init__(self, rect_, xlim, ylim):
        """Creates the plot at layout rectangle ``rect_`` with these data limits."""
        self.panel = Panel(rect_, xlim, ylim)

    def axes(self, title, xlabel, yticks=None):
        """The frame, grid, ticks, title and x label; ``yticks`` = ``(values, labels)``."""
        p = self.panel
        (x0, x1), (y0, y1) = p.xlim, p.ylim
        xticks, auto_y = _matplotlib_ticks(p)
        yticks = yticks if yticks is not None else auto_y
        grid = blend(AXIS, GRID_ALPHA)
        group = VGroup(*(polyline(p, [x, x], [y0, y1], grid, GRID_LW) for x in xticks[0]),
                       *(polyline(p, [x0, x1], [y, y], grid, GRID_LW) for y in yticks[0]),
                       rect(p, x0, y0, x1 - x0, y1 - y0, None, AXIS, SPINE_LW))
        tick, gap = TICK_LENGTH / POINTS_PER_UNIT, (TICK_LENGTH + TICK_PAD) / POINTS_PER_UNIT
        labels = VGroup()
        for x, label in zip(*xticks, strict=True):
            at = p.point(x, y0)
            group.add(_tick(at, at + [0, -tick, 0]))
            labels.add(text(label, TICK_SIZE, INK_2, ha="center", va="top", at=at + [0, -gap, 0]))
        for y, label in zip(*yticks, strict=True):
            at = p.point(x0, y)
            group.add(_tick(at, at + [-tick, 0, 0]))
            labels.add(text(label, TICK_SIZE, INK_2, ha="right", va="center",
                            at=at + [-gap, 0, 0]))
        bottoms = [label.get_bottom()[1] for label in labels[:len(xticks[0])]]
        lowest = min(bottoms) if bottoms else p.point(x0, y0)[1] - gap
        below = lowest - LABEL_PAD / POINTS_PER_UNIT
        middle = p.point((x0 + x1) / 2, y0)
        group.add(labels,
                  text(title, TITLE_SIZE, INK,
                       at=p.point(x0, y1) + [0, TITLE_PAD / POINTS_PER_UNIT, 0]),
                  text(xlabel, LABEL_SIZE, INK_2, ha="center", va="top",
                       at=[middle[0], below, 0]))
        return group

    def marker(self, x, y, color):
        """A matplotlib ``"o"`` marker at data ``(x, y)``."""
        radius = MARKER_SIZE / 2 / POINTS_PER_UNIT / self.panel.dx(1)
        return circle(self.panel, x, y, radius, color, color, 1.0).set_z_index(MARKER_Z)


def _tick(start, end):
    return Line(start, end).set_stroke(MUTED, width=stroke_width(SPINE_LW))


def _matplotlib_ticks(panel):
    """``((x values, labels), (y values, labels))`` matplotlib gives an axes like ``panel``."""
    with Canvas() as canvas:
        ax = canvas.axes(panel.rect)
        ax.set_xlim(*panel.xlim)
        ax.set_ylim(*panel.ylim)
        ticks = []
        for axis, (lo, hi) in ((ax.xaxis, panel.xlim), (ax.yaxis, panel.ylim)):
            values = [v for v in axis.get_majorticklocs() if lo - 1e-9 <= v <= hi + 1e-9]
            ticks.append((values, axis.get_major_formatter().format_ticks(values)))
    return tuple(ticks)


def slopes(step, rects, fade):
    """Two plots against expert i's score: ``i = argmax p`` jumps, ``p_i`` is smooth."""
    i, scores = step.expert, step.logits
    others = np.delete(scores, i)
    z = np.linspace(scores[i] - SCORE_SPAN, scores[i] + SCORE_SPAN, CURVE_POINTS)
    runner_up = int(np.delete(np.arange(len(scores)), i)[others.argmax()])
    picked = np.where(z > others.max(), i, runner_up) + 1  # 1-based, as the experts are named
    p_i = np.exp(z) / (np.exp(z) + np.exp(others).sum())
    xlabel, n = f"expert {i + 1}'s score (the others fixed)", len(scores)
    jumps = Plot(rects[0], (z[0], z[-1]), (0.5, n + 0.5))
    smooth = Plot(rects[1], (z[0], z[-1]), (0, 1))
    frames = VGroup(jumps.axes(f"{ROUTING[1]}: a step, with nothing to follow", xlabel,
                               (range(1, n + 1), [f"expert {e}" for e in range(1, n + 1)])),
                    smooth.axes("$p_i$: smooth, with a slope everywhere", xlabel))
    curves = [polyline(jumps.panel, np.repeat(z, 2)[1:], np.repeat(picked, 2)[:-1], INK,
                       CURVE_LW),
              polyline(smooth.panel, z, p_i, INK, CURVE_LW)]
    slope = step.p_i * (1 - step.p_i)  # d p_i / d score_i
    ends = _inside(scores[i], step.p_i, slope, z[0], z[-1])
    tangent = polyline(smooth.panel, ends, [step.p_i + slope * (e - scores[i]) for e in ends],
                       EXPERT_COLORS[i], TANGENT_LW, dashes=TANGENT_DASHES)
    marks = [jumps.marker(scores[i], i + 1, EXPERT_COLORS[i]),
             smooth.marker(scores[i], step.p_i, EXPERT_COLORS[i])]
    moves = [window(FadeIn(frames), fade / 2, fade + INTRO),
             *(window(Create(curve), fade, CURVES_END) for curve in curves),
             window(Create(tangent), MARK_AT, MARK_AT + 2 * INTRO),
             *(window(GrowFromCenter(mark), MARK_AT, MARK_AT + INTRO) for mark in marks)]
    return Act([frames, *curves, tangent, *marks], moves)


def _inside(z0, p0, slope, lo, hi):
    """The ends of the tangent ``p0 + slope · (z - z0)`` inside the plot.

    That is ``z`` in ``[lo, hi]`` with the line between 0 and 1: matplotlib clips it to its axes.
    """
    if slope <= 0:
        return [lo, hi]
    return [max(lo, z0 - p0 / slope), min(hi, z0 + (1 - p0) / slope)]


def balance(panel, stats, fade):
    """``f_i`` and ``P_i`` of every expert in each layer, and the ``aux`` they make."""
    scale = BALANCE_HEIGHT / max(max(s.load.max(), s.mean_probs.max()) for s in stats)
    labels, bars, values = [], [], []
    for layer, s in enumerate(stats):
        x0 = DRAW_X + LAYER_PITCH * layer
        labels.append(panel.text(x0, HEADING_Y, f"layer {layer + 1}", 12, INK, weight="bold",
                                 va="center"))
        for e, color in enumerate(EXPERT_COLORS):
            x = x0 + 1 + BAR_GROUP * e
            for k, (value, fill) in enumerate(((s.load[e], color),
                                               (s.mean_probs[e], blend(color, MEAN_FADE)))):
                height = scale * value
                bars.append(rect(panel, x + BAR_STEP * k, BASE, BAR_W, height, fill))
                values.append(panel.text(x + BAR_STEP * k + BAR_W / 2, BASE + VALUE_LIFT + height,
                                         f"{value:.2f}", 9, INK, ha="center"))
            labels.append(panel.text(x + (BAR_STEP + BAR_W) / 2, EXPERT_Y, f"expert {e + 1}", 10,
                                     INK_2, ha="center", va="top"))
    labels.append(panel.text(DRAW_X, LEGEND_Y, BALANCE_LEGEND, 11, INK_2))
    moves = [window(FadeIn(VGroup(*labels)), fade / 2, fade + INTRO),
             window(LaggedStart(*(GrowFromEdge(bar, DOWN) for bar in bars), lag_ratio=0.08),
                    fade, 1 - 2 * INTRO),
             window(FadeIn(VGroup(*values), shift=UP * 0.05), 1 - 2.5 * INTRO, 1 - INTRO)]
    return Act([*labels, *bars, *values], moves)
