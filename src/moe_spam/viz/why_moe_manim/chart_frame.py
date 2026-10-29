"""A drawn matplotlib axes' frame as Manim shapes: grid, spines, ticks and every label.

``axes_frame`` reads a laid-out axes and draws what matplotlib drew around the data: the
visible grid lines and spines in their own colours and widths, the tick marks (pointing out,
as the project's style has them), and the tick labels, axis labels and titles in the boxes
matplotlib laid them out in. So a chart's frame matches its matplotlib frame, whatever the
formatter, tick side or title placement.
"""

from manim import Line, VGroup
from matplotlib.colors import to_hex
from matplotlib.text import Text

from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT
from moe_spam.viz.manim_kit.layout import stroke_width
from moe_spam.viz.manim_kit.marks import polyline
from moe_spam.viz.why_moe_manim.measure import in_view, measured_text

OUTWARD = {("x", 1): (0, -1), ("x", 2): (0, 1), ("y", 1): (-1, 0), ("y", 2): (1, 0)}


def axes_frame(axes, panel, renderer):
    """Everything matplotlib drew round ``axes``' data, as shapes in ``panel``.

    Args:
        axes: A matplotlib axes, laid out by a draw with ``renderer``.
        panel: The ``Panel`` with the axes' rectangle and limits.
        renderer: The renderer of that draw.

    Returns:
        ``VGroup(lines, labels)``: the grid, spines and tick marks, then every text.
    """
    lines, labels = VGroup(*_grid(axes, panel)), VGroup()
    for name, spine in axes.spines.items():
        if spine.get_visible():
            lines.add(_spine(panel, name, to_hex(spine.get_edgecolor()), spine.get_linewidth()))
    for axis_name, axis in (("x", axes.xaxis), ("y", axes.yaxis)):
        for loc, tick in _ticks(axes, axis_name, axis):
            lines.add(*_marks(panel, axis_name, loc, tick))
            labels.add(*(measured_text(label, renderer) for label in (tick.label1, tick.label2)
                         if label.get_visible() and label.get_text()))
        if axis.label.get_text():
            labels.add(measured_text(axis.label, renderer))
    labels.add(*(measured_text(title, renderer) for title in _titles(axes)))
    return VGroup(lines, labels)


def _ticks(axes, axis_name, axis):
    """``(location, Tick)`` of the major ticks matplotlib drew on ``axis``."""
    limits = axes.get_xlim() if axis_name == "x" else axes.get_ylim()
    locs = axis.get_majorticklocs()
    return [(float(loc), tick) for loc, tick in zip(locs, axis.get_major_ticks(len(locs)),
                                                   strict=True) if in_view(loc, limits)]


def _grid(axes, panel):
    """The visible grid lines, across the panel at each drawn tick."""
    (x0, x1), (y0, y1), lines = panel.xlim, panel.ylim, []
    for axis_name, axis in (("x", axes.xaxis), ("y", axes.yaxis)):
        for loc, tick in _ticks(axes, axis_name, axis):
            grid = tick.gridline
            if not grid.get_visible():
                continue
            xs, ys = ([loc, loc], [y0, y1]) if axis_name == "x" else ([x0, x1], [loc, loc])
            lines.append(polyline(panel, xs, ys, to_hex(grid.get_color()), grid.get_linewidth()))
    return lines


def _spine(panel, name, color, lw):
    """The spine ``name`` ("left", "right", "bottom" or "top") along the panel's edge."""
    (x0, x1), (y0, y1) = panel.xlim, panel.ylim
    xs, ys = {"left": ([x0, x0], [y0, y1]), "right": ([x1, x1], [y0, y1]),
              "bottom": ([x0, x1], [y0, y0]), "top": ([x0, x1], [y1, y1])}[name]
    return polyline(panel, xs, ys, color, lw)


def _marks(panel, axis_name, loc, tick):
    """The tick marks of one tick, on whichever sides matplotlib drew them."""
    (x0, x1), (y0, y1), marks = panel.xlim, panel.ylim, []
    for side, mark in ((1, tick.tick1line), (2, tick.tick2line)):
        length = mark.get_markersize() / POINTS_PER_UNIT
        if not mark.get_visible() or length <= 0:
            continue
        edge = {"x": (loc, y0 if side == 1 else y1), "y": (x0 if side == 1 else x1, loc)}
        start = panel.point(*edge[axis_name])
        dx, dy = OUTWARD[axis_name, side]
        marks.append(Line(start, start + [dx * length, dy * length, 0]).set_stroke(
            to_hex(mark.get_markeredgecolor()), width=stroke_width(mark.get_markeredgewidth())))
    return marks


def _titles(axes):
    """The axes' titles that say something (left, centre and right)."""
    return [child for child in axes.get_children() if isinstance(child, Text)
            and child not in axes.texts and child.get_text()]
