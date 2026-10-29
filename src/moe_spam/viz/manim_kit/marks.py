"""Manim versions of the matplotlib marks the videos use: boxes, arrows, cells, bars, lines.

Every mark is placed in a ``Panel``'s data coordinates and sized like its matplotlib
original: line widths in points, arrow heads as ``"-|>"`` draws them (0.4 × the mutation
scale long, 0.4 × wide), and arrows stopping 2 points short of both ends.
"""

import numpy as np
from manim import (
    Circle,
    DashedVMobject,
    Polygon,
    Rectangle,
    RoundedRectangle,
    VGroup,
    VMobject,
)
from matplotlib.colors import to_hex

from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT
from moe_spam.viz.manim_kit.layout import stroke_width
from moe_spam.viz.panels import CELL_FILL, cell_grey

HEAD_LENGTH, HEAD_HALF_WIDTH = 0.4, 0.2  # of the mutation scale, as matplotlib's "-|>"
SHRINK = 2.0  # points: FancyArrowPatch's default gap at both ends
DASHES = (3.0, 3.0)  # points on, then off, per point of line width: the (0, (3, 3)) style


def paint(mob, fill, edge=None, lw=0.0):
    """Fills ``mob`` (``fill`` None: hollow) and strokes it.

    Without an edge, drawing it in (``Write``, ``Create``) traces its outline in its fill colour.
    """
    if fill is not None:
        mob.set_fill(to_hex(fill), opacity=1)
    else:
        mob.set_fill(opacity=0)
    if edge is None or lw == 0:
        return mob.set_stroke(color=to_hex(fill) if fill is not None else None, width=0)
    return mob.set_stroke(color=to_hex(edge), width=stroke_width(lw))


def box(panel, x0, x1, y0, y1, rounding, fill, edge=None, lw=0.0):
    """A rounded box from ``(x0, y0)`` to ``(x1, y1)``, its corners ``rounding`` data units."""
    width, height = panel.dx(x1 - x0), panel.dy(y1 - y0)
    radius = min(panel.dx(rounding), panel.dy(rounding), width / 2, height / 2)
    mob = RoundedRectangle(corner_radius=radius, width=width, height=height)
    mob.move_to(panel.point((x0 + x1) / 2, (y0 + y1) / 2))
    return paint(mob, fill, edge, lw)


def polygon(panel, points, fill, edge=None, lw=0.0):
    """A polygon through data ``points``."""
    return paint(Polygon(*(panel.point(x, y) for x, y in points)), fill, edge, lw)


def rect(panel, x, y, width, height, fill, edge=None, lw=0.0):
    """A rectangle with its bottom-left corner at data ``(x, y)``."""
    mob = Rectangle(width=max(panel.dx(width), 1e-6), height=max(panel.dy(height), 1e-6))
    mob.move_to(panel.point(x, y), aligned_edge=np.array([-1.0, -1.0, 0.0]))
    return paint(mob, fill, edge, lw)


def circle(panel, x, y, radius, fill, edge=None, lw=0.0):
    """A disc of ``radius`` data units (measured across) centred on data ``(x, y)``."""
    return paint(Circle(radius=panel.dx(radius)).move_to(panel.point(x, y)), fill, edge, lw)


def polyline(panel, xs, ys, color, lw, dashes=None):
    """A line through data points ``zip(xs, ys)``, dashed ``(on, off)`` if ``dashes`` is given.

    Dashes are in points per point of line width, as matplotlib's line styles.
    """
    mob = VMobject().set_points_as_corners([panel.point(x, y) for x, y in zip(xs, ys,
                                                                                strict=True)])
    mob.set_stroke(to_hex(color), width=stroke_width(lw)).set_fill(opacity=0)
    return dash_line(mob, lw, dashes) if dashes else mob


def cells(panel, x0, y0, values, cell_w, cell_h, cols, vmax):
    """Numbers as grey cells, ``cols`` per row from the top, as ``panels.draw_cells`` draws."""
    group = VGroup()
    for k, value in enumerate(values):
        row, col = divmod(k, cols)
        grey = cell_grey(value, vmax)
        group.add(rect(panel, x0 + col * cell_w, y0 - row * cell_h, cell_w * CELL_FILL,
                       cell_h * CELL_FILL, (grey, grey, grey)))
    return group


def arrow(panel, points, head, color="#000000", lw=1.0, dashed=False):
    """A ``"-|>"`` arrow along data ``points``: two for a straight one, three for a curve.

    Args:
        panel: The panel the points are in.
        points: ``[start, end]``, or ``[start, control, end]`` of a quadratic curve.
        head: The arrow's mutation scale, in points.
        color: Its colour.
        lw: Its line width, in points.
        dashed: Whether the shaft is dashed.

    Returns:
        ``VGroup(shaft, head)``.
    """
    ends = [panel.point(x, y) for x, y in points]
    first, last = _unit(ends[1] - ends[0]), _unit(ends[-1] - ends[-2])
    start = ends[0] + first * SHRINK / POINTS_PER_UNIT
    tip = ends[-1] - last * SHRINK / POINTS_PER_UNIT
    base = tip - last * HEAD_LENGTH * head / POINTS_PER_UNIT
    shaft = VMobject()
    if len(ends) == 3:
        shaft.set_points([start, *(_quadratic_handles(start, ends[1], base)), base])
    else:
        shaft.set_points_as_corners([start, base])
    shaft.set_stroke(to_hex(color), width=stroke_width(lw)).set_fill(opacity=0)
    across = np.array([-last[1], last[0], 0.0]) * HEAD_HALF_WIDTH * head / POINTS_PER_UNIT
    tip_mob = paint(Polygon(tip, base + across, base - across), color, color, lw)
    return VGroup(dash_line(shaft, lw, DASHES) if dashed else shaft, tip_mob)


def _quadratic_handles(start, control, end):
    """The two cubic handles of the quadratic Bézier ``start, control, end``."""
    return start + 2 / 3 * (control - start), end + 2 / 3 * (control - end)


def dash_line(mob, lw, dashes):
    """``mob`` (a stroked shape) dashed ``(on, off)`` points per point of line width."""
    on, off = dashes
    period = (on + off) * lw / POINTS_PER_UNIT
    return DashedVMobject(mob, num_dashes=max(1, round(mob.get_arc_length() / period)),
                          dashed_ratio=on / (on + off))


def _unit(vector):
    length = float(np.linalg.norm(vector))
    return vector / length if length else np.array([1.0, 0.0, 0.0])
