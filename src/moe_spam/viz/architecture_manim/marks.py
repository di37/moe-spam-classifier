"""Shapes the architecture video needs that ``manim_kit`` has no twin for.

* ``rounded``: matplotlib's ``"round"`` ``FancyBboxPatch`` drawn in data coordinates. Its
  corners are ``rounding`` data units across and ``rounding`` up, so on a panel whose units
  differ (the map, the detail panel) they are elliptical; they are drawn with the same
  quadratic curves matplotlib uses.
* ``span``: a rectangle from corner to corner, so it also works on the detail panel, whose
  y axis runs top down (``manim_kit.marks.rect`` places a bottom-left corner).
"""

import numpy as np
from manim import VMobject

from moe_spam.viz.manim_kit.marks import paint, polygon


def corners(left, bottom, right, top, rx, ry):
    """A rectangle's outline with quadratic corners ``rx`` across and ``ry`` up (units)."""
    def at(x, y):
        return np.array([x, y, 0.0])

    mob = VMobject()
    mob.start_new_path(at(left + rx, bottom))
    mob.add_line_to(at(right - rx, bottom))
    mob.add_quadratic_bezier_curve_to(at(right, bottom), at(right, bottom + ry))
    mob.add_line_to(at(right, top - ry))
    mob.add_quadratic_bezier_curve_to(at(right, top), at(right - rx, top))
    mob.add_line_to(at(left + rx, top))
    mob.add_quadratic_bezier_curve_to(at(left, top), at(left, top - ry))
    mob.add_line_to(at(left, bottom + ry))
    mob.add_quadratic_bezier_curve_to(at(left, bottom), at(left + rx, bottom))
    return mob


def screen_box(panel, x0, y0, x1, y1):
    """``(left, bottom, right, top)`` on screen of the data box ``(x0, y0)``-``(x1, y1)``."""
    a, b = panel.point(x0, y0), panel.point(x1, y1)
    return min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])


def rounded(panel, x0, y0, x1, y1, rounding, fill, edge=None, lw=0.0):
    """A ``"round,pad=0,rounding_size=rounding"`` box from data ``(x0, y0)`` to ``(x1, y1)``."""
    mob = corners(*screen_box(panel, x0, y0, x1, y1), panel.dx(rounding), panel.dy(rounding))
    return paint(mob, fill, edge, lw)


def span(panel, x0, y0, x1, y1, fill, edge=None, lw=0.0):
    """A rectangle from data ``(x0, y0)`` to ``(x1, y1)``, whichever way the axes run."""
    return polygon(panel, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], fill, edge, lw)
