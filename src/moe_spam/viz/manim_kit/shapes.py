"""Manim versions of ``viz/shapes.py`` and the travelling token of ``viz/motion.py``.

Each function takes the ``Panel`` the matplotlib version's axes would be (usually the whole
frame, 160 × 90 units) and returns the shapes as one group, in the matplotlib version's
places, sizes and colours. There is no ``alpha``: shapes fade in and out by animation. A
matplotlib ``zorder`` becomes the group's ``z_index``, so overlaps keep their order.
"""

from manim import VGroup, VMobject
from matplotlib.colors import to_hex

from moe_spam.viz.manim_kit.layout import stroke_width
from moe_spam.viz.manim_kit.marks import arrow as _arrow
from moe_spam.viz.manim_kit.marks import box as _box
from moe_spam.viz.manim_kit.marks import circle, dash_line, polyline
from moe_spam.viz.shapes import DOTS
from moe_spam.viz.style import AXIS, HIGHLIGHT, INK, INK_2, MUTED, SURFACE, ink_on

DOT_DASHES = DOTS[1]  # (on, off) per point of line width, as the dotted matplotlib lines
BOX_ROUND, PANEL_ROUND, BADGE_ROUND = 0.6, 1.6, 0.25
ARROW_HEAD = 11
PLUS_ARM = 0.6  # the ⊕'s arms, as a share of its radius
LEADER_GAP = 0.6  # a note's leader starts this far from the text's anchor
PULSE_RADIUS, PULSE_SIZE, PULSE_LIFT, PULSE_GAP = 0.75, 10, 1.3, 0.6
PANEL_Z, LINE_Z, BOX_Z, TEXT_Z, BADGE_Z, BADGE_TEXT_Z, PULSE_Z = 1, 2, 3, 4, 5, 6, 6


def box(panel, cx, cy, w, h, label, fill=SURFACE, lit=False, fontsize=11):
    """A rounded box centred on ``(cx, cy)``, with ``label`` in the middle."""
    shape = _box(panel, cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2, BOX_ROUND,
                 HIGHLIGHT if lit and fill == SURFACE else fill, INK if lit else INK_2,
                 2.2 if lit else 1.0).set_z_index(BOX_Z)
    words = panel.text(cx, cy, label, fontsize, ink_on(fill) if fill != SURFACE else INK,
                       weight="bold" if lit else "normal", ha="center", va="center",
                       linespacing=1.15).set_z_index(TEXT_Z)
    return VGroup(shape, words)


def panel_box(panel, x0, y0, x1, y1, fill=SURFACE, edge=AXIS, dotted=False, lw=1.2):
    """A rounded panel behind a group of boxes; dotted for a zoomed-in part."""
    if not dotted:
        return _box(panel, x0, x1, y0, y1, PANEL_ROUND, fill, edge, lw).set_z_index(PANEL_Z)
    back = _box(panel, x0, x1, y0, y1, PANEL_ROUND, fill)
    outline = _box(panel, x0, x1, y0, y1, PANEL_ROUND, None, edge, lw)
    return VGroup(back, dash_line(outline, lw, DOT_DASHES)).set_z_index(PANEL_Z)


def arrow(panel, start, end, color=MUTED, lw=1.2, dashed=False, zorder=LINE_Z):
    """An arrow from ``start`` to ``end``."""
    return _arrow(panel, [start, end], ARROW_HEAD, color, lw, dashed).set_z_index(zorder)


def line(panel, points, color=MUTED, lw=1.2, dotted=False, zorder=LINE_Z):
    """A plain line through ``points``."""
    xs, ys = zip(*points, strict=True)
    return polyline(panel, xs, ys, color, lw, DOT_DASHES if dotted else None).set_z_index(zorder)


def plus(panel, cx, cy, r, lit=False):
    """The ⊕ where a residual connection is added back."""
    ring = circle(panel, cx, cy, r, SURFACE, INK if lit else INK_2, 2 if lit else 1.2)
    arm = r * PLUS_ARM
    cross = VGroup(line(panel, [(cx - arm, cy), (cx + arm, cy)], INK_2, 1.2),
                   line(panel, [(cx, cy - arm), (cx, cy + arm)], INK_2, 1.2))
    return VGroup(ring.set_z_index(TEXT_Z), cross.set_z_index(BADGE_Z))


def note(panel, x, y, text, leader_to=None, ha="left", fontsize=10.5):
    """An annotation, with a dotted leader to ``leader_to`` if given."""
    words = panel.text(x, y, text, fontsize, INK, ha=ha, va="center",
                       linespacing=1.2).set_z_index(TEXT_Z)
    if leader_to is None:
        return VGroup(words)
    start = (x + (LEADER_GAP if ha == "right" else -LEADER_GAP), y) if ha != "center" else (x, y)
    return VGroup(words, line(panel, [start, leader_to], INK_2, 1.1, dotted=True))


def brace(panel, x, y0, y1, depth=1.2):
    """A curly brace on the left of ``x``, from ``y0`` up to ``y1``."""
    mid, d = (y0 + y1) / 2, depth
    p = panel.point
    curve = VMobject()
    curve.start_new_path(p(x, y1))
    curve.add_quadratic_bezier_curve_to(p(x - d / 2, y1), p(x - d / 2, y1 - d))
    curve.add_line_to(p(x - d / 2, mid + d))
    curve.add_quadratic_bezier_curve_to(p(x - d / 2, mid), p(x - d, mid))
    curve.add_quadratic_bezier_curve_to(p(x - d / 2, mid), p(x - d / 2, mid - d))
    curve.add_line_to(p(x - d / 2, y0 + d))
    curve.add_quadratic_bezier_curve_to(p(x - d / 2, y0), p(x, y0))
    curve.set_stroke(to_hex(INK), width=stroke_width(1.6)).set_fill(opacity=0)
    return curve.set_z_index(BOX_Z)


def badge(panel, x, y, text, color, size=1.9):
    """A small filled square with ``text``, centred on ``(x, y)``: an expert's number."""
    square = _box(panel, x - size / 2, x + size / 2, y - size / 2, y + size / 2, BADGE_ROUND,
                  color).set_z_index(BADGE_Z)
    words = panel.text(x, y, text, 9.5, ink_on(color), weight="bold", ha="center",
                       va="center").set_z_index(BADGE_TEXT_Z)
    return VGroup(square, words)


def pulse(panel, x, y, label, radius=PULSE_RADIUS, fontsize=PULSE_SIZE, lift=PULSE_LIFT,
          side="above"):
    """The travelling token at ``(x, y)``, with its ``label`` above it or on its left.

    The dot is the group's first shape, so ``group[0].get_center()`` is where the token is.
    """
    dot = circle(panel, x, y, radius, INK, SURFACE, 1.5)
    if side == "left":
        words = panel.text(x - radius - PULSE_GAP, y, label, fontsize, INK, weight="bold",
                           ha="right", va="center")
    else:
        words = panel.text(x, y + lift, label, fontsize, INK, weight="bold", ha="center")
    return VGroup(dot, words).set_z_index(PULSE_Z)


def move_pulse(token, panel, x, y):
    """Moves a ``pulse`` group so its dot is at data ``(x, y)``."""
    return token.shift(panel.point(x, y) - token[0].get_center())

