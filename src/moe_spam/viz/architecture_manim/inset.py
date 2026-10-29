"""The small routing triangle of layer 2's router step, as ``Ternary.draw_inset`` draws it.

The inset's axes keep an equal aspect, so matplotlib shrinks them inside ``INSET_RECT``; the
panel here is the box matplotlib ends up with. Its markers are sized like scatter markers:
``s`` is the square of the marker's size in points.
"""

import math
from dataclasses import dataclass

from manim import VGroup

from moe_spam.viz.architecture.video import INSET_RECT
from moe_spam.viz.canvas import FOOTER_BAND, Canvas
from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT
from moe_spam.viz.manim_kit.layout import Panel
from moe_spam.viz.manim_kit.marks import circle, polygon, polyline
from moe_spam.viz.style import AXIS, EXPERT_COLORS, INK, INK_2, MUTED, SURFACE, blend, ink_on
from moe_spam.viz.ternary import TERRITORY_ALPHA, Ternary

# These mirror the numbers written into Ternary.draw_inset.
XLIM, YLIM = (-0.1, 1.1), (-0.32, 0.98)
KITE_ALPHA = TERRITORY_ALPHA * 1.6
CORNER_S, CENTRE_S, POINT_S = 170, 60, 90  # scatter sizes, points squared
RING_LW, CENTRE_LW = 2, 1
NUMBER_SIZE, ROUTER_SIZE, EXPERTS_SIZE = 9, 10, 9
TEXT_X, ROUTER_Y, EXPERTS_Y = 0.5, -0.17, -0.29
POINT_Z = 5  # the router's point draws over the centre's cross


def inset_panel():
    """The inset's panel: ``INSET_RECT`` as matplotlib shrinks it to keep an equal aspect."""
    with Canvas() as canvas:
        ax = canvas.axes(INSET_RECT)
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_aspect("equal")
        ax.apply_aspect()
        left, bottom, width, height = ax.get_position().bounds
    keep = 1 - FOOTER_BAND  # the figure box back in layout fractions, as Panel takes them
    return Panel((left, (bottom - FOOTER_BAND) / keep, width, height / keep), XLIM, YLIM)


@dataclass(frozen=True)
class Inset:
    """The inset's parts, as the video brings them in.

    Attributes:
        triangle: The territories, the outline, the centre's cross and the numbered corners.
        point: Where the router puts this message's ``[CLS]``.
        numbers: The router's three probabilities, and which expert each is for.
    """

    triangle: VGroup
    point: VGroup
    numbers: VGroup

    @property
    def shapes(self):
        """Every part, for the video to keep track of."""
        return [self.triangle, self.point, self.numbers]


def marker(panel, x, y, s, fill, edge=None, lw=0.0):
    """A scatter ``"o"`` marker of size ``s`` (points squared) at data ``(x, y)``."""
    radius = math.sqrt(s) / 2 / POINTS_PER_UNIT / panel.dx(1)
    return circle(panel, x, y, radius, fill, edge, lw)


def inset(panel, probs):
    """The inset of one ``[CLS]`` decision, the router's probabilities ``probs``."""
    triangle = VGroup(*(polygon(panel, Ternary.kite(i), blend(color, KITE_ALPHA))
                        for i, color in enumerate(EXPERT_COLORS)))
    triangle.add(polygon(panel, Ternary.CORNERS, None, AXIS, 1))
    arm = math.sqrt(CENTRE_S) / 2 / POINTS_PER_UNIT
    cx, cy = Ternary.CENTRE
    triangle.add(polyline(panel, [cx - arm / panel.dx(1), cx + arm / panel.dx(1)], [cy, cy],
                          MUTED, CENTRE_LW),
                 polyline(panel, [cx, cx], [cy - arm / panel.dy(1), cy + arm / panel.dy(1)],
                          MUTED, CENTRE_LW))
    for i, color in enumerate(EXPERT_COLORS):
        x, y = Ternary.CORNERS[i]
        triangle.add(marker(panel, x, y, CORNER_S, color, SURFACE, RING_LW),
                     panel.text(x, y, str(i + 1), NUMBER_SIZE, ink_on(color), weight="bold",
                                ha="center", va="center"))
    x, y = Ternary.xy(probs[None])[0]
    point = VGroup(marker(panel, x, y, POINT_S, INK, SURFACE, RING_LW)).set_z_index(POINT_Z)
    numbers = VGroup(
        panel.text(TEXT_X, ROUTER_Y, "router: " + "  ".join(f"{p:.2f}" for p in probs),
                   ROUTER_SIZE, INK, ha="center"),
        panel.text(TEXT_X, EXPERTS_Y, "(experts 1, 2, 3)", EXPERTS_SIZE, INK_2, ha="center"))
    return Inset(triangle, point, numbers)
