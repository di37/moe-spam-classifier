"""Where things go on a Manim frame: the matplotlib layouts, mapped onto the same canvas.

The frame is the 16 × 9 inch canvas, one unit per inch, with the origin at its centre. A
layout's figure fractions go above the footer strip exactly as ``Canvas`` puts them, and a
``Panel`` is an axes rectangle with data limits, as the matplotlib videos draw in.
"""

import numpy as np
from manim import VGroup

from moe_spam.viz.canvas import (
    CAPTION_SIZE,
    FOOTER_BAND,
    FOOTER_MARGIN,
    HEADING_SIZE,
    NOTE_SIZE,
    TITLE_SIZE,
    TITLE_Y,
    above_footer,
)
from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT, text, wrapped
from moe_spam.viz.style import DPI, FIGURE_PX, FOOTER, FOOTER_SIZE, INK, INK_2, MUTED, SOURCE_NOTE

FRAME_WIDTH, FRAME_HEIGHT = FIGURE_PX[0] / DPI, FIGURE_PX[1] / DPI
CAIRO_LINE_WIDTH = 0.01  # Manim's Camera draws a stroke_width of 1 as 0.01 units wide


def figure_point(fx, fy):
    """The Manim point at figure fractions ``(fx, fy)`` of the whole frame."""
    return np.array([(fx - 0.5) * FRAME_WIDTH, (fy - 0.5) * FRAME_HEIGHT, 0.0])


def layout_point(x, y):
    """The Manim point at layout fractions ``(x, y)``: as ``Canvas.text`` places text."""
    return figure_point(x, above_footer(y))


def stroke_width(points):
    """Manim's stroke width for a matplotlib line width of ``points``."""
    return points / POINTS_PER_UNIT / CAIRO_LINE_WIDTH


class Panel:
    """An axes rectangle of a layout and its data limits, as ``Canvas.axes`` would place it.

    Attributes:
        rect: ``[left, bottom, width, height]`` in layout fractions.
        xlim: The data range across it.
        ylim: The data range up it.
    """

    def __init__(self, rect, xlim, ylim):
        """Creates the panel; see the attributes."""
        self.rect = tuple(rect)
        self.xlim = tuple(xlim)
        self.ylim = tuple(ylim)
        left, bottom, width, height = rect
        self._origin = figure_point(left, above_footer(bottom))
        self._size = np.array([width * FRAME_WIDTH, height * (1 - FOOTER_BAND) * FRAME_HEIGHT])

    def point(self, x, y):
        """The Manim point of data coordinates ``(x, y)``."""
        fx = (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0])
        fy = (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0])
        return self._origin + [fx * self._size[0], fy * self._size[1], 0.0]

    def dx(self, length):
        """A data length across the panel, in units (also when the axis runs right to left)."""
        return length / abs(self.xlim[1] - self.xlim[0]) * self._size[0]

    def dy(self, length):
        """A data length up the panel, in units (also when the axis runs top down)."""
        return length / abs(self.ylim[1] - self.ylim[0]) * self._size[1]

    def text(self, x, y, string, size, color=INK, **style):
        """``string`` anchored at data coordinates ``(x, y)``; see ``glyphs.text``."""
        return text(string, size, color, at=self.point(x, y), **style)


def footer():
    """The author line and the data credit, in the strip along the bottom of every frame."""
    y = FOOTER_BAND / 2
    return VGroup(
        text(FOOTER, FOOTER_SIZE, MUTED, va="center", at=figure_point(FOOTER_MARGIN, y)),
        text(SOURCE_NOTE, FOOTER_SIZE, MUTED, ha="right", va="center",
             at=figure_point(1 - FOOTER_MARGIN, y)))


def title(string):
    """The frame's title, top left, as ``Canvas.title`` writes it."""
    return text(string, TITLE_SIZE, INK, weight="bold", at=layout_point(FOOTER_MARGIN, TITLE_Y))


def note(string):
    """The note at the top right (the scene's title), as ``Canvas.title`` writes it."""
    return text(string, NOTE_SIZE, INK_2, ha="right", at=layout_point(1 - FOOTER_MARGIN, TITLE_Y))


def heading(x, y, string):
    """A section heading at layout ``(x, y)``, as ``Canvas.heading`` writes it."""
    return text(string, HEADING_SIZE, INK, weight="bold", at=layout_point(x, y))


def caption(x, y, string, chars):
    """``string`` wrapped at ``chars`` characters, hanging from layout ``(x, y)``."""
    return wrapped(string, chars, CAPTION_SIZE, INK_2, va="top", at=layout_point(x, y))
