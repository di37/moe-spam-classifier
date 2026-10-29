"""The equations down the left of the detail panel, and the moves between scenes' columns.

The column is written as ``router_panels.draw_equations`` writes it. When the next scene shows
the same equations, each one slides to its new place and colour; otherwise the old ones fade
out and the new ones are written. The lines that put a scene's numbers into its equation are
written in when the scene says.
"""

from manim import ReplacementTransform, VGroup, Write

from moe_spam.viz.how_it_works.router_panels import HEIGHT
from moe_spam.viz.manim_kit.stage import FadeAway, window
from moe_spam.viz.style import INK, INK_2, MUTED

EQUATION_SIZE, VALUE_SIZE = 19, 14
FIRST_Y, EQUATION_PITCH = HEIGHT - 2, 3.2
VALUE_PITCH, VALUE_LIFT, AFTER_VALUES = 2.3, 0.6, 0.6
EQUATION_X, VALUE_X = 1, 2


class Column(VGroup):
    """One scene's equations and the lines of numbers under the current one.

    Attributes:
        equations: The equations (``Glyphs``), in order.
        values: The lines of numbers (``Glyphs``), in order.
    """

    def __init__(self, equations, values):
        super().__init__(*equations, *values)
        self.equations = list(equations)
        self.values = list(values)


def column(panel, equations, current, values):
    """The column of ``equations``, ``current`` in ink with the lines ``values`` under it."""
    y, written, lines = FIRST_Y, [], []
    for k, equation in enumerate(equations):
        on = k == current
        written.append(panel.text(EQUATION_X, y, equation, EQUATION_SIZE, INK if on else MUTED,
                                  va="center"))
        y -= EQUATION_PITCH
        if on:
            for line in values:
                lines.append(panel.text(VALUE_X, y + VALUE_LIFT, line, VALUE_SIZE, INK_2,
                                        va="center"))
                y -= VALUE_PITCH
            y -= AFTER_VALUES
    return Column(written, lines)


def swap(old, new, fade, value_windows):
    """The animations from column ``old`` (None at first) to ``new``.

    Args:
        old: The column on screen, or None.
        new: The next scene's column.
        fade: The share of the beat the change takes.
        value_windows: ``(start, end)`` of the beat in which each of ``new.values`` is written.
    """
    if len(value_windows) != len(new.values):
        raise ValueError(f"{len(new.values)} lines of numbers need as many windows, "
                         f"got {len(value_windows)}")
    moves = []
    if old is None:
        moves.append(window(Write(VGroup(*new.equations)), 0, 2 * fade))
    elif [e.source for e in old.equations] == [e.source for e in new.equations]:
        moves += [window(ReplacementTransform(a, b), 0, fade)
                  for a, b in zip(old.equations, new.equations, strict=True)]
    else:
        moves += [window(FadeAway(VGroup(*old.equations)), 0, fade),
                  window(Write(VGroup(*new.equations)), fade, 2 * fade)]
    if old is not None and old.values:
        moves.append(window(FadeAway(VGroup(*old.values)), 0, fade / 2))
    moves += [window(Write(line), start, end)
              for line, (start, end) in zip(new.values, value_windows, strict=True)]
    return moves
