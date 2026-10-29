"""The bar charts on the right: what each feed-forward layer costs, and each model's mistakes.

They are drawn as ``why_moe.diagram.draw_cost_bars`` and ``draw_results`` draw them, on the
full-frame panel. Bars grow from their left ends to their real lengths, and a value is
written once its bar is (nearly) full, where matplotlib writes it. A chart's bars grow
together, so at every moment their lengths keep the proportions of the real values.
"""

from dataclasses import dataclass, field

from manim import LEFT, RIGHT, UP, AnimationGroup, FadeIn, GrowFromEdge, VGroup

from moe_spam.viz.manim_kit.change import NUDGE
from moe_spam.viz.manim_kit.marks import rect
from moe_spam.viz.manim_kit.stage import window
from moe_spam.viz.style import INK, INK_2, LAYER_COLORS
from moe_spam.viz.why_moe.diagram import BARS, LAYER_NAMES

# draw_cost_bars' places and sizes, which it writes inline
COST_HEADING, COST_HEADING_Y = "One feed-forward layer", 76.0
SECTIONS = (("Weights stored", 70.0, "weights"), ("Multiply-adds per token", 49.0,
                                                   "macs_per_token"))
ROW_DROP, ROW_PITCH, BAR_HALF, VALUE_GAP = 4.5, 4.2, 1.3, 1.0
HEADING_SIZE, SECTION_SIZE, ROW_SIZE = 13, 11.5, 10.5
# draw_results' places and sizes, which it writes inline
RESULTS_HEADING, RESULTS_HEADING_Y = "Test mistakes, of 1,027 messages (accuracy)", 70.0
RESULT_LENGTH, RESULT_TOP, RESULT_PITCH = 30.0, 62.0, 7.0
RESULT_INDENT, RESULT_HALF, RESULT_GAP, RESULT_SIZE = 6.0, 1.5, 1.0, 11
GROWN, VALUES_AT = 2 / 3, 0.6  # mirrors draw_results: bars full at t = 2/3, values from 0.6

INTRO = 0.1  # how long a scene's first shapes take to fade in


@dataclass
class Act:
    """What one scene draws on the right.

    Attributes:
        shown: The shapes it leaves on screen (a later scene takes them away).
        moves: The animations of its beat.
        named: Shapes the video keeps a hand on, by name.
    """

    shown: list
    moves: list
    named: dict = field(default_factory=dict)


class CostBars:
    """Weights stored and multiply-adds per token of each layer, one row per layer.

    Attributes:
        panel: The full-frame panel.
        costs: ``{"dense" | "wide" | "moe": LayerCost}``.
    """

    def __init__(self, panel, costs):
        """Creates the chart of ``costs``; nothing is drawn until a scene asks."""
        self.panel, self.costs = panel, costs
        self._top = max(max(c.weights, c.macs_per_token) for c in costs.values())

    def headings(self):
        """The chart's heading and the titles of its two sections."""
        label_x, p = BARS[0], self.panel
        return VGroup(p.text(label_x, COST_HEADING_Y, COST_HEADING, HEADING_SIZE, INK,
                             weight="bold", va="center"),
                      *(p.text(label_x, y0, title, SECTION_SIZE, INK_2, va="center")
                        for title, y0, _ in SECTIONS))

    def row(self, name, k, start, end):
        """Layer ``name``'s rows (the ``k``-th, from 0) in both sections, grown over a window.

        Returns:
            An ``Act``, its bars named ``(key, name)``.
        """
        label_x, bar_x, length = BARS
        labels, bars, values = [], [], []
        for _, y0, key in SECTIONS:
            value, y = getattr(self.costs[name], key), y0 - ROW_DROP - ROW_PITCH * k
            width = length * value / self._top
            labels.append(self.panel.text(label_x, y, LAYER_NAMES[name], ROW_SIZE, INK,
                                          va="center"))
            bars.append(rect(self.panel, bar_x, y - BAR_HALF, width, 2 * BAR_HALF,
                             LAYER_COLORS[name]))
            values.append(self.panel.text(bar_x + width + VALUE_GAP, y, f"{value:,}", ROW_SIZE,
                                          INK, va="center"))
        moves = grow(labels, bars, values, start, end)
        named = {(key, name): bar for (_, _, key), bar in zip(SECTIONS, bars, strict=True)}
        return Act([*labels, *bars, *values], moves, named)


def grow(labels, bars, values, start, end):
    """Labels fade in, bars grow from their left ends, and values come in as bars fill."""
    return [window(FadeIn(VGroup(*labels)), start, start + INTRO),
            window(AnimationGroup(*(GrowFromEdge(bar, LEFT) for bar in bars)), start, end),
            window(FadeIn(VGroup(*values), shift=RIGHT * NUDGE), end - INTRO, end)]


def results(panel, rows, fade):
    """Each model's test mistakes, as bars that grow in: ``rows`` = ``(name, errors, acc)``."""
    label_x, bar_x, _ = BARS
    worst = max(errors for _, errors, _ in rows)
    heading = panel.text(label_x, RESULTS_HEADING_Y, RESULTS_HEADING, HEADING_SIZE, INK,
                         weight="bold", va="center")
    names, bars, values = [heading], [], []
    for k, (name, errors, accuracy) in enumerate(rows):
        y, width = RESULT_TOP - RESULT_PITCH * k, RESULT_LENGTH * errors / worst
        names.append(panel.text(label_x, y, name, RESULT_SIZE, INK, va="center"))
        bars.append(rect(panel, bar_x + RESULT_INDENT, y - RESULT_HALF, width,
                         2 * RESULT_HALF, INK_2))
        values.append(panel.text(bar_x + RESULT_INDENT + RESULT_GAP + width, y,
                                 f"{errors}  ({accuracy:.1%})", RESULT_SIZE, INK, va="center"))
    moves = [window(FadeIn(VGroup(*names), shift=UP * NUDGE), fade / 2, fade + INTRO),
             window(AnimationGroup(*(GrowFromEdge(bar, LEFT) for bar in bars)), fade, GROWN),
             window(FadeIn(VGroup(*values), shift=RIGHT * NUDGE), VALUES_AT, VALUES_AT + INTRO)]
    return Act([*names, *bars, *values], moves, {"result bars": bars})
