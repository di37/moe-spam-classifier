"""The multiply-adds chart while the message streams: bars and numbers that count tokens.

It is the matplotlib video's top chart in the counted scenes, "Multiply-adds so far (k of n
tokens)", with its title, bars and numbers held in slots whose content is rebuilt as tokens are
counted. The title and the numbers count a token as soon as it goes in, as the matplotlib video
counts it, and its multiply-adds grow into each bar at once (``StreamState.worked``), so a bar
shows the work its number counts and never work for a token that has not gone in.
"""

from dataclasses import replace

from manim import RIGHT, FadeIn, VGroup

from moe_spam.viz.inference.lanes import amount
from moe_spam.viz.inference_manim.charts import (
    BarChart,
    axis_line,
    bar,
    draw_words,
    frame_in,
)
from moe_spam.viz.inference_manim.slot import Slot
from moe_spam.viz.manim_kit.change import NUDGE
from moe_spam.viz.manim_kit.layout import Panel
from moe_spam.viz.manim_kit.stage import window

COUNT_TITLE = "Multiply-adds so far ({counted} of {n} tokens)"  # the matplotlib video's title
VALUE_GAP = 0.015  # draw_bars writes a value this share of the axis past its bar's end


class Counter:
    """The work chart of the counted scenes, on screen.

    Attributes:
        layout: The ``ChartLayout`` it starts from (no token counted yet).
        chart: The ``BarChart`` on screen; its title, bars and numbers are ``Slot`` s.
    """

    def __init__(self, layout, costs, n):
        """Creates the chart for ``n`` tokens of layers costing ``costs``, none counted."""
        self.layout, self._n = layout, n
        self._macs = [costs[key].macs_per_token for key in layout.keys]
        panel = Panel(layout.rect, layout.xlim, layout.ylim)
        self.chart = BarChart(layout, panel, axis_line(panel, layout.spine),
                              tuple(map(draw_words, layout.ticks)), Slot(),
                              tuple(Slot() for _ in layout.keys),
                              tuple(Slot() for _ in layout.keys))
        self._glyphs = {}
        self.show(0.0, 0)

    def appear(self, start, end):
        """The moves that bring the chart in, its numbers last."""
        middle = (start + end) / 2
        return frame_in(self.chart, start, middle) + [
            window(FadeIn(VGroup(*self.chart.bars, *self.chart.values), shift=RIGHT * NUDGE),
                   middle, end)]

    def show(self, worked, counted):
        """Shows ``worked`` tokens of work in the bars and ``counted`` in the title and numbers."""
        chart, x_max = self.chart, self.layout.xlim[1]
        title = COUNT_TITLE.format(counted=counted, n=self._n)
        chart.title.hold(title, draw_words, replace(self.layout.title, string=title))
        for slot, label, macs, (middle, _, height, color), words in zip(
                chart.bars, chart.values, self._macs, self.layout.bars, self.layout.values,
                strict=True):
            length = worked * macs
            slot.hold(length, bar, chart.panel, middle, length, height, color)
            number = amount(counted * macs)
            x, y, _ = chart.panel.point(length + VALUE_GAP * x_max, middle)
            label.hold((number, x), self._label, words, number, x, y)

    def _label(self, words, number, x, y):
        """``number`` written as ``words`` is, anchored at ``(x, y)`` (built once per number)."""
        if number not in self._glyphs:
            self._glyphs[number] = draw_words(replace(words, string=number, anchor=(0.0, 0.0)))
        return self._glyphs[number].copy().shift([x, y, 0.0])
