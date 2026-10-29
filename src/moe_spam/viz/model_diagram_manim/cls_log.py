"""The [CLS] log beside the stack, as ``model_diagram.cls_log.draw_cls_log`` draws it.

Each row is written as the token reaches its step, at the moments the matplotlib video fades
it in. Its words slide in, a strip of numbers comes in cell by cell, the router's bars and the
p(spam) gauge grow from zero to their real values, and the highlight behind the current row
slides down to the next row instead of jumping.
"""

import numpy as np
from manim import (
    LEFT,
    RIGHT,
    Create,
    FadeIn,
    GrowFromEdge,
    LaggedStart,
    Succession,
    Transform,
    VGroup,
    Wait,
)

from moe_spam.viz.manim_kit.change import NUDGE
from moe_spam.viz.manim_kit.marks import box, cells, polyline, rect
from moe_spam.viz.manim_kit.stage import window
from moe_spam.viz.model_diagram.cls_log import CHART_W, CHART_X, LOG, TITLE
from moe_spam.viz.style import AXIS, EXPERT_COLORS, HIGHLIGHT, INK, INK_2

# where draw_cls_log puts things, in the full frame's data units
TITLE_LIFT, PAD_X, PAD_TOP, PAD_BOTTOM, ROUNDING = 2.6, 0.8, 0.2, 0.6, 0.8
TEXT_X, NAME_DROP, TEXT_DROP, CHART_DROP = 0.6, 1.6, 4.4, 4.2
STRIP_DROP, STRIP_H = 1.2, 2.4
BAR_LIFT, BAR_PITCH, BAR_X, BAR_H, BAR_LENGTH, VALUE_X, BAR_LW = 2.0, 2.1, 7.5, 1.5, 20.0, 8.2, 1.4
GAUGE_INSET, GAUGE_H, LINE_REACH, GAUGE_GAP, GAUGE_LW = 4.0, 2.0, 1.6, 0.6, 1.2
TITLE_SIZE, NAME_SIZE, TEXT_SIZE, CHART_SIZE = 12.5, 11, 10.5, 9
PATCH_LW = 1.0  # matplotlib's default patch line width
BACK_Z, PATCH_Z, LINE_Z, TEXT_Z = 0, 1, 2, 3  # the highlight, then matplotlib's zorders
CELL_LAG = 0.1  # a strip's cells come in one after another, this much overlapped


class ClsLog:
    """The log's shapes, row by row, and the moves that write it.

    Attributes:
        heading: The log's title.
        rows: One group per row: its name and what happened.
        charts: ``{row key: group}`` of the rows with a chart.
        bars: ``{row key: [bar]}`` of the router rows, one bar per expert.
        gauge: The p(spam) gauge's filled part.
        highlight: The box behind the current row.
    """

    def __init__(self, panel, rows):
        """Draws the log of ``rows`` (``cls_rows``) in ``panel``, the full frame."""
        self.panel, self._rows = panel, rows
        left, _, top, _ = LOG
        self.heading = panel.text(left, top + TITLE_LIFT, TITLE, TITLE_SIZE, INK, weight="bold",
                                  va="center").set_z_index(TEXT_Z)
        self.rows = [self._words(k, row) for k, row in enumerate(rows)]
        self.charts, self.bars, self.gauge = {}, {}, None
        self._looks = [self._highlight(k) for k in range(len(rows))]
        self.highlight = self._looks[0].copy()

    def shown(self):
        """Every shape of the log."""
        return [self.heading, *self.rows, self.highlight, *self.charts.values()]

    def write(self, windows, chart_ends):
        """The moves that write each row in its window, and grow its chart until its end.

        Args:
            windows: ``(start, end)`` of each row's words, as shares of the beat.
            chart_ends: When each row's chart is done.
        """
        moves = []
        for k, (row, (start, end), chart_end) in enumerate(zip(self._rows, windows, chart_ends,
                                                                strict=True)):
            mark = FadeIn(self.highlight) if k == 0 else Transform(self.highlight, self._looks[k])
            moves += [window(mark, start, end),
                      window(FadeIn(self.rows[k], shift=RIGHT * NUDGE), start, end)]
            if row.kind:
                parts = getattr(self, f"_{row.kind}")(k, row, end, chart_end)
                moves += [window(move, start, part_end) for move, part_end in parts]
        return moves

    def _top(self, k):
        _, _, top, height = LOG
        return top - height * k

    def _words(self, k, row):
        left, y = LOG[0] + TEXT_X, self._top(k)
        return VGroup(
            self.panel.text(left, y - NAME_DROP, row.title, NAME_SIZE, INK, weight="bold",
                            va="center"),
            self.panel.text(left, y - TEXT_DROP, row.text, TEXT_SIZE, INK_2, va="center"),
        ).set_z_index(TEXT_Z)

    def _highlight(self, k):
        left, right, _, height = LOG
        y = self._top(k)
        return box(self.panel, left - PAD_X, right + PAD_X, y - height + PAD_BOTTOM, y + PAD_TOP,
                   ROUNDING, HIGHLIGHT, AXIS, PATCH_LW).set_z_index(BACK_Z)

    def _strip(self, k, row, _end, chart_end):
        """Numbers as one row of grey cells, coming in left to right."""
        values = np.asarray(row.values)
        y = self._top(k) - CHART_DROP
        strip = cells(self.panel, CHART_X, y - STRIP_DROP, values, CHART_W / len(values),
                      STRIP_H, len(values), np.abs(values).max()).set_z_index(PATCH_Z)
        self.charts[row.key] = strip
        return [(LaggedStart(*map(FadeIn, strip), lag_ratio=CELL_LAG), chart_end)]

    def _bars(self, k, row, end, chart_end):
        """The router's probabilities, growing to their lengths; the chosen one outlined."""
        y, chosen = self._top(k) - CHART_DROP, int(np.argmax(row.values))
        labels, bars, values = VGroup(), [], VGroup()
        for e, (p, color) in enumerate(zip(row.values, EXPERT_COLORS, strict=True)):
            yy = y + BAR_LIFT - BAR_PITCH * e
            labels.add(self.panel.text(CHART_X, yy, f"expert {e + 1}", CHART_SIZE, color,
                                       weight="bold", va="center"))
            bars.append(rect(self.panel, CHART_X + BAR_X, yy - BAR_H / 2, BAR_LENGTH * p, BAR_H,
                             color, INK if e == chosen else None, BAR_LW).set_z_index(PATCH_Z))
            values.add(self.panel.text(CHART_X + VALUE_X + BAR_LENGTH * p, yy, f"{p:.2f}",
                                       CHART_SIZE, INK, va="center"))
        self.bars[row.key] = bars
        self.charts[row.key] = VGroup(labels.set_z_index(TEXT_Z), *bars,
                                      values.set_z_index(TEXT_Z))
        grow = LaggedStart(*(GrowFromEdge(bar, LEFT) for bar in bars), lag_ratio=CELL_LAG)
        values_in = Succession(Wait(), FadeIn(values))  # half way on, as the bars grow
        return [(FadeIn(labels), end), (grow, chart_end), (values_in, chart_end)]

    def _gauge(self, k, row, end, chart_end):
        """p(spam) as a bar from 0 (ham) to 1 (spam), filling up to its value."""
        (p,) = row.values
        y, x0, w = self._top(k) - CHART_DROP, CHART_X + GAUGE_INSET, CHART_W - 2 * GAUGE_INSET
        back = rect(self.panel, x0, y - GAUGE_H / 2, w, GAUGE_H, HIGHLIGHT, AXIS, PATCH_LW)
        self.gauge = rect(self.panel, x0, y - GAUGE_H / 2, w * p, GAUGE_H, INK_2)
        middle = polyline(self.panel, [x0 + w / 2] * 2, [y - LINE_REACH, y + LINE_REACH], INK,
                          GAUGE_LW).set_z_index(LINE_Z)
        ends = VGroup(
            self.panel.text(x0 - GAUGE_GAP, y, "ham", CHART_SIZE, INK_2, ha="right", va="center"),
            self.panel.text(x0 + w + GAUGE_GAP, y, "spam", CHART_SIZE, INK_2, va="center"),
        ).set_z_index(TEXT_Z)
        frame = VGroup(back.set_z_index(PATCH_Z), ends)
        self.charts[row.key] = VGroup(frame, self.gauge.set_z_index(PATCH_Z), middle)
        return [(FadeIn(frame), end), (Create(middle), end),
                (GrowFromEdge(self.gauge, LEFT), chart_end)]
