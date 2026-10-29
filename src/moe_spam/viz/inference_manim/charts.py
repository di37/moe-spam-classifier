"""The bar charts beside the lanes, read off the matplotlib video's own frame and drawn in Manim.

``inference.lanes.draw_bars`` draws each chart as a matplotlib axes: horizontal bars, their
values past their ends, the rows' names on the left and a title above. To match it, the chart
is first drawn by the matplotlib video itself, on a canvas that is never saved, and its axes are
read: the data limits, the bars, and every text with its anchor, alignment, size and colour.
The Manim chart writes those texts with ``glyphs.text`` at the same anchors, and draws the bars
in the same data box.

A chart turns into the next one the way a chart of measurements should: its bars and numbers
fade, the row names and title that stay are kept, those that change slide to their new place as
they turn into the new words, and the new bars grow from the axis to their measured lengths.
One measured value is never morphed into another.
"""

from dataclasses import dataclass, replace

import numpy as np
from manim import RIGHT, UP, Create, FadeIn, LaggedStart, Line, ReplacementTransform, VGroup
from matplotlib.colors import to_hex
from matplotlib.text import Text

from moe_spam.analysis.benchmark import LAYERS
from moe_spam.viz.canvas import FOOTER_BAND, Canvas, above_footer
from moe_spam.viz.inference.video import BOTTOM_CHART, MODEL_NAMES, TOP_CHART
from moe_spam.viz.manim_kit.change import NUDGE
from moe_spam.viz.manim_kit.glyphs import text
from moe_spam.viz.manim_kit.layout import Panel, figure_point, stroke_width
from moe_spam.viz.manim_kit.marks import rect
from moe_spam.viz.manim_kit.stage import FadeAway, window

CHART_RECTS = (TOP_CHART, BOTTOM_CHART)
DEFAULT_FAMILY = "sans-serif"  # matplotlib's name for the project's default font
PLACE_TOLERANCE = 1e-6  # figure fractions: how closely an axes must sit on its layout rectangle
ROLL = 0.12  # units: how far a title rolls up as the old one goes and the new one comes
BAR_LAG = 0.15  # each bar starts growing this share of the growth after the one above
INTRO = 0.1  # share of a beat a chart's frame, or its numbers, take to fade in


@dataclass(frozen=True)
class Words:
    """One matplotlib text: what it says, how it looks and where it is anchored.

    Attributes:
        string: The text.
        size: Its font size, in points.
        color: Its colour (hex).
        weight: Its font weight.
        family: Its font family, or None for the project's default.
        ha: Its horizontal alignment.
        va: Its vertical alignment, as matplotlib's (``"center_baseline"`` included).
        anchor: ``(x, y)``: the Manim point it is aligned on.
    """

    string: str
    size: float
    color: str
    weight: str
    family: str | None
    ha: str
    va: str
    anchor: tuple


@dataclass(frozen=True)
class ChartLayout:
    """One chart as the matplotlib frame draws it.

    Attributes:
        rect: Its layout rectangle (``TOP_CHART`` or ``BOTTOM_CHART``).
        keys: What its rows are, top down: the three layers, or the dense and MoE models.
        xlim: Its x limits (0 to the end of the axis).
        ylim: Its y limits (rows run top down, so ``ylim[0] > ylim[1]``).
        bars: ``(middle, value, height, colour)`` of each row's bar, in data units.
        values: The ``Words`` past the bars' ends.
        ticks: The ``Words`` naming the rows.
        title: The ``Words`` of its title.
        spine: ``(colour, line width)`` of the axis line on the left.
    """

    rect: tuple
    keys: tuple
    xlim: tuple
    ylim: tuple
    bars: tuple
    values: tuple
    ticks: tuple
    title: Words
    spine: tuple


def measure_charts(original, context, beat):
    """The two ``ChartLayout`` of the matplotlib video's last frame of ``beat``, top first.

    Args:
        original: The matplotlib ``InferenceVideo``.
        context: Its segment's context (the captions).
        beat: The beat.
    """
    keys = tuple(MODEL_NAMES) if beat.step == "models" else LAYERS
    with Canvas() as canvas:
        original.draw(canvas, context, beat, 1.0)
        figure = canvas.figure
        figure.draw_without_rendering()
        return tuple(read_chart(_axes_at(figure, rect_), rect_, keys) for rect_ in CHART_RECTS)


def _axes_at(figure, rect_):
    """The axes of ``figure`` that ``Canvas.axes`` put at layout rectangle ``rect_``."""
    left, bottom, width, height = rect_
    wanted = np.array([left, above_footer(bottom), width, height * (1 - FOOTER_BAND)])
    for ax in figure.axes:
        if np.allclose(ax.get_position().bounds, wanted, atol=PLACE_TOLERANCE):
            return ax
    raise ValueError(f"the matplotlib frame has no chart at {rect_}")


def read_chart(ax, rect_, keys):
    """The ``ChartLayout`` of a ``draw_bars`` axes (drawn, so its texts are in place)."""
    bars = tuple((p.get_y() + p.get_height() / 2, p.get_width(), p.get_height(),
                  to_hex(p.get_facecolor())) for p in ax.patches)
    left = ax.get_title(loc="left")
    title = next(t for t in ax.get_children() if isinstance(t, Text) and t.get_text() == left)
    spine = ax.spines["left"]
    return ChartLayout(tuple(rect_), tuple(keys), tuple(ax.get_xlim()), tuple(ax.get_ylim()),
                       bars, tuple(map(read_words, ax.texts)),
                       tuple(map(read_words, ax.get_yticklabels())), read_words(title),
                       (to_hex(spine.get_edgecolor()), spine.get_linewidth()))


def read_words(artist):
    """The ``Words`` of a matplotlib ``Text`` on a drawn figure."""
    figure = artist.get_figure()
    width, height = figure.bbox.width, figure.bbox.height
    x, y = artist.get_transform().transform(artist.get_position())
    family = artist.get_fontfamily()[0]
    return Words(artist.get_text(), artist.get_fontsize(), to_hex(artist.get_color()),
                 artist.get_fontweight(), None if family == DEFAULT_FAMILY else family,
                 artist.get_ha(), artist.get_va(),
                 tuple(figure_point(x / width, y / height)[:2]))


def draw_words(words):
    """``words`` as glyph shapes, aligned as matplotlib aligns them."""
    x, y = words.anchor
    return text(words.string, words.size, words.color, weight=words.weight,
                family=words.family, ha=words.ha, va=words.va, at=(x, y, 0))


@dataclass(frozen=True)
class BarChart:
    """A chart on screen: its frame (axis line, row names, title), bars and numbers.

    Attributes:
        layout: The ``ChartLayout`` it shows.
        panel: Its data box (a ``Panel``).
        spine: The axis line on the left.
        ticks: The row names, top down.
        title: Its title.
        bars: The bars, top down.
        values: The numbers past the bars' ends.
    """

    layout: ChartLayout
    panel: Panel
    spine: object
    ticks: tuple
    title: object
    bars: tuple
    values: tuple

    def frame(self):
        """The axis line, the row names and the title."""
        return [self.spine, *self.ticks, self.title]

    def shapes(self):
        """Everything the chart puts on screen."""
        return [*self.frame(), *self.bars, *self.values]


def draw_chart(layout):
    """The ``BarChart`` of ``layout``, at full length."""
    panel = Panel(layout.rect, layout.xlim, layout.ylim)
    return BarChart(layout, panel, axis_line(panel, layout.spine),
                    tuple(map(draw_words, layout.ticks)), draw_words(layout.title),
                    tuple(bar(panel, *spec) for spec in layout.bars),
                    tuple(map(draw_words, layout.values)))


def axis_line(panel, spine):
    """The chart's axis line, up its left side; ``spine`` = ``(colour, line width)``."""
    color, lw = spine
    x0 = panel.xlim[0]
    line = Line(panel.point(x0, panel.ylim[0]), panel.point(x0, panel.ylim[1]))
    return line.set_stroke(color, width=stroke_width(lw))


def bar(panel, middle, value, height, color):
    """A bar from the axis, ``value`` long and ``height`` thick, centred on row ``middle``."""
    low = min(middle - height / 2, middle + height / 2, key=lambda y: panel.point(0, y)[1])
    return rect(panel, panel.xlim[0], low, value, height, color)


def frame_in(chart, start, end):
    """The moves that bring in the chart's frame between ``start`` and ``end`` of the beat."""
    return [window(Create(chart.spine), start, end),
            window(FadeIn(VGroup(*chart.ticks, chart.title), shift=RIGHT * NUDGE), start, end)]


def grow(chart, start, end):
    """The bars growing from the axis to their lengths, then their numbers fading in."""
    stubs = [bar(chart.panel, middle, 0.0, height, color)
             for middle, _, height, color in chart.layout.bars]
    growth = LaggedStart(*(ReplacementTransform(stub, full) for stub, full in
                           zip(stubs, chart.bars, strict=True)), lag_ratio=BAR_LAG)
    return [window(growth, start, end - INTRO, adding=stubs),
            window(FadeIn(VGroup(*chart.values), shift=RIGHT * NUDGE), end - INTRO, end)]


def appear(chart, start, end):
    """The chart drawn in: its frame, then its bars growing, then its numbers."""
    return frame_in(chart, start, start + INTRO) + grow(chart, start + INTRO / 2, end)


def change(old, new, fade, end):
    """The moves from chart ``old`` on screen to ``new``; returns ``(chart on screen, moves)``.

    Args:
        old: The ``BarChart`` on screen.
        new: The next ``BarChart`` (not on screen).
        fade: The share of the beat the change takes; the new bars grow after it.
        end: When the new numbers are all in.

    Returns:
        The chart that is on screen once the moves are over: ``new``, with the shapes of
        ``old`` that stay as they are.
    """
    moves = [window(FadeAway(VGroup(*old.bars, *old.values)), 0, fade / 2)]
    before = dict(zip(old.layout.keys, zip(old.ticks, old.layout.ticks, strict=True),
                      strict=True))
    ticks = []
    for key, mob, words in zip(new.layout.keys, new.ticks, new.layout.ticks, strict=True):
        shown, tick_moves = _follow(before.pop(key, (None, None)), (mob, words), fade)
        ticks.append(shown)
        moves += tick_moves
    moves += [window(FadeAway(mob), 0, fade / 2) for mob, _ in before.values()]
    title, title_moves = _roll((old.title, old.layout.title), (new.title, new.layout.title),
                               fade)
    spine, spine_moves = _keep_axis(old, new, fade)
    shown = replace(new, spine=spine, ticks=tuple(ticks), title=title)
    return shown, moves + title_moves + spine_moves + grow(shown, fade, end)


def _follow(old, new, fade):
    """A row name from ``old`` to ``new`` (each ``(shape, Words)``); ``(shown, moves)``."""
    (was, before), (mob, words) = old, new
    if was is None:
        return mob, [window(FadeIn(mob, shift=RIGHT * NUDGE), fade / 2, fade)]
    if before == words:
        return was, []
    if before.string == words.string:  # the same name, in another row
        return mob, [window(ReplacementTransform(was, mob), 0, fade)]
    step = np.array([*np.subtract(words.anchor, before.anchor), 0.0])
    return mob, [window(FadeAway(was, shift=step), 0, fade),
                 window(FadeIn(mob, shift=step), 0, fade)]


def _roll(old, new, fade):
    """A title from ``old`` to ``new`` (each ``(shape, Words)``): it rolls up if it changes."""
    (was, before), (mob, words) = old, new
    if before == words:
        return was, []
    return mob, [window(FadeAway(was, shift=UP * ROLL), 0, fade / 2),
                 window(FadeIn(mob, shift=UP * ROLL), fade / 2, fade)]


def _keep_axis(old, new, fade):
    """The axis line: kept if it is the same, else drawn anew; ``(shown, moves)``."""
    if (old.layout.rect, old.layout.spine) == (new.layout.rect, new.layout.spine):
        return old.spine, []
    return new.spine, [window(FadeAway(old.spine), 0, fade / 2),
                       window(Create(new.spine), fade / 2, fade)]
