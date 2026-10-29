"""The router's readout, token by token, as ``model_diagram.zoom.draw_readout`` draws it.

Every token's numbers are its own: its bars grow from zero to its probabilities, then fade as
the next token's grow, so no bar ever shows a value between two tokens'. The count of tokens
per expert is redrawn (cross-faded) as each token is counted, and its total changes in place.
"""

from dataclasses import dataclass

from manim import LEFT, FadeIn, GrowFromEdge, LaggedStart, VGroup

from moe_spam.viz.manim_kit.marks import rect
from moe_spam.viz.manim_kit.shapes import panel_box
from moe_spam.viz.manim_kit.stage import FadeAway, window
from moe_spam.viz.model_diagram.zoom import READOUT
from moe_spam.viz.model_diagram_manim.moves import retext
from moe_spam.viz.style import AXIS, EXPERT_COLORS, INK, INK_2

# where draw_readout puts things, in the full frame's data units
INSET, TITLE_DROP, WORD_DROP, FIRST_DROP, PITCH = 1.5, 1.8, 5.2, 9.0, 3.2
BAR_X, BAR_H, READOUT_BAR, VALUE_X, BAR_LW = 5.0, 2.0, 24.0, 6.0, 1.6
COUNT_LIFT, STRIP_LIFT, STRIP_H, STRIP_LW, NUMBER_LIFT = 5.6, 1.4, 2.4, 1.0, 2.6
TITLE_SIZE, WORD_SIZE, P_SIZE, VALUE_SIZE, COUNT_SIZE, NUMBER_SIZE = 11.5, 11, 10.5, 10, 10, 9.5
DONE_SPACING = 1.3
PATCH_Z, TEXT_Z = 1, 3  # matplotlib's zorders
BAR_LAG = 0.15  # the bars of one token grow one after another, this much overlapped


@dataclass
class Slot:
    """What the readout shows while one token goes through the router.

    Attributes:
        line: "token “…”".
        bars: One bar per expert, as long as the router's probability; the chosen one outlined.
        values: The probabilities, at the ends of the bars.
    """

    line: object
    bars: list
    values: VGroup


class Readout:
    """The readout's shapes and the moves of each token through it.

    Attributes:
        frame: The panel and its title.
        labels: "p1", "p2", "p3".
        slots: One ``Slot`` per token, in order.
        counts: The tokens per expert after each token (``counts[k]``: after ``k`` tokens),
            each a group of its label and its strip.
        done: The closing line, once every token has gone through.
    """

    def __init__(self, panel, title, words, probs, experts):
        """Draws the readout of ``words``, routed to ``experts`` with ``probs``, in ``panel``."""
        self.panel = panel
        x0, y0, x1, y1 = READOUT
        self.frame = VGroup(panel_box(panel, x0, y0, x1, y1, edge=AXIS),
                            self._text(x0 + INSET, y1 - TITLE_DROP, title, TITLE_SIZE,
                                       weight="bold"))
        self.labels = VGroup(*(self._text(x0 + INSET, self._bar_y(e), f"p{e + 1}", P_SIZE,
                                          color, weight="bold")
                               for e, color in enumerate(EXPERT_COLORS)))
        self.slots = [self._slot(word, row) for word, row in zip(words, probs, strict=True)]
        self.counts = [self._counts(experts[:k]) for k in range(len(experts) + 1)]
        self.done = self._text(x0 + INSET, y1 - FIRST_DROP,
                               f"Every one of the {len(experts)} tokens went to\nexactly one "
                               f"expert, chosen by the router.", WORD_SIZE,
                               linespacing=DONE_SPACING)

    def build(self, start, end):
        """The moves that bring the empty readout in."""
        return [window(FadeIn(VGroup(self.frame, self.counts[0])), start, end)]

    def show(self, k, start, switch, grow):
        """The moves of token ``k``: its line, its bars growing, and the counts with it.

        Args:
            k: The token.
            start: When it reaches the router, as a share of the beat.
            switch: How long the change from the last token takes.
            grow: How long its bars take to grow.
        """
        slot, end = self.slots[k], start + grow
        bars = LaggedStart(*(GrowFromEdge(bar, LEFT) for bar in slot.bars), lag_ratio=BAR_LAG)
        moves = [window(bars, start, end), window(FadeIn(slot.values), end - switch / 2, end),
                 *self._recount(k, start, start + switch)]
        if k == 0:
            return moves + [window(FadeIn(VGroup(self.labels, slot.line)), start, start + switch)]
        last = self.slots[k - 1]
        return moves + [*retext(last.line, slot.line, start, start + switch),
                        window(FadeAway(VGroup(*last.bars, last.values)), start,
                               start + switch / 2)]

    def finish(self, start, end):
        """The moves once every token has gone through: its numbers go, then the summary comes.

        They take turns, as the summary is written where the numbers were.
        """
        last, middle = self.slots[-1], (start + end) / 2
        return [window(FadeAway(VGroup(self.labels, last.line, *last.bars, last.values)), start,
                       middle),
                window(FadeIn(self.done), middle, end)]

    def shown(self):
        """What the readout shows once every token has gone through."""
        return [self.frame, self.counts[-1], self.done]

    def _recount(self, k, start, end):
        """The counts after token ``k``: the total changes in place, the strip cross-fades."""
        old, new = self.counts[k], self.counts[k + 1]
        moves = retext(old[0], new[0], start, end) + [window(FadeIn(new[1]), start, end)]
        if old[1].submobjects:
            moves.append(window(FadeAway(old[1]), start, end))
        return moves

    def _text(self, x, y, words, size, color=INK, **style):
        return self.panel.text(x, y, words, size, color, va="center", **style).set_z_index(TEXT_Z)

    def _bar_y(self, e):
        return READOUT[3] - FIRST_DROP - PITCH * e

    def _slot(self, word, probs):
        x0, _, _, y1 = READOUT
        chosen = int(probs.argmax())
        bars, values = [], VGroup()
        for e, (p, color) in enumerate(zip(probs, EXPERT_COLORS, strict=True)):
            y = self._bar_y(e)
            bars.append(rect(self.panel, x0 + BAR_X, y - BAR_H / 2, READOUT_BAR * p, BAR_H, color,
                             INK if e == chosen else None, BAR_LW).set_z_index(PATCH_Z))
            values.add(self._text(x0 + VALUE_X + READOUT_BAR * p, y, f"{p:.2f}", VALUE_SIZE))
        line = self._text(x0 + INSET, y1 - WORD_DROP, f"token “{word}”", WORD_SIZE)
        return Slot(line, bars, values)

    def _counts(self, routed):
        """The label and the strip of how many of ``routed`` went to each expert."""
        x0, y0, x1, _ = READOUT
        counts = [list(routed).count(e) for e in range(len(EXPERT_COLORS))]
        label = self._text(x0 + INSET, y0 + COUNT_LIFT, f"tokens per expert so far "
                           f"({sum(counts)})", COUNT_SIZE, INK_2)
        strip, left, total = VGroup(), x0 + INSET, max(1, sum(counts))
        for count, color in zip(counts, EXPERT_COLORS, strict=True):
            width = (x1 - x0 - 2 * INSET) * count / total
            if count:
                strip.add(rect(self.panel, left, y0 + STRIP_LIFT, width, STRIP_H, color, "white",
                               STRIP_LW).set_z_index(PATCH_Z),
                          self._text(left + width / 2, y0 + NUMBER_LIFT, str(count), NUMBER_SIZE,
                                     "white", weight="bold", ha="center"))
            left += width
        return VGroup(label, strip)
