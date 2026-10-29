"""The "how it works" video drawn with Manim: a pilot beside the matplotlib one.

It has the same beats, scene titles, captions, equations, numbers and layout as
``how_it_works.video``, so the two can be compared frame for frame. What changes is how
things move: the diagram is written in piece by piece, lit pieces change smoothly, the
router's row-by-row product slides from row to row, bars grow, equations move to their next
place, and ``FFN_i(x)`` turns into ``p_i`` times itself. Every scene change fades the last
scene's drawing out while the next one comes in.
"""

from manim import RIGHT, FadeIn, UpdateFromAlphaFunc, VGroup, linear

from moe_spam.paths import PATHS
from moe_spam.viz.how_it_works.flowchart import HEIGHT as FLOW_HEIGHT
from moe_spam.viz.how_it_works.flowchart import PIECES, Flowchart
from moe_spam.viz.how_it_works.flowchart import WIDTH as FLOW_WIDTH
from moe_spam.viz.how_it_works.router_panels import HEIGHT, LEFT, WIDTH
from moe_spam.viz.how_it_works.script import (
    BEATS,
    SCENE_TITLES,
    captions,
    equation_values,
    legend,
    plain,
)
from moe_spam.viz.how_it_works.video import (
    CAPTION_CHARS,
    DETAIL_RECT,
    FLOW_RECT,
    ROUTING_SCENES,
    SLOPE_RECTS,
    TITLE,
    check_inputs,
)
from moe_spam.viz.how_it_works_manim import plots, router_marks
from moe_spam.viz.how_it_works_manim.diagram import Diagram, DiagramState
from moe_spam.viz.how_it_works_manim.equations import column, swap
from moe_spam.viz.manim_kit.change import FADE, NUDGE, fade_out, retitle, scene_texts
from moe_spam.viz.manim_kit.layout import Panel, footer, title
from moe_spam.viz.manim_kit.shapes import move_pulse, pulse
from moe_spam.viz.manim_kit.stage import ManimVideo, window
from moe_spam.viz.motion import locate, progress
from moe_spam.viz.style import EXPERT_COLORS, FIGURE_PX, INK, INK_2, MUTED
from moe_spam.viz.video import FPS

RESTYLE = 0.04  # the share of the build scene a piece takes to dim when the next one comes
LEGEND_TOP, LEGEND_PITCH, LEGEND_TEXT_X, LEGEND_SIZE = 23.6, 2.45, 16, 12.5
MESSAGE_Y, ROW_TOP, ROW_PITCH, ROW_FADE = 23.4, 18.0, 6.0, 0.06
DOT_X, WHAT_X, VALUE_X = 1, 4.5, LEFT + 4
MESSAGE_SIZE, DOT_SIZE, WHAT_SIZE, VALUE_SIZE = 11, 22, 17, 19


def value_windows(name, count):
    """When each line of numbers under a scene's equation is written."""
    if name == "softmax":
        return router_marks.SOFTMAX_VALUES
    return tuple((FADE + 0.2 * k, FADE + 0.2 * (k + 1)) for k in range(count))


class HowItWorksManimVideo(ManimVideo):
    """The diagram and the routing equations, with a trained model's numbers, in Manim.

    Attributes:
        trace: The followed message (a ``MessageTrace`` of a test spam).
        step: One of its tokens through one router (a ``RouterStep``).
        balance: One ``LayerBalance`` per layer, over the test set.
        n_messages: How many messages ``balance`` is over.
        flow: The diagram's panel; ``detail`` is the panel under it.
        pulse: The travelling [CLS] token, once the flow scene has made it.
        bars: The router's probability bars, once the softmax scene has drawn them.
        scaled: The cells of ``y = p_i · FFN_i(x)``, once the scale scene has drawn them.
    """

    name = "how_it_works_manim"

    def __init__(self, trace, step, balance, n_messages, paths=PATHS, fps=FPS, size=FIGURE_PX):
        """Creates the video; see the attributes."""
        super().__init__(paths, fps, size)
        self.trace, self.step = trace, step
        self.balance, self.n_messages = tuple(balance), n_messages
        self.flow = Panel(FLOW_RECT, (0, FLOW_WIDTH), (0, FLOW_HEIGHT))
        self.detail = Panel(DETAIL_RECT, (0, WIDTH), (0, HEIGHT))
        self.pulse = self.bars = self.scaled = None

    def check(self):
        """Raises ``ValueError`` unless the model has two layers of three experts.

        It also checks that every beat of the script has a scene here, before any frame is drawn.
        """
        check_inputs(self.trace, self.step, self.balance)
        missing = [beat.step for beat in BEATS if not hasattr(self, f"_{beat.step}")]
        if missing:
            raise ValueError(f"the Manim pilot has no scene for the beats {missing}")

    def timeline(self, scene):
        """Yields each beat of ``BEATS`` with its animations."""
        words = captions(self.trace, self.step, self.balance, self.n_messages)
        self._diagram, self._column, self._shown, self._named = Diagram(self.flow), None, [], {}
        self._chrome = (footer(), title(TITLE))
        self._note, self._caption = scene_texts(SCENE_TITLES[BEATS[0].step],
                                                words[BEATS[0].step], CAPTION_CHARS)
        scene.add(*self._chrome, self._note, self._caption)
        for k, beat in enumerate(BEATS):
            moves = self._retitle(beat.step, words[beat.step]) if k else []
            yield beat, moves + getattr(self, f"_{beat.step}")(scene)

    def staged(self):
        """The shapes the video means to have on screen now, while it plays (for checks)."""
        column = [self._column] if self._column is not None else []
        return [*self._chrome, self._note, self._caption, *self._diagram.pieces.values(),
                *column, *self._shown]

    def _retitle(self, name, words):
        """The last scene's title and caption fade out, then this scene's fade in."""
        self._note, self._caption, moves = retitle([self._note, self._caption],
                                                   SCENE_TITLES[name], words, CAPTION_CHARS)
        return moves

    def _clear(self, keep=()):
        """The last scene's drawing fades out, except ``keep``, before the new one comes in."""
        return fade_out(m for m in self._shown if all(m is not k for k in keep))

    def _build(self, scene):
        """The diagram is written in piece by piece, each with a line on what it does."""
        moves, lines, count = [], [], len(PIECES)
        for k, (piece, (name, what)) in enumerate(zip(PIECES, legend(self.trace, self.step),
                                                      strict=True)):
            start, end = k / count, (k + 1) / count
            state = DiagramState(lit=(piece,))
            moves += [window(move, start, start + RESTYLE) for move in
                      self._diagram.restyle(state)]
            moves.append(window(self._diagram.appear(piece, state), start, end))
            y = LEGEND_TOP - LEGEND_PITCH * k
            line = VGroup(
                self.detail.text(1, y, name, LEGEND_SIZE, INK, weight="bold", va="center"),
                self.detail.text(LEGEND_TEXT_X, y, what, LEGEND_SIZE, INK_2, va="center"))
            moves.append(window(FadeIn(line, shift=RIGHT * NUDGE), start, end))
            lines.append(line)
        self._shown = lines
        return moves

    def _flow(self, scene):
        """The [CLS] token travels through both layers; its choices are logged below."""
        trace = self.trace
        experts = tuple(layer[0] for layer in trace.experts)
        path = Flowchart.path(experts)
        last_loop = max(k for k, (*_, name) in enumerate(path) if name == "loop")
        second_at = progress(path, last_loop)
        x, y, _ = path[0]
        self.pulse = pulse(self.flow, x, y, "[CLS]")
        scene.add(self.pulse)

        def travel(token, alpha):
            px, py, piece = locate(path, alpha)
            move_pulse(token, self.flow, px, py)
            second = alpha >= second_at
            self._diagram.show(DiagramState(lit=(piece,), chosen=experts[second],
                                            layer=1 + second))

        milestones = [progress(path, k) for k, (*_, name) in enumerate(path)
                      if name == "experts"] + [1.0]
        verdict = "spam" if trace.p_spam > 0.5 else "ham"
        rows = [(EXPERT_COLORS[e], f"layer {n}: [CLS] → expert {e + 1}", f"$p = {probs[e]:.2f}$")
                for n, (e, probs) in enumerate(zip(experts, trace.cls_probs, strict=True), 1)]
        rows.append((INK, "classifier", rf"$p(\mathrm{{spam}}) = {trace.p_spam:.3f}$: {verdict}"))
        message = self.detail.text(DOT_X, MESSAGE_Y, f"“{plain(trace.text)}”", MESSAGE_SIZE, MUTED,
                                   va="center")
        moves = [*self._clear(), UpdateFromAlphaFunc(self.pulse, travel, rate_func=linear),
                 window(FadeIn(message), FADE / 2, FADE)]
        shown = [message, self.pulse]
        for k, ((color, what, value), at) in enumerate(zip(rows, milestones, strict=True)):
            y = ROW_TOP - ROW_PITCH * k
            row = VGroup(self.detail.text(DOT_X, y, "●", DOT_SIZE, color, va="center"),
                         self.detail.text(WHAT_X, y, what, WHAT_SIZE, INK, weight="bold",
                                          va="center"),
                         self.detail.text(VALUE_X, y, value, VALUE_SIZE, INK_2, va="center"))
            start = min(at, 1 - ROW_FADE)
            moves.append(window(FadeIn(row, shift=RIGHT * NUDGE), start, start + ROW_FADE))
            shown.append(row)
        self._shown = shown
        return moves

    def _change(self, name, act, keep=()):
        """The moves into routing scene ``name``: the diagram, the equations, the drawing."""
        equations, current, lit = ROUTING_SCENES[name]
        balance = name == "balance"
        state = DiagramState(lit=lit, chosen=self.step.expert,
                             layer=None if balance else self.step.layer + 1, all_experts=balance)
        values = equation_values(name, self.step, self.balance)
        new = column(self.detail, equations, current, values)
        moves = [window(move, 0, FADE) for move in self._diagram.restyle(state)]
        moves += swap(self._column, new, FADE, value_windows(name, len(values)))
        moves += self._clear(keep)
        self._column, self._shown = new, act.shown
        self._named.update(act.named)
        return moves + act.moves

    def _softmax(self, scene):
        act = router_marks.softmax(self.detail, self.step, FADE)
        self.bars = act.named["bars"].bars
        return self._change("softmax", act)

    def _argmax(self, scene):
        act = router_marks.argmax(self.detail, self.step, len(self.step.hidden), FADE,
                                  self._named["bars"])
        return self._change("argmax", act, keep=(self._named["bars"],))

    def _scale(self, scene):
        act = router_marks.scale(self.detail, self.step, FADE)
        self.scaled = act.named["scaled"]
        return self._change("scale", act)

    def _gradient(self, scene):
        return self._change("gradient", plots.slopes(self.step, SLOPE_RECTS, FADE))

    def _balance(self, scene):
        return self._change("balance", plots.balance(self.detail, self.balance, FADE))
