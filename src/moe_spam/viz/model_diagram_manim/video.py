"""The model diagram video drawn with Manim, beside the matplotlib one.

It has the same beats, titles, captions, numbers and layout as ``model_diagram.video``, so
the two can be compared frame for frame. What changes is how things move: the stack is written
in piece by piece, a real message's [CLS] token glides up both blocks (its label sliding to a
tag beside each box it lights), the log's bars and gauge grow to their values, the MoE layer
and then one expert's module zoom out of the boxes they detail, each token's router numbers
grow in and fade out, and labels change in place instead of popping.
"""

import numpy as np
from manim import UP, Create, FadeIn, UpdateFromAlphaFunc, Write, linear

from moe_spam.paths import PATHS
from moe_spam.viz.manim_kit.change import FADE, fade_out, retitle, scene_texts
from moe_spam.viz.manim_kit.layout import Panel, footer, title
from moe_spam.viz.manim_kit.stage import FadeAway, ManimVideo, window
from moe_spam.viz.model_diagram.script import (
    BEATS,
    SCENE_TITLES,
    captions,
    cls_rows,
    ffn_notes,
    sample,
    savings,
    stack_notes,
)
from moe_spam.viz.model_diagram.script import title as video_title
from moe_spam.viz.model_diagram.stack import CX, PIECES, SIZE, Y
from moe_spam.viz.model_diagram.video import (
    CAPTION_CHARS,
    LOG_FADE,
    LOG_STEPS,
    READOUT_TITLE,
    STREAM_START,
    ModelDiagramVideo,
    nth,
)
from moe_spam.viz.model_diagram.zoom import EXPERT_W
from moe_spam.viz.model_diagram_manim.cls_log import ClsLog
from moe_spam.viz.model_diagram_manim.ffn import FfnModule, Savings
from moe_spam.viz.model_diagram_manim.flow import FlowTimeline, Token
from moe_spam.viz.model_diagram_manim.moe_layer import MoeLayer, connector, word_label
from moe_spam.viz.model_diagram_manim.moves import ZoomOut, retext
from moe_spam.viz.model_diagram_manim.readout import Readout
from moe_spam.viz.model_diagram_manim.stack import StackDrawing
from moe_spam.viz.motion import token_progress
from moe_spam.viz.shapes import HEIGHT, WIDTH
from moe_spam.viz.style import FIGURE_PX
from moe_spam.viz.video import FPS

RESTYLE = 0.04  # the share of the stack beat a piece takes to go out when the next comes
LOOK = 0.015  # a piece lights up or goes out over this share of the flow beat
CHART_GROW = 0.6  # path steps a log row's chart keeps growing after its words are in
RESULT_MIN = 0.03  # the output's result takes at least this share of the flow to come in
SWITCH, GROW = 0.03, 0.06  # at most: one token's change, and its bars' growth (moe beat)
SWITCH_SHARE, GROW_SHARE = 0.4, 0.8  # at most these shares of a token's time
SETTLE = 0.05  # the moe beat's last share: the readout's summary comes in
WORD_RISE = 0.15  # units a token's word rises as it comes in and goes into the router
FFN_ZOOM = 0.2  # the expert's module zooms in by this share of its beat (matplotlib's)
FFN_PACE, HIDDEN_FROM, HIDDEN_FULL = 3.6, 2.0, 2.5  # layers built per beat; the note's span
SAVINGS_IN, SAVINGS_PACE = 0.15, 1.15  # as draw_savings: the heading, then the points
BISECTIONS = 50  # how finely the stream's times are worked out


def stream_starts(n):
    """When each of ``n`` tokens reaches the router, as shares of the moe beat."""
    starts = []
    for k in range(n):
        lo, hi = 0.0, 1.0
        for _ in range(BISECTIONS):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if token_progress(mid, n) < k else (lo, mid)
        starts.append(STREAM_START + (1 - STREAM_START) * (hi if k else 0.0))
    return starts


class ModelDiagramManimVideo(ManimVideo):
    """The architecture diagram, animated with the trained model's numbers, in Manim.

    Attributes:
        facts: The trained model's ``ModelFacts``.
        trace: The followed message (a ``MessageTrace``).
        probs: ``[n, n_experts]``: layer 1's router probabilities for each of its tokens.
        frame: The full-frame panel (160 × 90) everything is drawn in.
        stack: The stack on screen (``StackDrawing``).
        log: The [CLS] log, once the flow beat has drawn it.
        token: The travelling [CLS] token, once the flow beat has made it.
        moe: The MoE layer (``MoeLayer``).
        readout: The router's readout, once the moe beat has drawn it.
    """

    name = "model_diagram_manim"

    def __init__(self, facts, trace, probs, paths=PATHS, fps=FPS, size=FIGURE_PX):
        """Creates the video; see the attributes."""
        super().__init__(paths, fps, size)
        self.facts, self.trace, self.probs = facts, trace, np.asarray(probs)
        self.frame = Panel([0, 0, 1, 1], (0, WIDTH), (0, HEIGHT))
        self.stack = StackDrawing(self.frame, stack_notes(facts), sample(trace.text),
                                  facts.n_layers)
        self.moe = MoeLayer(self.frame)
        self.log = self.token = self.readout = None

    def check(self):
        """Raises ``ValueError`` unless the model has two layers of three experts.

        It also checks that every beat of the script has a scene here, before any frame is drawn.
        """
        ModelDiagramVideo(self.facts, self.trace, self.probs, self.paths, self.fps).check()
        missing = [beat.step for beat in BEATS if not hasattr(self, f"_{beat.step}")]
        if missing:
            raise ValueError(f"the Manim model diagram has no scene for the beats {missing}")

    def timeline(self, scene):
        """Yields each beat of ``BEATS`` with its animations."""
        words = captions(self.facts, self.trace)
        self._chrome = (footer(), title(video_title(self.facts)))
        self._note, self._caption = scene_texts(SCENE_TITLES[BEATS[0].step],
                                                words[BEATS[0].step], CAPTION_CHARS)
        self._result, self._shown = self.stack.result("p(spam)"), []
        scene.add(*self._chrome, self._note, self._caption)
        for k, beat in enumerate(BEATS):
            moves = self._retitle(beat.step, words[beat.step]) if k else []
            yield beat, moves + getattr(self, f"_{beat.step}")(scene)

    def staged(self):
        """The shapes the video means to have on screen now, while it plays (for checks)."""
        return [*self._chrome, self._note, self._caption, *self.stack.pieces.values(),
                self._result, *self._shown]

    def _retitle(self, name, words):
        """The last scene's title and caption fade out, then this scene's fade in."""
        self._note, self._caption, moves = retitle([self._note, self._caption],
                                                   SCENE_TITLES[name], words, CAPTION_CHARS)
        return moves

    def _stack(self, scene):
        """The stack is written in bottom to top, the piece being written lit."""
        moves, count = [], len(PIECES)
        for k, piece in enumerate(PIECES):
            start, end = k / count, (k + 1) / count
            moves += [window(move, start, start + RESTYLE) for move in self.stack.light((piece,))]
            moves.append(window(self.stack.appear_lit(piece, True), start, end))
        return moves + [window(Write(self._result), 1 - 1 / count, 1.0)]

    def _flow(self, scene):
        """[CLS] goes up both blocks and out; each step is logged as the token reaches it."""
        timeline = FlowTimeline()
        self.token = Token(self.frame)
        scene.add(self.token)
        self.log = ClsLog(self.frame, cls_rows(self.trace))
        moves = [UpdateFromAlphaFunc(self.token, lambda token, a: token.show(timeline.token(a)),
                                     rate_func=linear),
                 *self._lights(timeline), *self._layers(timeline), *self._verdict(timeline),
                 *self._log_rows(timeline)]
        self._shown = [*self.log.shown(), self.token]
        return moves

    def _lights(self, timeline):
        """The pieces light up and go out when the matplotlib video switches them."""
        changes = timeline.changes("piece")
        moves = [window(m, 0, LOOK) for m in self.stack.light((timeline.states[0].piece,))]
        for k, (at, _, piece) in enumerate(changes):
            end = min(at + LOOK, changes[k + 1][0] if k + 1 < len(changes) else 1.0, 1.0)
            moves += [window(m, at, end) for m in self.stack.light((piece,))]
        return moves

    def _layers(self, timeline):
        """The brace's "layer 1 of 2" comes in, turns into "layer 2 of 2", then goes."""
        labels = {n: self.stack.layer(n) for n in range(1, self.facts.n_layers + 1)}
        moves = []
        for at, before, after in timeline.changes("layer"):
            end = min(at + LOOK, 1.0)
            if before is None:
                moves.append(window(FadeIn(labels[after]), at, end))
            elif after is None:
                moves.append(window(FadeAway(labels[before]), at, end))
            else:
                moves += retext(labels[before], labels[after], at, end)
        return moves

    def _verdict(self, timeline):
        """The output's "p(spam)" grows into the classifier's verdict as the token gets there."""
        verdict = "spam" if self.trace.p_spam > 0.5 else "ham"
        result = self.stack.result(f"p(spam) = {self.trace.p_spam:.3f}: {verdict}")
        start = min(timeline.first("near", "p"), 1 - RESULT_MIN)
        moves, self._result = retext(self._result, result, start, 1.0), result
        return moves

    def _log_rows(self, timeline):
        """The log's heading, then each row in the steps the matplotlib video fades it in over.

        matplotlib draws the heading from the flow's first frame, so it is in by the first row.
        """
        names = [name for *_, name in timeline.path]
        reach = [nth(names, *LOG_STEPS[row.key]) for row in cls_rows(self.trace)]
        windows = [((k - LOG_FADE) / timeline.steps, k / timeline.steps) for k in reach]
        ends = [min(1.0, (k + CHART_GROW) / timeline.steps) for k in reach]
        heading = window(FadeIn(self.log.heading), 0, min(FADE / 2, windows[0][0]))
        return [heading, *self.log.write(windows, ends)]

    def _clear(self):
        """The last scene's drawing fades out before the new one comes in."""
        leaving, self._shown = self._shown, []
        return fade_out(leaving)

    def _moe(self, scene):
        """The MoE layer zooms out of the stack's MoE box; the message's tokens stream through."""
        experts, words = self.trace.experts[0], self.trace.words
        layer, line = self.moe.place_all(), connector(self.frame)
        self.readout = Readout(self.frame, READOUT_TITLE, words, self.probs, experts)
        source = self.frame.point(CX, Y["moe"]), self.frame.dx(SIZE["moe"][0])
        moves = [*(window(m, 0, FADE) for m in self.stack.light(("moe",))), *self._clear(),
                 window(Create(line), FADE / 2, STREAM_START),
                 window(ZoomOut(layer, *source), FADE / 2, STREAM_START),
                 *self.readout.build(FADE / 2, STREAM_START)]
        starts = stream_starts(len(words))
        settle = max(1 - SETTLE, starts[-1] + (1 - starts[-1]) / 2)
        labels = [word_label(self.frame, word) for word in words]
        for k, start in enumerate(starts):
            span = (starts[k + 1] if k + 1 < len(starts) else settle) - start
            switch, grow = min(SWITCH, SWITCH_SHARE * span), min(GROW, GROW_SHARE * span)
            moves += [window(m, start, start + switch) for m in self.moe.route(experts[k])]
            moves.append(window(FadeIn(labels[k], shift=UP * WORD_RISE), start, start + switch))
            if k:
                moves.append(window(FadeAway(labels[k - 1], shift=UP * WORD_RISE), start,
                                    start + switch))
            moves += self.readout.show(k, start, switch, grow)
        moves += [*(window(m, settle, 1.0) for m in self.moe.route(None)),
                  window(FadeAway(labels[-1], shift=UP * WORD_RISE), settle, 1.0),
                  *self.readout.finish(settle, 1.0)]
        self._shown = [line, layer, *self.readout.shown()]
        return moves

    def _ffn(self, scene):
        """One expert's module zooms out of the first expert's box, then is built bottom up."""
        module = FfnModule(self.frame, ffn_notes(self.facts))
        layers = [(max(k / FFN_PACE, FFN_ZOOM), (k + 1) / FFN_PACE)
                  for k in range(len(module.layers))]
        moves = [*(window(m, 0, FADE) for m in self.stack.light(())),
                 window(Create(module.connector), FADE / 2, FFN_ZOOM),
                 window(ZoomOut(module.frame, self.moe.center(0), self.frame.dx(EXPERT_W)),
                        FADE / 2, FFN_ZOOM),
                 *module.build(layers, (HIDDEN_FROM / FFN_PACE, HIDDEN_FULL / FFN_PACE))]
        self._shown += module.shown()
        return moves

    def _savings(self, scene):
        """The parameter counts: what the model stores, and what one token goes through."""
        words = Savings(self.frame, *savings(self.facts))
        pace = len(words.bullets) * SAVINGS_PACE
        bullets = [(max(k / pace, FADE / 2), (k + 1) / pace) for k in range(len(words.bullets))]
        self._shown += words.shown()
        return words.write((FADE / 2, SAVINGS_IN), bullets)
