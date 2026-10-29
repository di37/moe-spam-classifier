"""The architecture video drawn with Manim, beside the matplotlib one.

It has the same two messages, beats, titles, captions, numbers and layout as
``architecture.video``, so the two can be compared frame for frame. What changes is how things
move: the map is written in and its blocks light up smoothly, the message is written, the
tokens drop in one after another, each token's embedding grows under it, the attention bars
grow, the tokens fly into their experts' boxes taking their colours and back again, and
``[CLS]`` moves on to the classifier while the gauge fills to p(spam). Every scene change
fades the last scene's drawing out while the next one comes in.
"""

from manim import (
    DOWN,
    LEFT,
    UP,
    FadeIn,
    GrowFromCenter,
    GrowFromEdge,
    LaggedStart,
    Transform,
    VGroup,
    Write,
)

from moe_spam.paths import PATHS
from moe_spam.viz.architecture.layout import DETAIL_RECT, PanelGrid
from moe_spam.viz.architecture.script import BEATS, caption, step_titles
from moe_spam.viz.architecture.video import CAPTION_CHARS, TITLE, ArchitectureVideo
from moe_spam.viz.architecture_manim.detail import (
    attention,
    classifier_steps,
    embedding_cells,
    expert_bins,
    gauge,
    message,
    renamed,
)
from moe_spam.viz.architecture_manim.inset import inset, inset_panel
from moe_spam.viz.architecture_manim.model_map import MAP_RECT, ModelMapView
from moe_spam.viz.architecture_manim.tokens import Look, Tokens
from moe_spam.viz.manim_kit import layout as frame
from moe_spam.viz.manim_kit.change import FADE, NUDGE, fade_out
from moe_spam.viz.manim_kit.layout import Panel
from moe_spam.viz.manim_kit.stage import FadeAway, ManimVideo, window
from moe_spam.viz.style import AXIS, EXPERT_COLORS, FIGURE_PX, INK
from moe_spam.viz.video import FPS

POP = 0.08  # how long something matplotlib pops in takes to come in here
MAP_WRITE = 0.6  # the map is written in over this much of the first beat
HEADING_XY, CAPTION_XY = (0.33, 0.885), (0.33, 0.862)  # as ArchitectureVideo.draw writes them
# These mirror the timing written into ArchitectureScenes: what is in by when.
MESSAGE_IN = (FADE / 2, 0.5)  # text: ease(2t)
TOKEN_STAGGER, TOKEN_IN = 0.8, 0.2  # tokenize: token i of n from 0.8 i / n, over 0.2
CELLS_END, CELL_LAG = 1 / 1.5, 0.1  # embed: ease(1.5t)
BARS_END, SHARES_AT, BAR_LAG = 1 / 1.4, 0.7, 0.1  # attention: ease(1.4t), shares at t > 0.7
BINS_END, ROUTE_STAGGER, HIGHLIGHT_AT = 1 / 3, 0.45, 0.8  # route: ease(3t); _fly's stagger
RECOLOUR = 0.05  # _fly: a token takes its expert's colour as it leaves, then flies
BACK_STAGGER = 0.2  # back
CLS_MOVE_END, STEPS_IN = 0.35, (0.3, 0.45)  # classifier
GAUGE_AT, GAUGE_FULL, VERDICT_AT = 0.45, 0.75, 0.8
INSET_AT = 0.85  # matplotlib draws the inset on route2's last frame; it comes in just before
# These mirror the looks written into ArchitectureScenes.
DIM, FAINT = 0.5, 0.3  # the message after the tokenizer; the other tokens in the classifier
CLS_LW, CLS_LIT_LW = 2, 2.5  # [CLS] in the token rows; lit, in the last router and classifier
CLS_TARGET = (2.0, 3.0)  # where [CLS] goes for the classifier: x, and lines below the rows
CLS_Z = 5  # the moving [CLS] draws over everything, as its zorder 5


class ArchitectureManimVideo(ManimVideo):
    """One spam and one ham example, step by step through the model, in Manim.

    Attributes:
        picks: ``{"spam": Pick, "ham": Pick}``, from ``ExampleFinder.ranked``.
        original: The matplotlib video of the same picks: its checks, segments and layouts.
        detail: The detail panel (characters across, lines down).
        map: The model map down the left (a ``ModelMapView``).
        segment: The message being shown (a matplotlib ``Segment``), while the video plays.
        layouts: ``{label: TokenLayout}`` of both messages, once the video has started.
        tokens: The shown message's ``Tokens``.
        attention_bars: The last self-attention step's bars; ``cells`` the embedding columns.
        gauge_fill: The classifier's p(spam) bar, once it is drawn.
    """

    name = "architecture_manim"

    def __init__(self, picks, paths=PATHS, fps=FPS, size=FIGURE_PX):
        """Creates the video of the two ``picks``; see the attributes."""
        super().__init__(paths, fps, size)
        self.picks = picks
        self.original = ArchitectureVideo(picks, paths, fps)
        width, height = PanelGrid.size()
        self.detail = Panel(DETAIL_RECT, (0, width), (height, 0))
        self._inset = inset_panel()
        self._reset()

    def _reset(self):
        """Forgets anything a run before left, so the video can be played again."""
        self.map = ModelMapView(Panel(MAP_RECT, (0, 1), (0, 1)))
        self.segment, self.layouts = None, {}
        self._chrome, self._texts, self._said = (), (), ()
        self._reset_segment(())

    def check(self):
        """Raises ``ValueError`` as the matplotlib video does, or if a beat has no scene here.

        That is: unless the model has two layers of three experts and both messages fit on
        screen. It runs before any frame is drawn.
        """
        self.original.check()
        steps = {beat.step for label in self.picks for beat in BEATS[label]}
        missing = sorted(step for step in steps if not hasattr(self, f"_{step}"))
        if missing:
            raise ValueError(f"the Manim architecture video has no scene for the beats {missing}")

    def timeline(self, scene):
        """Yields every beat of each message's ``BEATS``, spam first, with its animations."""
        self._reset()
        segments = self.original.segments()
        self.layouts = {segment.label: segment.scenes.layout for segment, _ in segments}
        self._chrome = (frame.footer(), frame.title(TITLE))
        first, beats = segments[0]
        self._said = self._words(first, beats[0].step)
        self._texts = tuple(self._write(k, words) for k, words in enumerate(self._said))
        scene.add(*self._chrome, *self._texts)
        for segment, beats in segments:
            for k, beat in enumerate(beats):
                moves = self._retitle(segment, beat.step) + self._relight(segment, beat.step)
                if k == 0:
                    moves += self._begin(segment)
                self.segment = segment
                yield beat, moves + getattr(self, f"_{beat.step}")()

    def staged(self):
        """The shapes the video means to have on screen now, while it plays (for checks)."""
        message_ = [] if self._message is None else [self._message]
        return [*self._chrome, *self._texts, *self.map.pieces.values(), self.map.arrows,
                *message_, *self.tokens.mobs, *self._shown]

    @staticmethod
    def _words(segment, step):
        """``(note, heading, caption)`` of ``step`` of ``segment``, as the matplotlib frame."""
        return (f"message {segment.number} of {segment.total}: {segment.label}",
                step_titles(segment.label)[step], caption(step, segment.pick, segment.label))

    @staticmethod
    def _write(k, words):
        """The note (``k`` 0), heading (1) or caption (2) saying ``words``."""
        if k == 0:
            return frame.note(words)
        if k == 1:
            return frame.heading(*HEADING_XY, words)
        return frame.caption(*CAPTION_XY, words, CAPTION_CHARS)

    def _retitle(self, segment, step):
        """The texts that change fade out, then the new ones fade in; the same ones stay."""
        words, texts, moves = self._words(segment, step), list(self._texts), []
        for k, (old, new) in enumerate(zip(self._said, words, strict=True)):
            if old != new:
                written = self._write(k, new)
                moves += [window(FadeAway(texts[k]), 0, FADE / 2),
                          window(FadeIn(written), FADE / 2, FADE)]
                texts[k] = written
        self._said, self._texts = words, tuple(texts)
        return moves

    def _relight(self, segment, step):
        """The map is written in at first; after that its pieces change to the step's looks."""
        d_model = segment.pick.trace.d_model
        if not self.map.pieces:
            return [window(self.map.write(step, d_model), 0, MAP_WRITE)]
        return self.map.restyle(step, d_model, FADE)

    def _begin(self, segment):
        """The last message's drawing fades out, before the next message's comes in."""
        leaving = [m for m in (self._message, *self.tokens.mobs, *self._shown) if m is not None]
        self._reset_segment(segment.scenes.trace.words)
        return [window(FadeAway(VGroup(*leaving)), 0, FADE / 2)] if leaving else []

    def _reset_segment(self, words):
        """Starts a message of ``words``: none of its tokens or drawings are on screen yet."""
        self.tokens = Tokens(self.detail, words)
        self.attention_bars, self.cells, self.gauge_fill = [], [], None
        self._message, self._dimmed, self._shown = None, False, []

    def _clear(self):
        """The last scene's drawing fades out before the new one comes in."""
        return fade_out(self._shown)

    def _change(self, i, look, start, end):
        """Token ``i`` moving to ``look`` over ``(start, end)`` of the beat, if it changes."""
        move = self.tokens.change(i, look)
        return [] if move is None else [window(move, start, end)]

    def _rows(self, cls_edge):
        """Every token back in its row, plain, ``[CLS]`` edged in ``cls_edge``, by ``FADE``."""
        moves = []
        for i, xy in enumerate(self.segment.scenes.layout.home):
            moves += self._change(i, Look(xy, edge=cls_edge if i == 0 else AXIS,
                                          lw=CLS_LW if i == 0 else 1), 0, FADE)
        return moves

    def _dim(self):
        """The message fades to half, once per message (from the first self-attention on)."""
        if self._dimmed:
            return []
        self._dimmed = True
        dimmed = message(self.detail, self.segment.scenes.layout).set_opacity(DIM)
        return [window(Transform(self._message, dimmed), 0, FADE)]

    def _text(self):
        """The message is written in at the top of the panel."""
        self._message = message(self.detail, self.segment.scenes.layout)
        return [window(Write(self._message), *MESSAGE_IN)]

    def _tokenize(self):
        """The tokens drop in one after another, each renamed one with what the model gets."""
        scenes = self.segment.scenes
        n = len(scenes.trace.words)
        mobs = self.tokens.appear([Look(xy, edge=INK if i == 0 else AXIS,
                                        lw=CLS_LW if i == 0 else 1)
                                   for i, xy in enumerate(scenes.layout.home)])
        labels = renamed(self.detail, scenes.trace, scenes.layout)
        moves = []
        for i, mob in enumerate(mobs):
            start = TOKEN_STAGGER * i / n
            parts = VGroup(mob, labels[i]) if i in labels else mob
            moves.append(window(FadeIn(parts, shift=DOWN * NUDGE), start, start + TOKEN_IN))
        self._shown = list(labels.values())
        return moves

    def _embed(self):
        """Each token's first embedding numbers grow under it, darker for larger."""
        scenes = self.segment.scenes
        moves = self._clear() + self._rows(AXIS)
        self.cells = embedding_cells(self.detail, scenes.trace, scenes.layout)
        moves.append(window(LaggedStart(*(GrowFromEdge(column, UP) for column in self.cells),
                                        lag_ratio=CELL_LAG), FADE, CELLS_END))
        self._shown = list(self.cells)
        return moves

    def _attention(self, layer):
        """How much ``[CLS]`` takes from each token in ``layer``: bars grow under the tokens."""
        scenes = self.segment.scenes
        drawn = attention(self.detail, scenes.trace, scenes.layout, layer)
        self.attention_bars = drawn.bars
        moves = self._clear() + self._dim() + self._rows(INK)
        moves += [window(LaggedStart(*(GrowFromEdge(bar, UP) for bar in drawn.bars),
                                     lag_ratio=BAR_LAG), FADE, BARS_END),
                  window(FadeIn(drawn.note), FADE, BARS_END),
                  window(FadeIn(drawn.shares, shift=LEFT * NUDGE), SHARES_AT, SHARES_AT + POP)]
        self._shown = [*drawn.bars, drawn.shares, drawn.note]
        return moves

    def _attn1(self):
        return self._attention(0)

    def _attn2(self):
        return self._attention(1)

    def _route(self, layer):
        """Every token flies into its expert's box in ``layer``, taking the expert's colour."""
        scenes = self.segment.scenes
        trace, layout = scenes.trace, scenes.layout
        bins = expert_bins(self.detail, layout)
        moves = self._clear() + self._dim() + [window(FadeIn(VGroup(*bins)), 0, BINS_END)]
        n = len(trace.words)
        for i, (xy, expert) in enumerate(zip(layout.bins[layer], trace.experts[layer],
                                             strict=True)):
            color, start = EXPERT_COLORS[expert], ROUTE_STAGGER * i / n
            home = self.tokens.shown(i).xy
            moves += self._change(i, Look(home, color, color), start, start + RECOLOUR)
            moves += self._change(i, Look(xy, color, color), start + RECOLOUR,
                                  start + 1 - ROUTE_STAGGER)
        self._shown = list(bins)
        if layer == len(trace.experts) - 1:  # the last router: [CLS] lights up, then the inset
            cls = self.tokens.shown(0)
            moves += self._change(0, Look(cls.xy, cls.fill, INK, CLS_LIT_LW), HIGHLIGHT_AT,
                                  HIGHLIGHT_AT + POP)
            moves += self._triangle(trace.cls_probs[-1])
        return moves

    def _triangle(self, probs):
        """The inset of where the router puts ``[CLS]``, once every token has landed."""
        drawn = inset(self._inset, probs)
        self._shown += drawn.shapes
        return [window(FadeIn(drawn.triangle), INSET_AT, INSET_AT + POP),
                window(GrowFromCenter(drawn.point), INSET_AT + POP / 2, 1.0),
                window(FadeIn(drawn.numbers, shift=UP * NUDGE), INSET_AT + POP / 2, 1.0)]

    def _route1(self):
        return self._route(0)

    def _route2(self):
        return self._route(1)

    def _back1(self):
        """Layer 1's tokens fly back to their rows in their experts' colours; the boxes fade."""
        scenes = self.segment.scenes
        moves = [window(FadeAway(VGroup(*self._shown)), 0, 1)] if self._shown else []
        self._shown = []
        n = len(scenes.trace.words)
        for i, (xy, expert) in enumerate(zip(scenes.layout.home, scenes.trace.experts[0],
                                             strict=True)):
            color, start = EXPERT_COLORS[expert], BACK_STAGGER * i / n
            moves += self._change(i, Look(xy, color, color), start, start + 1 - BACK_STAGGER)
        return moves + self._dim()

    def _classify(self):
        """``[CLS]`` moves on to the classifier and the gauge fills to p(spam)."""
        scenes = self.segment.scenes
        trace, layout = scenes.trace, scenes.layout
        target = (CLS_TARGET[0], layout.below + CLS_TARGET[1])
        moves = self._clear() + self._dim()
        self.tokens.mobs[0].set_z_index(CLS_Z)
        moves += self._change(0, Look(target, edge=INK, lw=CLS_LIT_LW), 0, CLS_MOVE_END)
        for i in range(1, len(trace.words)):
            moves += self._change(i, Look(layout.home[i], alpha=FAINT), 0, CLS_MOVE_END)
        steps = classifier_steps(self.detail, trace, target)
        drawn = gauge(self.detail, trace, layout, target[1])
        self.gauge_fill = drawn.fill
        moves += [window(Write(steps), *STEPS_IN),
                  window(FadeIn(drawn.frame), GAUGE_AT, GAUGE_AT + POP),
                  window(GrowFromEdge(drawn.fill, LEFT), GAUGE_AT, GAUGE_FULL),
                  window(FadeIn(drawn.value, shift=LEFT * NUDGE), GAUGE_FULL - POP / 2,
                         GAUGE_FULL + POP / 2),
                  window(FadeIn(drawn.verdict, shift=UP * NUDGE), VERDICT_AT, VERDICT_AT + POP)]
        self._shown = [steps, drawn.frame, drawn.fill, drawn.value, drawn.verdict]
        return moves
