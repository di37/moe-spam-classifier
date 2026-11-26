"""The series' introduction and conclusion, drawn with Manim.

They look like the series' other Manim videos: the frame's title at the top left, each
scene's title at the top right with its caption under it, and the footer. Each scene's drawing
fades out as the next one comes in. The introduction's FFN and experts scenes are the
why-MoE video's block, its tokens routed by the trained router.
"""

from abc import abstractmethod

from moe_spam.paths import PATHS
from moe_spam.viz.manim_kit.change import FADE, fade_out, retitle, scene_texts
from moe_spam.viz.manim_kit.layout import Panel, footer, title
from moe_spam.viz.manim_kit.stage import ManimVideo
from moe_spam.viz.series import drawings
from moe_spam.viz.series.script import (
    CAPTION_CHARS,
    CONCLUSION_BEATS,
    CONCLUSION_TITLE,
    CONCLUSION_TITLES,
    INTRO_BEATS,
    INTRO_TITLE,
    INTRO_TITLES,
    PARTS,
    conclusion_captions,
    intro_captions,
    stats,
)
from moe_spam.viz.shapes import HEIGHT, WIDTH
from moe_spam.viz.style import FIGURE_PX, INK, INK_2, LAYER_COLORS
from moe_spam.viz.video import FPS
from moe_spam.viz.why_moe.diagram import LAYER_NAMES, chip_positions
from moe_spam.viz.why_moe.video import WhyMoeVideo
from moe_spam.viz.why_moe_manim import routing
from moe_spam.viz.why_moe_manim.bars import Act
from moe_spam.viz.why_moe_manim.block import Block


class SeriesVideo(ManimVideo):
    """A video of the series' own: titled scenes, each with its drawing.

    Subclasses set ``title``, ``beats`` and ``titles`` (scene titles by step), write
    ``captions``, and draw each beat's scene in a method named after its step, ``_<step>``.

    Attributes:
        story: The video's story (its numbers).
        frame: The full-frame panel (160 × 90) everything is drawn on.
        block: The why-MoE block while it is on screen, else None.
    """

    title = ""
    beats = ()
    titles = {}

    def __init__(self, story, paths=PATHS, fps=FPS, size=FIGURE_PX):
        """Creates the video of ``story``; see the attributes."""
        super().__init__(paths, fps, size)
        self.story = story
        self.frame = Panel([0, 0, 1, 1], (0, WIDTH), (0, HEIGHT))
        self.block = None
        self._shown = []

    @abstractmethod
    def captions(self):
        """Returns ``{step: caption}``."""

    def check(self):
        """Raises ``ValueError`` if a beat has no scene here, before any frame is drawn."""
        missing = [beat.step for beat in self.beats if not hasattr(self, f"_{beat.step}")]
        if missing:
            raise ValueError(f"{self.name} has no scene for the beats {missing}")

    def timeline(self, scene):
        """Yields each beat with its animations: the change of titles, then its scene."""
        words = self.captions()
        self.block, self._shown = None, []
        self._chrome = (footer(), title(self.title))
        first = self.beats[0].step
        self._note, self._caption = scene_texts(self.titles[first], words[first], CAPTION_CHARS)
        scene.add(*self._chrome, self._note, self._caption)
        for k, beat in enumerate(self.beats):
            moves = self._retitle(beat.step, words[beat.step]) if k else []
            yield beat, moves + getattr(self, f"_{beat.step}")()

    def staged(self):
        """The shapes the video means to have on screen now, while it plays (for checks)."""
        return [*self._chrome, self._note, self._caption, *self._on_screen()]

    def _on_screen(self):
        """The scene's drawing now: the block, if it is up, and every act's shapes."""
        return [*(self.block.shown() if self.block else []), *self._shown]

    def _retitle(self, step, words):
        """The last scene's title and caption fade out, then this scene's fade in."""
        self._note, self._caption, moves = retitle([self._note, self._caption],
                                                   self.titles[step], words, CAPTION_CHARS)
        return moves

    def _show(self, act):
        """The last scene's drawing fades out, and ``act``'s comes in."""
        moves = fade_out(self._on_screen())
        self.block, self._shown = None, list(act.shown)
        return moves + act.moves

    def _add(self, act):
        """``act``'s shapes come in beside what is already on screen."""
        self._shown += act.shown
        return act.moves


class IntroManimVideo(SeriesVideo):
    """The series' introduction: the task, the idea, the real numbers, and the seven parts."""

    name = "intro_manim"
    title = INTRO_TITLE
    beats = INTRO_BEATS
    titles = INTRO_TITLES

    def check(self):
        """Raises ``ValueError`` unless the model has three experts, as the why-MoE video."""
        WhyMoeVideo(self.story.why, self.paths, self.fps).check()
        super().check()

    def captions(self):
        """Returns the introduction's captions."""
        return intro_captions(self.story)

    def _series(self):
        return self._show(drawings.title_card(self.frame, self.story.n_experts, FADE))

    def _task(self):
        return self._show(drawings.message_flow(self.frame, self.story.messages, FADE))

    def _ffn(self):
        moves = self._show(Act([], []))
        why = self.story.why
        chips = tuple(zip(why.words, chip_positions(why.words), why.experts, strict=False))
        self.block = Block(self.frame, why, chips)
        return moves + self.block.build()

    def _experts(self):
        return (self.block.split(FADE) + routing.route(self.block)
                + self._add(drawings.explainer(self.frame, self.story.n_experts, FADE)))

    def _numbers(self):
        return self._show(drawings.stat_cards(self.frame, stats(self.story), FADE))

    def _parts(self):
        return self._show(drawings.roadmap(self.frame, PARTS, FADE))

    def _begin(self):
        return self._add(drawings.start_here(self.frame, FADE))


class ConclusionManimVideo(SeriesVideo):
    """The series' conclusion: what it showed, from the runs' numbers, and a thank-you."""

    name = "conclusion_manim"
    title = CONCLUSION_TITLE
    beats = CONCLUSION_BEATS
    titles = CONCLUSION_TITLES

    def captions(self):
        """Returns the conclusion's captions."""
        return conclusion_captions(self.story)

    def _route(self):
        return self._show(drawings.equations(self.frame, FADE))

    def _balance(self):
        s = self.story
        rows = (("without load balancing", s.busiest_without),
                ("with load balancing", s.busiest_with))
        even = 1 / s.n_experts
        return self._show(drawings.bar_chart(
            self.frame, "Layer 2: the busiest expert's share of the tokens", rows, FADE,
            fmt="{:.0%}", colors=(INK, INK_2), top=1.0,
            reference=(even, f"even split, {even:.0%}")))

    def _compute(self):
        names = ("dense", "wide", "moe")
        rows = tuple((LAYER_NAMES[n], self.story.costs[n].macs_per_token) for n in names)
        return self._show(drawings.bar_chart(self.frame, "Multiply-adds per token", rows, FADE,
                                             colors=tuple(LAYER_COLORS[n] for n in names)))

    def _accuracy(self):
        s = self.story
        colors = tuple(INK if name == s.moe else INK_2 for name, _ in s.results)
        return self._show(drawings.bar_chart(
            self.frame, f"Test mistakes, of {s.n_test:,} messages", s.results, FADE,
            fmt="{:d}", colors=colors))

    def _thanks(self):
        return self._show(drawings.thanks_card(self.frame, self.story.n_experts, FADE))
