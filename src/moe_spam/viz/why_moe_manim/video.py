"""The "why MoE" video drawn with Manim, beside the matplotlib one.

It has the same beats, titles, captions, numbers and layout as ``why_moe.video``, so each beat
ends on the matplotlib video's frame. What changes is how things move: the dense block is
drawn in from the tokens up, its FFN box widens into the 3× wider one and is then cut into
three experts that move apart and take their colours, the arrow into it shrinks to make room
for the router, and each token travels to the expert the trained router picked for it. Bars
grow to their real lengths, the tradeoff's points come in one by one, and every scene change
fades the last scene's drawing out while the next one comes in.
"""

from manim import FadeIn

from moe_spam.paths import PATHS
from moe_spam.viz.manim_kit.change import FADE, fade_out, retitle, scene_texts
from moe_spam.viz.manim_kit.layout import Panel, footer, title
from moe_spam.viz.manim_kit.stage import ManimVideo, window
from moe_spam.viz.shapes import HEIGHT, WIDTH
from moe_spam.viz.style import FIGURE_PX
from moe_spam.viz.video import FPS
from moe_spam.viz.why_moe.diagram import chip_positions
from moe_spam.viz.why_moe.script import BEATS, SCENE_TITLES, TITLE, captions
from moe_spam.viz.why_moe.video import CAPTION_CHARS, WhyMoeVideo, order_index
from moe_spam.viz.why_moe_manim import bars, charts, routing
from moe_spam.viz.why_moe_manim.bars import INTRO
from moe_spam.viz.why_moe_manim.block import Block

ROW_GROWTH = (FADE, 0.5)  # a layer's cost rows grow in by half way, as matplotlib fades them in


class WhyMoeManimVideo(ManimVideo):
    """Why MoE: capacity without compute, on the trained models' real numbers, in Manim.

    Attributes:
        story: The ``WhyMoeStory``.
        chips: ``(word, x, expert)`` of each token chip under the block.
        frame: The full-frame panel (160 × 90) the block and the bars are drawn in.
        block: The block on the left (a ``Block``), once the video plays.
        named: Shapes the checks look at, by name: the cost bars by ``(key, layer)``, the
            tradeoff's points and panel, the share cells and the mistake bars.
    """

    name = "why_moe_manim"

    def __init__(self, story, paths=PATHS, fps=FPS, size=FIGURE_PX):
        """Creates the video of ``story``; see the attributes."""
        super().__init__(paths, fps, size)
        self.story = story
        self.chips = tuple(zip(story.words, chip_positions(story.words), story.experts,
                               strict=False))
        self.frame = Panel([0, 0, 1, 1], (0, WIDTH), (0, HEIGHT))
        self.block = None
        self.named = {}

    def check(self):
        """Raises ``ValueError`` unless the model has three experts, as the matplotlib video.

        It also checks that every beat of the script has a scene here, before any frame is drawn.
        """
        WhyMoeVideo(self.story, self.paths, self.fps).check()
        missing = [beat.step for beat in BEATS if not hasattr(self, f"_{beat.step}")]
        if missing:
            raise ValueError(f"the Manim why-MoE video has no scene for the beats {missing}")

    def timeline(self, scene):
        """Yields each beat of ``BEATS`` with its animations."""
        words = captions(self.story)
        self.block = Block(self.frame, self.story, self.chips)
        self._costs = bars.CostBars(self.frame, self.story.costs)
        self._shown, self.named = [], {"cost bars": {}}
        self._chrome = (footer(), title(TITLE))
        first = BEATS[0].step
        self._note, self._caption = scene_texts(SCENE_TITLES[first], words[first], CAPTION_CHARS)
        scene.add(*self._chrome, self._note, self._caption)
        for k, beat in enumerate(BEATS):
            moves = self._retitle(beat.step, words[beat.step]) if k else []
            yield beat, moves + getattr(self, f"_{beat.step}")(scene)

    def staged(self):
        """The shapes the video means to have on screen now, while it plays (for checks)."""
        return [*self._chrome, self._note, self._caption, *self.block.shown(), *self._shown]

    def _retitle(self, name, words):
        """The last scene's title and caption fade out, then this scene's fade in."""
        self._note, self._caption, moves = retitle([self._note, self._caption],
                                                   SCENE_TITLES[name], words, CAPTION_CHARS)
        return moves

    def _clear(self):
        """The right-hand drawing fades out before the next one comes in."""
        return fade_out(self._shown)

    def _show(self, act):
        """The moves into a scene that replaces the right-hand drawing with ``act``'s."""
        moves = self._clear()
        self._shown = list(act.shown)
        self.named.update(act.named)
        return moves + act.moves

    def _cost_rows(self, name):
        """Layer ``name``'s rows of the cost bars grow in under the ones already there."""
        act = self._costs.row(name, order_index(name), *ROW_GROWTH)
        self._shown += act.shown
        self.named["cost bars"].update(act.named)
        return act.moves

    def _dense(self, scene):
        headings = self._costs.headings()
        self._shown = [headings]
        return [*self.block.build(), window(FadeIn(headings), 0, INTRO),
                *self._cost_rows("dense")]

    def _wide(self, scene):
        return self.block.widen() + self._cost_rows("wide")

    def _moe(self, scene):
        return self.block.split(FADE) + routing.route(self.block) + self._cost_rows("moe")

    def _tradeoff(self, scene):
        return self._show(charts.tradeoff(self.story.costs, FADE))

    def _specialize(self, scene):
        return self._show(charts.shares(self.story, FADE))

    def _verdict(self, scene):
        return self._show(bars.results(self.frame, self.story.results, FADE))
