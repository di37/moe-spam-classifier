"""The inference video drawn with Manim, beside the matplotlib one.

It has the same beats, scene titles, captions, numbers and layout as ``inference.video``, so the
two can be compared frame for frame. What changes is how things move: the lanes are drawn in
one after the other; as the message streams, each token's word comes into the boxes and a dot
carries it along every lane, into the dense networks and, in the MoE lane, through the router
into the one expert it picks, while the networks at work light up and the work bars grow by
what each token costs. Counted numbers change as the matplotlib video counts them. The measured
charts change into the next comparison by keeping or sliding their row names and rolling their
titles, fading their bars and growing the new ones from the axis: a measured bar is never
turned into another value.
"""

from dataclasses import replace

from manim import Indicate, UpdateFromAlphaFunc, VGroup, linear

from moe_spam.paths import PATHS
from moe_spam.viz.inference.script import BEATS, SCENE_TITLES
from moe_spam.viz.inference.video import CAPTION_CHARS, LANES_RECT, TITLE, InferenceVideo
from moe_spam.viz.inference_manim import charts
from moe_spam.viz.inference_manim.counter import Counter
from moe_spam.viz.inference_manim.lanes import PANEL_LIMITS, Lanes
from moe_spam.viz.inference_manim.stream import stream_state
from moe_spam.viz.manim_kit.change import FADE, retitle, scene_texts
from moe_spam.viz.manim_kit.layout import Panel, footer, title
from moe_spam.viz.manim_kit.stage import FadeAway, ManimVideo, window
from moe_spam.viz.motion import token_progress
from moe_spam.viz.style import FIGURE_PX, INK
from moe_spam.viz.video import FPS

CHANGE_SECONDS = 0.12  # so a scene change takes this long, in the long stream beat too
SETUP_END = 0.95  # the setup scene has drawn everything by then
COUNTER_END = 0.45  # and the work counter, still at nought, by then
GROWN = 0.85  # a measured scene's bars and numbers are all in by then
NOTICE = (0.3, 0.65), (0.55, 0.9)  # totals: when the MoE row of each chart is pointed out
NOTICE_SCALE = 1.06  # its name swells this much and back: still clear of the axis line


class InferenceManimVideo(ManimVideo):
    """Counted work and weights, then measured time, of dense and MoE layers, in Manim.

    Attributes:
        trace: The streamed message (a ``MessageTrace`` of the trained MoE model).
        measured: What ``Benchmark.record`` saved.
        original: The matplotlib ``InferenceVideo`` of the same inputs (its layout is read).
        d_ff: The width of one expert.
        costs: ``{layer: LayerCost}`` at this project's size.
        panel: The lanes' panel.
        lanes: The ``Lanes``, once the setup scene has made them.
        top: The top ``BarChart`` on screen; ``bottom`` the one under it.
    """

    name = "inference_manim"

    def __init__(self, trace, measured, d_ff=None, paths=PATHS, fps=FPS, size=FIGURE_PX):
        """Creates the video; see the attributes and ``InferenceVideo``."""
        super().__init__(paths, fps, size)
        self.original = InferenceVideo(trace, measured, d_ff=d_ff, paths=paths, fps=fps)
        self.trace, self.measured = trace, measured
        self.d_ff, self.costs = self.original.d_ff, self.original.costs
        self.panel = Panel(LANES_RECT, PANEL_LIMITS, PANEL_LIMITS)
        self.lanes = self.top = self.bottom = None

    def check(self):
        """Raises ``ValueError`` unless the model has three experts and every beat a scene.

        Both are checked before any frame is drawn.
        """
        self.original.check()
        missing = [beat.step for beat in BEATS if not hasattr(self, f"_{beat.step}")]
        if missing:
            raise ValueError(f"the Manim inference video has no scene for the beats {missing}")

    def timeline(self, scene):
        """Yields each beat of ``BEATS`` with its animations."""
        (words, _), = self.original.segments()
        self._layouts = {beat.step: charts.measure_charts(self.original, words, beat)
                         for beat in BEATS}
        self._chrome = (footer(), title(TITLE))
        self._note, self._caption = scene_texts(SCENE_TITLES[BEATS[0].step],
                                                words[BEATS[0].step], CAPTION_CHARS)
        scene.add(*self._chrome, self._note, self._caption)
        for k, beat in enumerate(BEATS):
            fade = min(FADE, CHANGE_SECONDS / beat.seconds)
            moves = self._retitle(beat.step, words[beat.step], fade) if k else []
            yield beat, moves + getattr(self, f"_{beat.step}")(scene, fade)

    def staged(self):
        """The shapes the video means to have on screen now, while it plays (for checks)."""
        drawn = [] if self.lanes is None else [*self.lanes.shapes(), *self.top.shapes(),
                                               *self.bottom.shapes()]
        return [*self._chrome, self._note, self._caption, *drawn]

    def _retitle(self, name, words, fade):
        """The last scene's title and caption fade out, then this scene's fade in."""
        self._note, self._caption, moves = retitle([self._note, self._caption],
                                                   SCENE_TITLES[name], words, CAPTION_CHARS, fade)
        return moves

    def _setup(self, scene, fade):
        """The three lanes are drawn in, then the work counter and the weights chart."""
        trace = self.trace
        self.lanes = Lanes(self.panel, self.costs, self.d_ff, trace.n_experts, trace.words,
                           trace.experts[0])
        top, bottom = self._layouts["setup"]
        self._counter = Counter(top, self.costs, len(trace.words))
        self.top, self.bottom = self._counter.chart, charts.draw_chart(bottom)
        return (self.lanes.appear() + self._counter.appear(charts.INTRO, COUNTER_END)
                + charts.appear(self.bottom, charts.INTRO, SETUP_END))

    def _stream(self, scene, fade):
        """Each token goes through the lanes; the work bars count it."""
        n, lanes, counter = len(self.trace.words), self.lanes, self._counter

        def step(_, alpha):
            state = stream_state(token_progress(alpha, n), n)
            lanes.show(state)
            counter.show(state.worked, state.counted)

        moving = VGroup(*dict.fromkeys([*lanes.streaming(), *lanes.lit_shapes(),
                                        *counter.chart.shapes()]))
        return [window(UpdateFromAlphaFunc(moving, step, rate_func=linear), 0, 1,
                       adding=lanes.streaming())]

    def _totals(self, scene, fade):
        """The layers go quiet; the MoE row of each chart is pointed out."""
        lanes, last = self.lanes, self.trace.experts[0][-1]
        scene.remove(*lanes.dots.values())  # unseen since the last token reached its network
        self.top = replace(self.top, layout=self._layouts["totals"][0])
        words = VGroup(*(slot for pair in lanes.slots.values() for slot in pair))

        def quiet(_, alpha):
            lanes.show_layers(1 - alpha, 1 - alpha, last)

        moves = [window(FadeAway(words), 0, fade / 2),
                 window(UpdateFromAlphaFunc(VGroup(*lanes.lit_shapes()), quiet), 0, fade)]
        for chart, (start, end) in zip((self.top, self.bottom), NOTICE, strict=True):
            moves.append(window(Indicate(chart.ticks[-1], scale_factor=NOTICE_SCALE, color=INK),
                                start, end))
        return moves

    def _change(self, name, fade):
        """The moves from the charts on screen to scene ``name``'s."""
        moves = []
        for side, layout in zip(("top", "bottom"), self._layouts[name], strict=True):
            shown, chart_moves = charts.change(getattr(self, side), charts.draw_chart(layout),
                                               fade, GROWN)
            setattr(self, side, shown)
            moves += chart_moves
        return moves

    def _throughput(self, scene, fade):
        return self._change("throughput", fade)

    def _latency(self, scene, fade):
        return self._change("latency", fade)

    def _models(self, scene, fade):
        return self._change("models", fade)
