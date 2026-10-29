"""The Manim port of the inference video: same beats, words, numbers and layout as the original."""

import os
import textwrap
from dataclasses import dataclass, replace

import numpy as np
import pytest
from PIL import Image, ImageFilter

manim = pytest.importorskip("manim")

from moe_spam.analysis.benchmark import LAYERS  # noqa: E402
from moe_spam.viz.canvas import Canvas  # noqa: E402
from moe_spam.viz.inference.lanes import BLOCK_H, BLOCK_W, BLOCK_X, LANE_Y  # noqa: E402
from moe_spam.viz.inference.script import BEATS, SCENE_TITLES, captions  # noqa: E402
from moe_spam.viz.inference.video import (  # noqa: E402
    CAPTION_CHARS,
    MODEL_NAMES,
    TITLE,
    TOP_CHART,
    InferenceVideo,
)
from moe_spam.viz.inference_manim.charts import (  # noqa: E402
    change,
    draw_chart,
    draw_words,
    measure_charts,
)
from moe_spam.viz.inference_manim.stream import (  # noqa: E402
    ARRIVE,
    COUNT_GROW,
    LIT_SHARE,
    RAMP,
    stream_state,
)
from moe_spam.viz.inference_manim.video import InferenceManimVideo  # noqa: E402
from moe_spam.viz.manim_kit.glyphs import Glyphs  # noqa: E402
from moe_spam.viz.manim_kit.layout import figure_point  # noqa: E402
from moe_spam.viz.manim_kit.stage import capture  # noqa: E402
from moe_spam.viz.motion import token_progress  # noqa: E402
from moe_spam.viz.style import FOOTER, LAYER_COLORS  # noqa: E402
from test_inference import tiny_trace  # noqa: E402

SMALL = (256, 144)
COMPARED = (640, 360)  # the size the last frame of each scene is compared with matplotlib's at
TILES = (8, 6)  # the frame is compared tile by tile, so a missing or moved part shows
BLUR = 3  # pixels: hides text a pixel or two along (plain text is unhinted in the port)
# Mean grey difference (0-255) allowed in any one tile. Calibrated on the tiny model: matching
# scenes stay under 1.35 (the frame title's tile); blanking a chart's title gives 4.25 or more,
# a row name 2.0 or more, a chart's top number 1.2-1.8 (mostly too small to show: the text
# checks above catch those); another scene's picture gives 46 or more.
MOST_TILE_DIFFERENCE = 1.75
WATCH_FPS = 10  # the frame-by-frame checks look at this many frames a second
MEASURED = ("throughput", "latency", "models")
_PLAYS = {}  # the port played once per module, by fixture name


def on_screen(scene):
    """Every text on screen and not faded out, as written."""
    return {m.source for m in scene.get_mobject_family_members() if isinstance(m, Glyphs)
            and any(g.get_fill_opacity() > 0 for g in m.family_members_with_points())}


def visible(mob):
    return mob.has_points() and (mob.get_fill_opacity() > 0 or (
        mob.get_stroke_width() > 0 and mob.get_stroke_opacity() > 0))


def strays(video, scene):
    """Shapes drawn on screen that the video does not mean to show now."""
    staged = {id(m) for group in video.staged() for m in group.get_family()}
    return [m for m in scene.get_mobject_family_members() if visible(m) and id(m) not in staged]


CHART_LEFT = figure_point(TOP_CHART[0], 0)[0]
BAR_COLORS = {manim.ManimColor(c).to_hex().lower() for c in LAYER_COLORS.values()}


def chart_bars(scene):
    """``(colour, opacity, left, width, middle)`` of every bar drawn in the charts."""
    return [(m.get_fill_color().to_hex().lower(), m.get_fill_opacity(), m.get_left()[0], m.width,
             m.get_center()[1]) for m in scene.get_mobject_family_members()
            if isinstance(m, manim.Rectangle) and visible(m) and m.get_left()[0] > CHART_LEFT - 0.01
            and m.get_fill_color().to_hex().lower() in BAR_COLORS]


@dataclass
class Played:
    video: object
    texts: dict
    strays: dict
    frames: dict
    charts: dict


@pytest.fixture
def played(measured):
    """The port played once at the compared size: by scene, what its last frame shows."""
    if "played" not in _PLAYS:
        video = InferenceManimVideo(tiny_trace(), measured, fps=2, size=COMPARED)
        record = Played(video, {}, {}, {}, {})

        def done(beat, scene):
            record.texts[beat.step] = on_screen(scene)
            record.strays[beat.step] = strays(video, scene)
            record.frames[beat.step] = capture(scene).convert("L")
            record.charts[beat.step] = (video.top, video.bottom)

        video.run(beat_done=done)
        _PLAYS["played"] = record
    return _PLAYS["played"]


@pytest.fixture
def watched(measured):
    """The port played once, frame by frame: ``[(scene, t, texts, chart bars, work)]``.

    ``work`` is the top chart's bars' lengths, in multiply-adds (in that frame's chart).
    """
    if "watched" not in _PLAYS:
        video = InferenceManimVideo(tiny_trace(), measured, fps=WATCH_FPS, size=SMALL)
        seen, beat = [], iter(BEATS)
        state = {"beat": next(beat), "i": 0}

        def frame(scene):
            now = state["beat"]
            state["i"] += 1
            t = state["i"] / now.frames(WATCH_FPS)[0]
            unit = video.top.panel.dx(1)
            seen.append((now.step, t, on_screen(scene), chart_bars(scene),
                         [bar.width / unit for bar in video.top.bars]))

        def done(_, scene):
            state.update(beat=next(beat, None), i=0)

        video.run(frame=frame, beat_done=done)
        _PLAYS["watched"] = (video, seen)
    return _PLAYS["watched"]


def test_the_port_plays_the_beats_of_the_matplotlib_video(played):
    assert list(played.texts) == [beat.step for beat in BEATS]


def test_every_scene_shows_its_title_and_caption_and_the_footer(played, measured):
    video = played.video
    words = captions(video.trace, video.costs, measured, 3)
    for scene, texts in played.texts.items():
        assert {TITLE, FOOTER, SCENE_TITLES[scene]} <= texts
        assert "\n".join(textwrap.wrap(words[scene], CAPTION_CHARS)) in texts
        others = {SCENE_TITLES[s] for s in SCENE_TITLES if s != scene}
        assert not others & texts  # only this scene's title


def chart_texts(layout):
    return {layout.title.string, *(w.string for w in layout.ticks),
            *(w.string for w in layout.values)}


def test_every_scene_shows_the_chart_texts_of_the_matplotlib_frame_and_no_others(played,
                                                                                 measured):
    original = InferenceVideo(tiny_trace(), measured)
    (context, _), = original.segments()
    expected = {beat.step: set().union(*map(chart_texts, measure_charts(original, context, beat)))
                for beat in BEATS}
    for scene, texts in played.texts.items():
        assert expected[scene] <= texts, scene
        before = set().union(*(expected[s] for s in expected if s != scene))
        assert not (before - expected[scene]) & texts, scene


def test_no_scene_leaves_a_shape_behind(played):
    assert {scene: len(shapes) for scene, shapes in played.strays.items()} == dict.fromkeys(
        played.strays, 0)


def test_the_measured_bars_are_as_long_as_the_measured_timings(played, measured):
    sizes, models = measured["sizes"], measured["models"]
    timings = {"throughput": "ms_per_1k_tokens", "latency": "latency_us"}
    for scene in MEASURED:
        top, bottom = played.charts[scene]
        if scene == "models":
            wanted = ([models[k]["one_message_ms"] for k in MODEL_NAMES],
                      [models[k]["ms_per_1k_messages"] for k in MODEL_NAMES])
        else:
            wanted = ([sizes[size][timings[scene]][k] for k in LAYERS] for size in ("ours",
                                                                                     "large"))
        for chart, values in zip((top, bottom), wanted, strict=True):
            widths = [bar.width for bar in chart.bars]
            assert widths == pytest.approx([chart.panel.dx(v) for v in values], rel=1e-6)


def test_the_work_and_weight_bars_are_the_counted_numbers(played):
    video, n = played.video, len(played.video.trace.words)
    for scene in ("stream", "totals"):
        top, bottom = played.charts[scene]
        work = [top.panel.dx(n * video.costs[k].macs_per_token) for k in LAYERS]
        weights = [bottom.panel.dx(video.costs[k].weights) for k in LAYERS]
        assert [bar.width for bar in top.bars] == pytest.approx(work, rel=1e-6)
        assert [bar.width for bar in bottom.bars] == pytest.approx(weights, rel=1e-6)


def test_the_counted_numbers_sit_where_matplotlib_puts_them(played, measured):
    original = InferenceVideo(tiny_trace(), measured)
    (context, _), = original.segments()
    top, _ = measure_charts(original, context, BEATS[1])  # the stream's last frame
    drawn = played.charts["stream"][0]
    for label, words in zip(drawn.values, top.values, strict=True):
        expected = draw_words(words)
        assert label.get_left() == pytest.approx(expected.get_left(), abs=1e-6)
        assert label.get_bottom() == pytest.approx(expected.get_bottom(), abs=1e-6)


def test_the_counter_only_counts_tokens_that_have_gone_in(watched):
    video, seen = watched
    n, trace = len(video.trace.words), video.trace
    stream = [(t, texts, work) for scene, t, texts, _, work in seen if scene == "stream"]
    assert len(stream) == BEATS[1].frames(WATCH_FPS)[0]
    for t, texts, work in stream:
        done = token_progress(t, n)
        counted = min(n, int(done) + 1)  # as the matplotlib video counts them
        assert f"Multiply-adds so far ({counted} of {n} tokens)" in texts
        assert trace.words[min(int(done), n - 1)] in texts  # the word in the boxes
        most = [counted * video.costs[k].macs_per_token for k in LAYERS]
        assert all(w <= m * (1 + 1e-6) for w, m in zip(work, most, strict=True))
        if done >= n or done % 1 >= COUNT_GROW:  # past a counted token's growth: its bars agree
            assert work == pytest.approx(most, rel=1e-6)


def test_measured_bars_grow_from_the_axis_and_never_turn_into_other_values(watched, played):
    _, seen = watched
    charts = played.charts
    for scene, _, _, bars, _ in seen:
        if scene not in MEASURED:
            continue
        before = BEATS[[b.step for b in BEATS].index(scene) - 1].step
        new = [b for chart in charts[scene] for b in chart.bars]
        old = [b for chart in charts[before] for b in chart.bars]
        for color, opacity, left, width, middle in bars:
            growing = [b for b in new if abs(b.get_center()[1] - middle) < 1e-3
                       and b.get_fill_color().to_hex().lower() == color]
            fading = [b for b in old if abs(b.width - width) < 1e-6
                      and b.get_fill_color().to_hex().lower() == color]
            if opacity >= 1 - 1e-9:  # a bar at full strength is one of this scene's, growing
                assert growing and width <= growing[0].width + 1e-9, scene
                assert left == pytest.approx(growing[0].get_left()[0], abs=1e-6)
            else:  # or one of the last scene's, fading away at its own length
                assert fading or (growing and width <= growing[0].width + 1e-9), scene


def test_a_token_counts_from_the_moment_it_goes_in_and_its_work_grows_in_at_once():
    n, last = 6, 0.0
    for t in np.linspace(0.001, 1, 400):
        done = token_progress(t, n)
        state = stream_state(done, n)
        assert state.counted == min(n, int(done) + 1)
        assert state.token == min(int(done), n - 1)
        assert state.counted - 1 <= state.worked <= state.counted
        if done >= n or done % 1 >= COUNT_GROW:  # the bars show the counted work, as the number
            assert state.worked == state.counted
        assert state.worked >= last  # the bars only grow
        last = state.worked


def test_the_stream_ends_on_the_last_token_lit_as_matplotlib_draws_it():
    end = stream_state(6.0, 6)
    assert (end.token, end.words, end.lit, end.router, end.worked, end.counted) == (
        5, ((5, 1.0),), 1, 1, 6, 6)
    assert end.dot is None


def test_the_layers_light_while_a_token_is_worked_on_and_go_dark_before_the_next():
    on_its_way = stream_state(1 + ARRIVE / 2, 6)
    assert on_its_way.dot is not None and on_its_way.lit == 0
    assert stream_state(1 + (ARRIVE + LIT_SHARE + RAMP) / 2, 6).lit == 1
    assert stream_state(1 + (LIT_SHARE + RAMP + 1) / 2, 6).lit == 0  # dark before the next
    assert stream_state(5 + (LIT_SHARE + RAMP + 1) / 2, 6).lit == 1  # the last token stays lit


def test_the_next_word_comes_in_once_the_layers_are_dark_and_is_whole_when_counted():
    assert stream_state(1.0, 6).words == ((1, 1.0),)  # as the matplotlib video shows it
    assert stream_state(1 + LIT_SHARE + RAMP / 2, 6).words == ((1, 1.0),)
    (now, fading), (after, coming) = stream_state(1.99, 6).words
    assert (now, after) == (1, 2) and 0 < fading < coming and fading + coming == 1
    assert stream_state(5.99, 6).words == ((5, 1.0),)  # no word after the last
    assert 0 < stream_state(0.01, 6).words[0][1] < 1  # the first comes in from nothing


def test_an_experts_idle_and_working_labels_are_never_drawn_together(played):
    lanes = played.video.lanes
    _, idle, working = lanes.experts[0]
    for level in np.linspace(0, 1, 21):
        lanes.show_layers(level, level, 0)
        assert min(idle.get_fill_opacity(), working.get_fill_opacity()) == 0
    lanes.show_layers(0, 0, 0)  # back as the totals scene leaves it


def test_the_moe_lane_sends_each_token_to_its_expert_past_no_other(played):
    lanes = played.video.lanes
    y, panel = LANE_Y["moe"], lanes.panel
    reach = (lanes.dot_radius, lanes.dot_radius * panel.dx(1) / panel.dy(1))  # data units
    for expert in range(3):
        track = lanes.dot_track("moe", expert)
        for e in range(3):
            x0, x1 = BLOCK_X + e * BLOCK_W + 0.4, BLOCK_X + (e + 1) * BLOCK_W - 0.4
            near = [x0 - reach[0] < x < x1 + reach[0] and abs(py - y) < BLOCK_H / 2 + reach[1]
                    for x, py in track]
            if e == expert:
                assert near[-1] and x0 < track[-1][0] < x1 and abs(track[-1][1] - y) < BLOCK_H / 2
            else:
                assert not any(near), (expert, e)


def test_the_dense_lanes_take_every_token_into_their_network(played):
    lanes = played.video.lanes
    for layer, networks in (("dense", 1), ("wide", 3)):
        x, y = lanes.dot_track(layer, 0)[-1]
        assert BLOCK_X < x < BLOCK_X + BLOCK_W * networks
        assert abs(y - LANE_Y[layer]) < BLOCK_H / 2


def test_the_last_streamed_token_lights_its_expert_alone(played):
    video = played.video
    chosen = video.trace.experts[0][-1]
    texts = played.texts["stream"]
    assert f"expert {chosen + 1}" in texts and f"expert {chosen + 1}  (idle)" not in texts
    assert all(f"expert {e + 1}  (idle)" in texts for e in range(3) if e != chosen)
    assert all(f"expert {e + 1}  (idle)" in played.texts["totals"] for e in range(3))


def test_each_scene_ends_on_the_picture_the_matplotlib_video_draws(played, measured, tmp_path):
    original = InferenceVideo(tiny_trace(), measured)
    (context, _), = original.segments()
    for beat in BEATS:
        with Canvas(tmp_path / f"{beat.step}.jpg") as canvas:
            original.draw(canvas, context, beat, 1.0)
        with Image.open(tmp_path / f"{beat.step}.jpg") as img:
            expected = img.convert("L").resize(COMPARED, Image.LANCZOS)
        drawn, expected = (np.asarray(im.filter(ImageFilter.GaussianBlur(BLUR)), dtype=float)
                           for im in (played.frames[beat.step], expected))
        difference = np.abs(drawn - expected)
        rows, cols = TILES
        tiles = [tile.mean() for band in np.array_split(difference, rows, axis=0)
                 for tile in np.array_split(band, cols, axis=1)]
        assert max(tiles) < MOST_TILE_DIFFERENCE, beat.step


def test_render_draws_as_many_frames_as_the_matplotlib_video(tmp_path, measured):
    video = InferenceManimVideo(tiny_trace(), measured, fps=2, size=SMALL)
    n = video.render(tmp_path / "frames")
    assert n == sum(sum(beat.frames(2)) for beat in BEATS)
    assert len(os.listdir(tmp_path / "frames")) == n


def test_the_port_needs_three_experts(tmp_path, measured):
    with pytest.raises(ValueError, match="3 experts"):
        InferenceManimVideo(tiny_trace(n_experts=2), measured, fps=2, size=SMALL).render(tmp_path)


def test_the_port_needs_a_scene_for_every_beat_before_it_draws(tmp_path, measured, monkeypatch):
    monkeypatch.delattr(InferenceManimVideo, "_models")
    (tmp_path / "0000000.jpg").write_bytes(b"an old frame")
    with pytest.raises(ValueError, match="models"):
        InferenceManimVideo(tiny_trace(), measured, fps=2, size=SMALL).render(tmp_path)
    assert (tmp_path / "0000000.jpg").exists()  # checked before old frames are deleted


def test_a_chart_keeps_what_stays_moves_what_moves_and_draws_what_is_new(played):
    old = played.charts["latency"][0]
    layout = old.layout
    ticks = (layout.ticks[0], replace(layout.ticks[1], anchor=(0.0, 0.0)), layout.ticks[2],
             replace(layout.ticks[0], string="a new row"))
    new = draw_chart(replace(layout, keys=(*layout.keys, "new"), ticks=ticks,
                             bars=(*layout.bars, layout.bars[0]),
                             values=(*layout.values, layout.values[0]), spine=("#000000", 2.0)))
    shown, moves = change(old, new, 0.12, 0.85)
    assert shown.ticks[0] is old.ticks[0] and shown.title is old.title  # kept as they are
    assert shown.ticks[1] is new.ticks[1] and shown.ticks[3] is new.ticks[3]  # moved, and new
    assert shown.spine is new.spine and shown.bars == new.bars
    assert len(moves) > len(layout.keys)


def test_measuring_a_frame_without_the_charts_says_so():
    class Blank:
        def draw(self, canvas, context, beat, t):
            canvas.title("nothing here")

    with pytest.raises(ValueError, match="no chart"):
        measure_charts(Blank(), {}, BEATS[0])
