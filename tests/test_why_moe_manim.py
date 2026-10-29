"""The Manim why-MoE video: the same beats, words, numbers and pictures as the matplotlib one."""

import dataclasses
import os
import textwrap

import numpy as np
import pytest
from matplotlib.colors import to_hex
from PIL import Image, ImageFilter

manim = pytest.importorskip("manim")

from moe_spam.viz.canvas import Canvas  # noqa: E402
from moe_spam.viz.manim_kit.glyphs import Glyphs  # noqa: E402
from moe_spam.viz.manim_kit.layout import Panel  # noqa: E402
from moe_spam.viz.manim_kit.stage import capture  # noqa: E402
from moe_spam.viz.shapes import HEIGHT, WIDTH  # noqa: E402
from moe_spam.viz.style import EXPERT_COLORS, FOOTER, INK_2, blend  # noqa: E402
from moe_spam.viz.why_moe.diagram import BARS, DENSE_W, EXPERT_W, GAP, LAYER_NAMES, expert_x  # noqa: E402
from moe_spam.viz.why_moe.script import BEATS, SCENE_TITLES, TITLE, captions  # noqa: E402
from moe_spam.viz.why_moe.video import CAPTION_CHARS, WhyMoeVideo  # noqa: E402
from moe_spam.viz.why_moe_manim import charts  # noqa: E402
from moe_spam.viz.why_moe_manim.measure import measured_text, pixel_point  # noqa: E402
from moe_spam.viz.why_moe_manim.video import WhyMoeManimVideo  # noqa: E402
from test_lessons import why_story  # noqa: E402

SMALL = (256, 144)
COMPARED = (640, 360)  # the size the last frame of each beat is compared with matplotlib's at
TILES = (8, 6)  # the frame is compared tile by tile, so a missing or moved part shows
BLUR = 3  # pixels: hides text a pixel or two along (plain text is unhinted in the port)
# Mean grey difference (0-255) allowed in any one tile. Calibrated on this story: matching beats
# stay under 2.23 (anti-aliasing on the dark bars; the title band is under 1.1); another beat's
# frame gives 37 or more. Blanking one line of text (a bar's value, the router's name, a share,
# a layer's name) raises its own tile to 2.45 at most, so missing text is left to the text
# checks.
MOST_TILE_DIFFERENCE = 2.6
FRAME = Panel([0, 0, 1, 1], (0, WIDTH), (0, HEIGHT))
SHARES = np.array([[0.7, 0.2, 0.1], [0.25, 0.5, 0.25], [np.nan, np.nan, np.nan]])
SIDE_TEXTS = {"One feed-forward layer": ("dense", "wide", "moe"),
              "weights stored (capacity)": ("tradeoff",),
              "Layer 1: share of each kind of token sent to each expert": ("specialize",),
              "Test mistakes, of 1,027 messages (accuracy)": ("verdict",)}


def story(n_experts=3):
    """The matplotlib video's test story, with uneven shares (one kind of token never seen)."""
    base = why_story(n_experts)
    return dataclasses.replace(base, shares=SHARES) if n_experts == 3 else base


def wrap(words):
    return "\n".join(textwrap.wrap(words, CAPTION_CHARS))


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


@pytest.fixture(scope="module")
def played():
    """The video played once: what each beat ends on, and the FFN's width at every frame."""
    video = WhyMoeManimVideo(story(), fps=2, size=COMPARED)
    texts, stray, frames, widths, ends = {}, {}, {}, [], []

    def frame(scene):
        widths.append(video.block.ffn.width)

    def done(beat, scene):
        texts[beat.step] = on_screen(scene)
        stray[beat.step] = strays(video, scene)
        frames[beat.step] = capture(scene).convert("L")
        ends.append(len(widths))

    video.run(frame=frame, beat_done=done)
    return {"video": video, "texts": texts, "strays": stray, "frames": frames,
            "widths": widths, "ends": ends}


def test_the_port_plays_the_beats_of_the_matplotlib_video(played):
    assert list(played["texts"]) == [beat.step for beat in BEATS]


def test_every_beat_shows_its_own_title_and_caption_and_none_of_the_others(played):
    words = captions(story())
    for step, texts in played["texts"].items():
        assert {TITLE, FOOTER, SCENE_TITLES[step], wrap(words[step])} <= texts
        others = [s for s in SCENE_TITLES if s != step]
        assert not {SCENE_TITLES[s] for s in others} & texts
        assert not {wrap(words[s]) for s in others} & texts


def test_the_right_hand_side_shows_only_its_own_beats_chart(played):
    for heading, steps in SIDE_TEXTS.items():
        assert [s for s, texts in played["texts"].items() if heading in texts] == list(steps)


def test_no_beat_leaves_a_shape_behind(played):
    stray = played["strays"]
    assert {step: len(shapes) for step, shapes in stray.items()} == dict.fromkeys(stray, 0)


def test_the_ffn_widens_smoothly_from_dense_to_three_times_wider(played):
    widths, ends = played["widths"], played["ends"]
    assert widths[ends[0] - 1] == pytest.approx(FRAME.dx(DENSE_W))
    wide = widths[ends[0]:ends[1]]
    assert np.all(np.diff(wide) > 0) and wide[0] < FRAME.dx(3 * (EXPERT_W + GAP))
    assert wide[-1] == pytest.approx(FRAME.dx(3 * (EXPERT_W + GAP)))


def test_the_wide_ffn_splits_into_three_experts_with_gaps(played):
    boxes = played["video"].block.ffn.submobjects
    assert [b.width for b in boxes] == pytest.approx([FRAME.dx(EXPERT_W)] * 3)
    centres = [b.get_center()[0] for b in boxes]
    assert centres == pytest.approx([FRAME.point(expert_x(e, 3), 0)[0] for e in range(3)])


def test_the_router_sends_each_token_to_its_trained_expert(played):
    s, texts = story(), played["texts"]["moe"]
    counts = [s.experts.count(e) for e in range(3)]
    assert {f"{c} of {len(s.words)} tokens" for c in counts} <= texts
    edges = [chip.box.get_stroke_color().to_hex().lower() for chip in played["video"].block.chips]
    assert edges == [EXPERT_COLORS[e] for e in s.experts]


def test_the_cost_bars_are_as_long_as_the_counts(played):
    s, bars = story(), played["video"].named["cost bars"]
    label_x, bar_x, length = BARS
    top = max(max(c.weights, c.macs_per_token) for c in s.costs.values())
    for (key, name), bar in bars.items():
        assert bar.width == pytest.approx(FRAME.dx(length * getattr(s.costs[name], key) / top))
        assert bar.get_left()[0] == pytest.approx(FRAME.point(bar_x, 0)[0])
    assert len(bars) == 2 * len(s.costs)
    labels = {f"{getattr(c, key):,}" for c in s.costs.values() for key in ("weights",
                                                                          "macs_per_token")}
    assert labels | set(LAYER_NAMES.values()) <= played["texts"]["moe"]


def test_the_tradeoff_points_sit_at_each_layers_weights_and_multiply_adds(played):
    video, s = played["video"], story()
    panel = video.named["tradeoff panel"]
    for point, cost in zip(video.named["points"], s.costs.values(), strict=True):
        assert point.get_center() == pytest.approx(panel.point(cost.weights, cost.macs_per_token))
    assert {"same compute as dense", "same capacity\nas wide", "100k"} <= played["texts"][
        "tradeoff"]


def test_the_shares_are_shaded_and_written_like_draw_shares(played):
    cells, texts = played["video"].named["cells"], played["texts"]["specialize"]
    for (g, e), cell in cells.items():
        expected = blend(EXPERT_COLORS[e], SHARES[g, e])
        assert cell.get_fill_color().to_rgb() == pytest.approx(expected, abs=1 / 255)
    assert len(cells) == np.isfinite(SHARES).sum()
    assert {f"{v:.2f}" for v in SHARES[np.isfinite(SHARES)]} | {"–", "numbers"} <= texts


def test_the_mistake_bars_are_as_long_as_the_mistakes(played):
    s, bars = story(), played["video"].named["result bars"]
    worst = max(errors for _, errors, _ in s.results)
    widths = [bar.width for bar in bars]
    assert widths == pytest.approx([FRAME.dx(30 * errors / worst) for _, errors, _ in s.results])
    assert {f"{errors}  ({accuracy:.1%})" for _, errors, accuracy in s.results} <= played[
        "texts"]["verdict"]


def test_each_beat_ends_on_the_picture_the_matplotlib_video_draws(played, tmp_path):
    original, words = WhyMoeVideo(story()), captions(story())
    for beat in BEATS:
        with Canvas(tmp_path / f"{beat.step}.jpg") as canvas:
            original.draw(canvas, words, beat, 1.0)
        with Image.open(tmp_path / f"{beat.step}.jpg") as img:
            expected = img.convert("L").resize(COMPARED, Image.LANCZOS)
        drawn, expected = (np.asarray(im.filter(ImageFilter.GaussianBlur(BLUR)), dtype=float)
                           for im in (played["frames"][beat.step], expected))
        difference = np.abs(drawn - expected)
        rows, cols = TILES
        tiles = [tile.mean() for band in np.array_split(difference, rows, axis=0)
                 for tile in np.array_split(band, cols, axis=1)]
        assert max(tiles) < MOST_TILE_DIFFERENCE, beat.step


def test_a_measured_text_fills_the_box_matplotlib_lays_it_out_in():
    with Canvas() as canvas:
        ax = canvas.axes([0, 0, 1, 1])
        words = ax.text(0.3, 0.4, "same capacity\nas wide", ha="right", va="center", fontsize=11)
        label = ax.set_ylabel("multiply-adds per token (compute)", fontsize=11)
        renderer = canvas.figure.canvas.get_renderer()
        canvas.figure.draw(renderer)
        boxes = [a.get_window_extent(renderer) for a in (words, label)]
        glyphs = [measured_text(a, renderer) for a in (words, label)]
        own = [to_hex(a.get_color()) for a in (words, label)]
    assert glyphs[0].source == "same capacity\nas wide"
    width = pixel_point(boxes[0].width, 0)[0] - pixel_point(0, 0)[0]
    assert glyphs[0].layout_width == pytest.approx(width)
    assert glyphs[0].anchor[0] == pytest.approx(pixel_point(boxes[0].x1, 0)[0])  # ha="right"
    assert glyphs[0].get_right()[0] < glyphs[0].anchor[0]  # ink stops short of its box
    assert glyphs[0].get_center()[1] == pytest.approx(
        pixel_point(0, boxes[0].get_points()[:, 1].mean())[1], abs=0.02)
    upright = glyphs[1]  # the y label is turned a quarter turn, about its box's centre
    assert upright.height > 5 * upright.width
    assert upright.get_center() == pytest.approx(
        pixel_point(*boxes[1].get_points().mean(axis=0)), abs=0.03)
    colors = [g.lines[0].family_members_with_points()[0].get_fill_color().to_hex().lower()
              for g in glyphs]
    assert colors == own and own[1] == INK_2  # each in its own colour: a y label in INK_2


def test_a_measured_text_keeps_its_weight_and_style_and_refuses_a_turn_it_cannot_draw():
    with Canvas() as canvas:
        ax = canvas.axes([0, 0, 1, 1])
        heavy = ax.text(0.5, 0.5, "router", fontsize=11, fontweight=600, fontstyle="italic")
        slanted = ax.text(0.5, 0.2, "router", fontsize=11, rotation=45)
        renderer = canvas.figure.canvas.get_renderer()
        canvas.figure.draw(renderer)
        drawn = measured_text(heavy, renderer)
        box = heavy.get_window_extent(renderer)
        with pytest.raises(ValueError, match="45 degrees"):
            measured_text(slanted, renderer)
    # as wide as the frame's bold italics: a plain or upright "router" is narrower
    assert drawn.layout_width == pytest.approx(pixel_point(box.width, 0)[0] - pixel_point(0, 0)[0])


def test_the_tradeoff_arrows_draw_over_its_points():
    act = charts.tradeoff(why_story().costs, 0.1)
    arrows, points = act.named["arrows"], act.named["points"]
    assert arrows and all(min(m.z_index for m in arrow.get_family()) >
                          max(p.z_index for p in points) for arrow in arrows)


def test_render_draws_as_many_frames_as_the_matplotlib_video(tmp_path):
    video = WhyMoeManimVideo(story(), fps=2, size=SMALL)
    assert video.name == "why_moe_manim"
    n = video.render(tmp_path / "frames")
    assert n == sum(sum(beat.frames(2)) for beat in BEATS)
    assert len(os.listdir(tmp_path / "frames")) == n
    with Image.open(tmp_path / "frames" / sorted(os.listdir(tmp_path / "frames"))[-1]) as img:
        assert img.size == SMALL


def test_the_port_needs_three_experts_before_it_draws(tmp_path):
    (tmp_path / "0000000.jpg").write_bytes(b"an old frame")
    with pytest.raises(ValueError, match="3 experts"):
        WhyMoeManimVideo(story(n_experts=4), fps=2, size=SMALL).render(tmp_path)
    assert (tmp_path / "0000000.jpg").exists()


def test_the_port_needs_a_scene_for_every_beat_before_it_draws(tmp_path, monkeypatch):
    monkeypatch.delattr(WhyMoeManimVideo, "_verdict")
    (tmp_path / "0000000.jpg").write_bytes(b"an old frame")
    with pytest.raises(ValueError, match="verdict"):
        WhyMoeManimVideo(story(), fps=2, size=SMALL).render(tmp_path)
    assert (tmp_path / "0000000.jpg").exists()  # checked before old frames are deleted
