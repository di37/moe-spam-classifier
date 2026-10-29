"""The Manim toolkit: matplotlib's text as shapes, the canvas layout, and the frame loop."""

import inspect
import os
import random
import textwrap

import numpy as np
import pytest

manim = pytest.importorskip("manim")

from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from moe_spam.viz.canvas import FOOTER_BAND, Canvas  # noqa: E402
from moe_spam.viz.manim_kit.glyphs import text, wrapped  # noqa: E402
from moe_spam.viz.manim_kit.layout import (  # noqa: E402
    FRAME_HEIGHT,
    FRAME_WIDTH,
    Panel,
    figure_point,
    footer,
    layout_point,
    stroke_width,
)
from moe_spam.viz.manim_kit.marks import arrow, cells, polyline  # noqa: E402
from moe_spam.viz.manim_kit.stage import FadeAway, ManimVideo, window  # noqa: E402
from moe_spam.viz.panels import cell_grey  # noqa: E402
from moe_spam.viz.style import (  # noqa: E402
    DPI,
    FIGURE_PX,
    FOOTER,
    INK,
    MATH_FONT,
    SOURCE_NOTE,
    SURFACE,
)
from moe_spam.viz.video import Beat  # noqa: E402

CAPTION = ("The diagram from the README, drawn in the order a message goes through it: text, "
           "tokens, vectors, two encoder blocks, and a classifier that reads one token.")


def matplotlib_box(string, size, *, linespacing=None, **style):
    """The layout box a frame gives ``string`` anchored at (0, 0), in inches: x0, y0, x1, y1."""
    figure = Figure(dpi=DPI)
    FigureCanvasAgg(figure)
    spacing = {} if linespacing is None else {"linespacing": linespacing}
    artist = figure.text(0, 0, string, fontsize=size, math_fontfamily=MATH_FONT, **spacing,
                         **style)
    box = artist.get_window_extent(figure.canvas.get_renderer())
    return np.array([box.x0, box.y0, box.x1, box.y1]) / DPI


def kit_box(glyphs):
    """``glyphs``' layout box around its anchor."""
    return np.array(glyphs.box) - np.tile(glyphs.anchor[:2], 2)


@pytest.mark.parametrize("string, weight", [
    ("How Tiny BERT + Mixture of Experts works", "bold"),
    (r"$p = \mathrm{softmax}(W_{\mathrm{router}}\,x)$", "normal"),
    ("In layer 1 its router picks expert 3 ($p=0.39$), costing £1000.", "normal"),
])
def test_text_is_as_wide_as_matplotlib_draws_it(string, weight):
    glyphs = text(string, 16, weight=weight)
    x0, _, x1, _ = matplotlib_box(string, 16, weight=weight)
    assert glyphs.layout_width == pytest.approx(x1 - x0)
    assert glyphs.width == pytest.approx(glyphs.layout_width, rel=0.03)  # ink within the box


@pytest.mark.parametrize("size, weight", [(12, "normal"), (16, "bold")])
def test_a_line_is_as_wide_on_screen_as_its_hinted_line_on_a_frame(size, weight):
    # the frames' text is hinted at 160 dpi, which makes a caption 1.5-3% wider
    glyphs = text(CAPTION[:90], size, weight=weight)
    assert glyphs.width == pytest.approx(glyphs.layout_width, rel=0.005)


def test_dollar_signs_in_plain_text_print_as_matplotlib_prints_them():
    glyphs = text(r"won \$5, or $ 3", 12)  # one escaped, one bare: not math
    x0, _, x1, _ = matplotlib_box(r"won \$5, or $ 3", 12)
    assert glyphs.layout_width == pytest.approx(x1 - x0)
    assert len(glyphs.lines[0]) == len("won$5,or$3")  # one shape per printed character


@pytest.mark.parametrize("string, style", [
    ("router", {}),
    ("router", {"ha": "center", "va": "center"}),
    ("expert 1\nexpert 2", {"ha": "center", "va": "center", "linespacing": 1.15}),
    ("one\ntwo\nthree", {"ha": "right", "va": "top", "linespacing": 1.4}),
    ("one\ntwo", {"va": "bottom"}),
    ("one\ntwo", {"va": "baseline"}),  # anchored on the last line, as matplotlib anchors it
    (r"$x_i$ and more", {"va": "center_baseline"}),
    ("free entry, txt now", {"style": "italic", "va": "center"}),
    ("tokens", {"weight": "bold", "va": "top"}),
])
def test_a_block_sits_in_the_box_matplotlib_lays_it_out_in(string, style):
    glyphs = text(string, 12, at=(2.0, 1.0, 0), **style)
    assert glyphs.anchor == pytest.approx((2.0, 1.0, 0))
    assert kit_box(glyphs) == pytest.approx(matplotlib_box(string, 12, **style))


@pytest.mark.parametrize("linespacing", [None, 1.15, 1.5])
def test_lines_are_spaced_as_matplotlib_spaces_them(linespacing):
    two, three = (matplotlib_box("\n".join(["Ag"] * n), 12, linespacing=linespacing)
                  for n in (2, 3))
    pitch = (three[3] - three[1]) - (two[3] - two[1])  # a third line makes the box this taller
    glyphs = text("Ag\nAg\nAg", 12, linespacing=linespacing)
    assert np.diff(glyphs.baselines) == pytest.approx([-pitch, -pitch])


def test_an_empty_line_takes_its_place_and_draws_nothing():
    glyphs = text("one\n\nthree", 12, va="top")
    assert [len(line) for line in glyphs.lines] == [3, 0, 5]
    assert kit_box(glyphs) == pytest.approx(matplotlib_box("one\n\nthree", 12, va="top"))


def test_a_fraction_bar_is_drawn_as_wide_as_its_numbers():
    glyphs = text(r"$\frac{12}{34}$", 12)
    *digits, bar = glyphs.lines[0]
    assert len(digits) == 4
    assert bar.width == pytest.approx(glyphs.layout_width, rel=0.25)
    assert bar.get_left()[0] <= min(d.get_left()[0] for d in digits)


def test_cubic_outlines_keep_their_curves():
    # the project's TrueType fonts draw quadratic curves; a CFF (OpenType) font draws cubic ones
    from matplotlib.path import Path

    from moe_spam.viz.manim_kit.glyphs import _cubic_points

    points = _cubic_points([(0, 0), (1, 2), (2, 2), (3, 0), (0, 0)],
                           [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY])
    assert len(points) == 8  # the curve, then the line that closes it: four points each
    assert points[1] == pytest.approx((1, 2, 0)) and points[3] == pytest.approx((3, 0, 0))
    assert points[-1] == pytest.approx((0, 0, 0))


def test_a_block_anchored_at_its_baseline_stands_on_its_last_line():
    glyphs = text("AH\nAH", 12, at=(0.0, 1.0, 0))
    assert glyphs.baselines[-1] == pytest.approx(1.0)
    assert glyphs.lines[-1].get_bottom()[1] == pytest.approx(1.0, abs=0.002)  # flat letters


def test_text_is_filled_in_its_colour_and_outlined_in_it_only_when_written():
    glyphs = text("ink", 12, color=INK)
    for glyph in glyphs.family_members_with_points():
        assert glyph.get_fill_color().to_hex().lower() == INK
        assert glyph.get_fill_opacity() == 1 and glyph.get_stroke_width() == 0
        assert glyph.get_stroke_color().to_hex().lower() == INK  # what Write draws first


def test_text_remembers_what_it_says():
    assert text("router", 10).source == "router"


def test_wrapped_text_has_matplotlibs_lines_and_line_spacing():
    block = wrapped(CAPTION, 60, 12, va="top")
    assert [line.source for line in block.lines] == textwrap.wrap(CAPTION, 60)
    assert kit_box(block) == pytest.approx(
        matplotlib_box("\n".join(textwrap.wrap(CAPTION, 60)), 12, va="top"))


def test_the_frame_is_the_canvas_16_by_9_inches():
    assert (FIGURE_PX[0] / DPI, FIGURE_PX[1] / DPI) == (FRAME_WIDTH, FRAME_HEIGHT)


def test_layout_points_land_where_the_canvas_puts_them():
    assert layout_point(0.2, 0.0) == pytest.approx(figure_point(0.2, FOOTER_BAND))
    assert layout_point(1, 1) == pytest.approx((FRAME_WIDTH / 2, FRAME_HEIGHT / 2, 0))
    assert figure_point(0, 0) == pytest.approx((-FRAME_WIDTH / 2, -FRAME_HEIGHT / 2, 0))


def test_a_panel_maps_its_data_box_onto_the_canvas_axes():
    rect = [0.1, 0.2, 0.5, 0.4]
    panel = Panel(rect, (0, 100), (0, 25))
    with Canvas() as canvas:
        left, bottom, width, height = canvas.axes(rect).get_position().bounds
    assert panel.point(0, 0) == pytest.approx(figure_point(left, bottom))
    assert panel.point(100, 25) == pytest.approx(figure_point(left + width, bottom + height))
    assert panel.dx(100) == pytest.approx(width * FRAME_WIDTH)
    assert panel.dy(25) == pytest.approx(height * FRAME_HEIGHT)


def test_stroke_widths_are_matplotlib_points():
    default = inspect.signature(manim.Camera.__init__).parameters["cairo_line_width_multiple"]
    assert stroke_width(1.5) * default.default == pytest.approx(1.5 / 72)


def test_the_footer_sits_in_its_strip_below_every_layout():
    credits = footer()
    assert {line.source for line in credits} == {FOOTER, SOURCE_NOTE}
    assert credits.get_top()[1] < figure_point(0, FOOTER_BAND)[1]


def test_cells_are_shaded_like_the_matplotlib_strips():
    values = np.array([0.0, -0.5, 1.0, 2.0])
    strip = cells(Panel([0, 0, 1, 1], (0, 10), (0, 10)), 0, 0, values, 1, 1, 4, 1.0)
    greys = [cell.get_fill_color().to_rgb()[0] for cell in strip]
    assert greys == pytest.approx([cell_grey(v, 1.0) for v in values], abs=1 / 255)


def test_an_arrow_stops_short_of_both_ends_like_matplotlibs():
    panel = Panel([0, 0, 1, 1], (0, FRAME_WIDTH * 72), (0, FRAME_HEIGHT * 72))  # 1 unit = 1 pt
    shaft, head = arrow(panel, [(0, 100), (200, 100)], head=10)
    start, end = panel.point(0, 100), panel.point(200, 100)
    assert shaft.get_start() == pytest.approx(start + [2 / 72, 0, 0])  # matplotlib's 2-pt shrink
    assert head.get_right()[0] == pytest.approx(end[0] - 2 / 72)
    assert head.width == pytest.approx(0.4 * 10 / 72)  # the "-|>" head is 0.4 × its size long


class Tiny(ManimVideo):
    """Three beats: a dot fades in, moves right, then stays."""

    name = "tiny"
    BEATS = (Beat("in", 0.5, 0.5), Beat("move", 1.0, 0.0), Beat("still", 0.25, 0.25))

    def timeline(self, scene):
        dot = manim.Dot(color=INK)
        yield self.BEATS[0], [manim.FadeIn(dot)]
        yield self.BEATS[1], [window(dot.animate.shift(manim.RIGHT), 0.5, 1.0)]
        yield self.BEATS[2], []


def test_render_writes_as_many_frames_as_the_beats_take_and_nothing_else(tmp_path,
                                                                          monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = Tiny(fps=4, size=(320, 180))
    n = video.render(tmp_path / "frames")
    assert n == sum(sum(beat.frames(4)) for beat in Tiny.BEATS) == 10
    names = sorted(os.listdir(tmp_path / "frames"))
    assert names == [f"{k:07d}.jpg" for k in range(n)]
    with Image.open(tmp_path / "frames" / names[0]) as img:
        assert img.size == (320, 180)
    assert os.listdir(tmp_path) == ["frames"]  # Manim's own media folders stay out of the project


def test_each_beat_ends_on_its_final_state_and_a_window_waits_for_its_start():
    xs, ends = [], []
    video = Tiny(fps=4, size=(32, 18))
    video.run(frame=lambda scene: xs.append(scene.mobjects[0].get_center()[0]),
              beat_done=lambda beat, scene: ends.append(scene.mobjects[0].get_center()[0]))
    assert ends == pytest.approx([0, 1, 1])
    assert xs[2:6] == pytest.approx([0, 0, 0.5, 1])  # nothing until half way, then eased


class Late(ManimVideo):
    """One beat: a square fades in, and a copy is moved in, both in the second half."""

    name = "late"

    def timeline(self, scene):
        self.square, self.copy = manim.Square(), manim.Square()
        yield Beat("late", 1.0, 0.0), [
            window(manim.FadeIn(self.square), 0.5, 1.0),
            window(self.copy.animate.shift(manim.UP), 0.5, 1.0, adding=[self.copy])]


def test_a_window_puts_nothing_on_screen_before_it_starts():
    video, seen = Late(fps=4, size=(32, 18)), []
    video.run(frame=lambda scene: seen.append((video.square in scene.mobjects,
                                               video.copy in scene.mobjects)))
    assert seen == [(False, False), (True, True), (True, True), (True, True)]


class Away(ManimVideo):
    """One beat: one of two shapes, put on screen in one group, fades away."""

    name = "away"

    def timeline(self, scene):
        self.gone, self.kept = manim.Square(), manim.Circle()
        scene.add(manim.VGroup(self.gone, self.kept))
        yield Beat("away", 0.5, 0.0), [window(FadeAway(manim.VGroup(self.gone)), 0, 1)]


def test_fading_away_takes_shapes_off_screen_from_inside_their_group():
    video, left = Away(fps=4, size=(32, 18)), []
    video.run(beat_done=lambda beat, scene: left.extend(scene.get_mobject_family_members()))
    assert video.kept in left and video.gone not in left


def test_frames_show_the_scene_on_the_surface_colour(tmp_path):
    Tiny(fps=4, size=(320, 180)).render(tmp_path)
    with Image.open(tmp_path / "0000007.jpg") as img:  # the move's last frame: one unit right
        rgb = np.asarray(img.convert("RGB"), dtype=int)
    surface = np.array([int(SURFACE[k:k + 2], 16) for k in (1, 3, 5)])
    assert np.abs(rgb[2, 2] - surface).max() <= 3
    dot_x, dot_y = round((1 + FRAME_WIDTH / 2) / FRAME_WIDTH * 320), 90
    assert rgb[dot_y, dot_x].max() < 60  # ink where the dot is


def test_playing_leaves_the_random_generators_and_no_empty_groups():
    random.seed(7)
    np.random.seed(7)
    before, empties = (random.random(), np.random.random()), []
    random.seed(7)
    np.random.seed(7)
    Tiny(fps=4, size=(32, 18)).run(beat_done=lambda beat, scene: empties.extend(
        m for m in scene.mobjects if not m.submobjects and not m.has_points()))
    assert (random.random(), np.random.random()) == before
    assert empties == []


def test_the_manim_methods_the_stage_drives_are_there():
    # The stage plays beats with Manim's own Scene methods; they are not its documented API.
    major, minor = (int(part) for part in manim.__version__.split(".")[:2])
    assert (major, minor) == (0, 22)  # pyproject pins manim>=0.22,<0.23
    for name in ("compile_animation_data", "begin_animations", "update_to_time", "replace",
                 "remove"):
        assert callable(getattr(manim.Scene, name, None)), name
    scene = manim.Scene()
    assert hasattr(scene, "animations")
    renderer = scene.renderer
    assert callable(renderer.update_frame) and callable(renderer.get_frame)
    assert "group" in inspect.signature(manim.AnimationGroup.__init__).parameters


def test_a_dashed_line_has_matplotlibs_dash_lengths():
    panel = Panel([0, 0, 1, 1], (0, FRAME_WIDTH * 72), (0, FRAME_HEIGHT * 72))  # 1 unit = 1 pt
    line = polyline(panel, [0, 700], [100, 100], INK, 1.5, dashes=(4, 3))
    first = line[0]
    assert first.width == pytest.approx(4 * 1.5 / 72, rel=0.1)  # 4 on per point of width
    assert len(line) == pytest.approx(700 / 72 / (7 * 1.5 / 72), abs=1)


def test_rendering_twice_gives_the_same_frames(tmp_path):
    first = Tiny(fps=4, size=(64, 36))
    first.render(tmp_path / "a")
    Tiny(fps=4, size=(64, 36)).render(tmp_path / "b")
    for name in os.listdir(tmp_path / "a"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
