"""The Manim pilot of the how-it-works video: same beats, words and numbers as the original."""

import os
import sys
import textwrap

import numpy as np
import pytest
from PIL import Image, ImageFilter

manim = pytest.importorskip("manim")

from moe_spam.cli.main import main, run  # noqa: E402
from moe_spam.errors import MoeSpamError  # noqa: E402
from moe_spam.viz.canvas import Canvas  # noqa: E402
from moe_spam.viz.how_it_works.flowchart import WIDTH as FLOW_WIDTH  # noqa: E402
from moe_spam.viz.how_it_works.flowchart import Flowchart  # noqa: E402
from moe_spam.viz.how_it_works.router_panels import BAR_LENGTH  # noqa: E402
from moe_spam.viz.how_it_works.script import (  # noqa: E402
    BEATS,
    SCENE_TITLES,
    captions,
    equation_values,
    legend,
)
from moe_spam.viz.how_it_works.video import (  # noqa: E402
    CAPTION_CHARS,
    FLOW_RECT,
    ROUTING_SCENES,
    TITLE,
    HowItWorksVideo,
)
from moe_spam.viz.how_it_works_manim.diagram import Diagram, DiagramState  # noqa: E402
from moe_spam.viz.how_it_works_manim.video import HowItWorksManimVideo  # noqa: E402
from moe_spam.viz.manim_kit.glyphs import Glyphs  # noqa: E402
from moe_spam.viz.manim_kit.layout import FRAME_WIDTH, Panel  # noqa: E402
from moe_spam.viz.manim_kit.stage import capture  # noqa: E402
from moe_spam.viz.panels import cell_grey  # noqa: E402
from moe_spam.viz.style import FOOTER  # noqa: E402
from test_how_it_works import story  # noqa: E402

SMALL = (256, 144)
COMPARED = (640, 360)  # the size the last frame of each scene is compared with matplotlib's at
TILES = (8, 6)  # the frame is compared tile by tile, so a missing or moved part shows
BLUR = 3  # pixels: hides text a pixel or two along (plain text is unhinted in the pilot)
# Mean grey difference (0-255) allowed in any one tile. Calibrated on the tiny model: matching
# scenes stay under 1.4; blanking any one of the 246 lines of text puts 133 of them over 1.8
# (the rest, short labels, are left to the text tests); another scene gives 14.9 or more.
MOST_TILE_DIFFERENCE = 1.8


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
    """The pilot played once; ``(video, texts, strays, last frames, inputs)`` by scene."""
    trace, step, balance, n = story()
    video = HowItWorksManimVideo(trace, step, balance, n, fps=2, size=COMPARED)
    texts, stray, frames = {}, {}, {}

    def done(beat, scene):
        texts[beat.step] = on_screen(scene)
        stray[beat.step] = strays(video, scene)
        frames[beat.step] = capture(scene).convert("L")

    video.run(beat_done=done)
    return video, texts, stray, frames, (trace, step, balance, n)


def test_the_pilot_plays_the_beats_of_the_matplotlib_video(played):
    _, seen, _, _, _ = played
    assert list(seen) == [beat.step for beat in BEATS]


def test_every_scene_shows_its_title_and_caption_and_the_footer(played):
    _, seen, _, _, (trace, step, balance, n) = played
    words = captions(trace, step, balance, n)
    for scene, texts in seen.items():
        assert {TITLE, FOOTER, SCENE_TITLES[scene]} <= texts
        assert "\n".join(textwrap.wrap(words[scene], CAPTION_CHARS)) in texts
        others = {s for s in SCENE_TITLES if s != scene}
        assert not {SCENE_TITLES[s] for s in others} & texts  # only this scene's title


def test_no_scene_leaves_a_shape_behind(played):
    _, _, stray, _, _ = played
    assert {scene: len(shapes) for scene, shapes in stray.items()} == dict.fromkeys(stray, 0)


def test_the_build_scene_explains_every_piece_and_the_flow_scene_takes_it_away(played):
    _, seen, _, _, (trace, step, _, _) = played
    for name, what in legend(trace, step):
        assert {name, what} <= seen["build"]
        assert what not in seen["flow"]


def test_each_routing_scene_writes_its_equations_with_their_real_numbers(played):
    _, seen, _, _, (_, step, balance, _) = played
    for scene, (equations, _, _) in ROUTING_SCENES.items():
        assert set(equations) <= seen[scene]
        assert set(equation_values(scene, step, balance)) <= seen[scene]


def test_each_scene_ends_on_the_picture_the_matplotlib_video_draws(played, tmp_path):
    video, _, _, frames, inputs = played
    original, words = HowItWorksVideo(*inputs), captions(*inputs)
    for beat in BEATS:
        with Canvas(tmp_path / f"{beat.step}.jpg") as canvas:
            original.draw(canvas, words, beat, 1.0)
        with Image.open(tmp_path / f"{beat.step}.jpg") as img:
            expected = img.convert("L").resize(COMPARED, Image.LANCZOS)
        drawn, expected = (np.asarray(im.filter(ImageFilter.GaussianBlur(BLUR)), dtype=float)
                           for im in (frames[beat.step], expected))
        difference = np.abs(drawn - expected)
        rows, cols = TILES
        tiles = [tile.mean() for band in np.array_split(difference, rows, axis=0)
                 for tile in np.array_split(band, cols, axis=1)]
        assert max(tiles) < MOST_TILE_DIFFERENCE, beat.step


def test_the_cls_token_ends_the_flow_scene_at_the_classifier(played):
    video, _, _, _, (trace, _, _, _) = played
    x, y, _ = Flowchart.path(tuple(layer[0] for layer in trace.experts))[-1]
    assert video.pulse[0].get_center() == pytest.approx(video.flow.point(x, y), abs=1e-6)


def test_the_flow_panel_spans_the_width_of_the_matplotlib_one(played):
    video = played[0]
    assert video.flow.dx(FLOW_WIDTH) == pytest.approx(FLOW_RECT[2] * FRAME_WIDTH)


def test_the_probability_bars_are_as_long_as_the_probabilities(played):
    video, _, _, _, (_, step, _, _) = played
    widths = np.array([bar.width for bar in video.bars])
    assert widths == pytest.approx(video.detail.dx(BAR_LENGTH) * step.probs, rel=1e-6)


def test_the_scaled_output_is_the_experts_output_times_p_i(played):
    video, _, _, _, (_, step, _, _) = played
    out_max = np.abs(step.ffn_out).max()
    greys = [cell.get_fill_color().to_rgb()[0] for cell in video.scaled]
    assert greys == pytest.approx([cell_grey(v, out_max) for v in step.y], abs=1 / 255)


def test_a_diagram_look_stays_as_built_after_it_is_shown():
    diagram = Diagram(Panel(FLOW_RECT, (0, FLOW_WIDTH), (0, 19.4)))
    dashed, solid = DiagramState(lit=("experts",), chosen=0), DiagramState(lit=("experts",),
                                                                           chosen=2)
    sizes = [len(diagram.look("experts", state).get_family()) for state in (dashed, solid)]
    diagram.appear("experts", dashed)
    diagram.show(solid)
    diagram.show(dashed)
    assert [len(diagram.look("experts", s).get_family()) for s in (dashed, solid)] == sizes


def test_render_draws_as_many_frames_as_the_matplotlib_video(tmp_path):
    video = HowItWorksManimVideo(*story(), fps=2, size=SMALL)
    n = video.render(tmp_path / "frames")
    assert n == sum(sum(beat.frames(2)) for beat in BEATS)
    assert len(os.listdir(tmp_path / "frames")) == n


def test_the_pilot_needs_two_layers_of_three_experts(tmp_path):
    with pytest.raises(ValueError, match="3 experts"):
        HowItWorksManimVideo(*story(n_experts=2), fps=2, size=SMALL).render(tmp_path)


def test_the_pilot_needs_a_scene_for_every_beat_before_it_draws(tmp_path, monkeypatch):
    monkeypatch.setattr(HowItWorksManimVideo, "_balance", None, raising=False)
    monkeypatch.delattr(HowItWorksManimVideo, "_balance")
    (tmp_path / "0000000.jpg").write_bytes(b"an old frame")
    with pytest.raises(ValueError, match="balance"):
        HowItWorksManimVideo(*story(), fps=2, size=SMALL).render(tmp_path)
    assert (tmp_path / "0000000.jpg").exists()  # checked before old frames are deleted


def test_the_command_says_how_to_get_manim_when_it_is_missing(tiny_project, monkeypatch):
    main(["train", "--steps", "2", "--no-video"])
    monkeypatch.setitem(sys.modules, "manim", None)
    with pytest.raises(MoeSpamError, match=r"pip install -e \"\.\[manim\]\""):
        run(["how-it-works-manim", "checkpoints/moe_steps2.pt", "--no-video"])


def test_the_command_draws_the_pilot_from_a_checkpoint(tiny_project, capsys):
    main(["train", "--steps", "2", "--no-video"])
    main(["how-it-works-manim", "checkpoints/moe_steps2.pt", "--fps", "1", "--no-video"])
    assert "token: " in capsys.readouterr().out
    assert len(os.listdir("frames/how_it_works_manim")) == sum(sum(b.frames(1)) for b in BEATS)
