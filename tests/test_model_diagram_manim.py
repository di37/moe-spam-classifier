"""The model diagram drawn with Manim: the beats, words, numbers and pictures of the original."""

import os
import textwrap

import numpy as np
import pytest
from PIL import Image, ImageFilter

manim = pytest.importorskip("manim")

from moe_spam.viz.canvas import Canvas  # noqa: E402
from moe_spam.viz.manim_kit.glyphs import Glyphs, text  # noqa: E402
from moe_spam.viz.manim_kit.stage import ManimVideo, capture, window  # noqa: E402
from moe_spam.viz.model_diagram.cls_log import CHART_W  # noqa: E402
from moe_spam.viz.model_diagram.cls_log import TITLE as LOG_TITLE  # noqa: E402
from moe_spam.viz.model_diagram.script import (  # noqa: E402
    BEATS,
    SCENE_TITLES,
    captions,
    cls_rows,
    ffn_notes,
    sample,
    savings,
    stack_notes,
    title,
)
from moe_spam.viz.model_diagram.stack import CX, Stack, Y  # noqa: E402
from moe_spam.viz.model_diagram.video import (  # noqa: E402
    BLOCK_PIECES,
    CAPTION_CHARS,
    DOT_R,
    LOG_FADE,
    LOG_STEPS,
    ModelDiagramVideo,
)
from moe_spam.viz.model_diagram.zoom import SAVINGS_CHARS  # noqa: E402
from moe_spam.viz.model_diagram_manim.flow import FlowTimeline  # noqa: E402
from moe_spam.viz.model_diagram_manim.moves import (  # noqa: E402
    ZoomOut,
    match_glyphs,
    retext,
)
from moe_spam.viz.model_diagram_manim.readout import READOUT_BAR  # noqa: E402
from moe_spam.viz.model_diagram_manim.video import ModelDiagramManimVideo  # noqa: E402
from moe_spam.viz.motion import locate_in_steps  # noqa: E402
from moe_spam.viz.style import FOOTER  # noqa: E402
from moe_spam.viz.video import Beat  # noqa: E402
from test_model_diagram import story  # noqa: E402

SMALL = (256, 144)
COMPARED = (640, 360)  # the size the last frame of each beat is compared with matplotlib's at
TILES = (8, 6)  # the frame is compared tile by tile, so a missing or moved part shows
BLUR = 3  # pixels: hides text a pixel or two along (Manim's text is unhinted)
# Mean grey difference (0-255) allowed in any one tile. Calibrated on the tiny model: the worst
# tile of a matching beat is 1.20 (flow, the title's tile), the closest wrong beat 16.1
# (savings for ffn), and blanking one line of text gives 2.24 ("tokens per expert so far"),
# 2.78 (a log row), 3.28 (a box label) up to 6.22 (a heading). Only "16 → 32" (1.13) is too
# small to tell apart this way; the text tests check it.
MOST_TILE_DIFFERENCE = 1.6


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


def tiles(drawn, expected):
    """The mean grey difference of each tile of two blurred greyscale frames."""
    drawn, expected = (np.asarray(im.filter(ImageFilter.GaussianBlur(BLUR)), dtype=float)
                       for im in (drawn, expected))
    difference = np.abs(drawn - expected)
    rows, cols = TILES
    return [tile.mean() for band in np.array_split(difference, rows, axis=0)
            for tile in np.array_split(band, cols, axis=1)]


def matplotlib_frame(inputs, beat, folder):
    """The matplotlib video's last frame of ``beat``, greyscale at ``COMPARED``."""
    original, words = ModelDiagramVideo(*inputs), captions(*inputs[:2])
    with Canvas(folder / f"{beat.step}.jpg") as canvas:
        original.draw(canvas, words, beat, 1.0)
    with Image.open(folder / f"{beat.step}.jpg") as img:
        return img.convert("L").resize(COMPARED, Image.LANCZOS)


@pytest.fixture(scope="module")
def played():
    """The video played once: what each beat ends on, and the texts on every frame."""
    inputs = story()
    video = ModelDiagramManimVideo(*inputs, fps=2, size=COMPARED)
    ends = {"texts": {}, "strays": {}, "frames": {}}
    frames = []  # (beat, texts on screen) at every animated frame
    beat_of = iter(BEATS)
    current = [next(beat_of), 0]

    def frame(scene):
        beat, count = current
        if count == beat.frames(2)[0]:
            current[:] = [next(beat_of), 0]
        current[1] += 1
        frames.append((current[0].step, on_screen(scene)))

    def done(beat, scene):
        ends["texts"][beat.step] = on_screen(scene)
        ends["strays"][beat.step] = strays(video, scene)
        ends["frames"][beat.step] = capture(scene).convert("L")

    video.run(frame=frame, beat_done=done)
    return video, ends, frames, inputs


def test_the_video_plays_the_beats_of_the_matplotlib_video(played):
    _, ends, _, _ = played
    assert list(ends["texts"]) == [beat.step for beat in BEATS]


def test_every_beat_shows_its_title_and_caption_and_the_footer_and_no_others(played):
    _, ends, _, (facts, trace, _) = played
    words = captions(facts, trace)
    for scene, texts in ends["texts"].items():
        assert {title(facts), FOOTER, SCENE_TITLES[scene]} <= texts
        assert "\n".join(textwrap.wrap(words[scene], CAPTION_CHARS)) in texts
        others = [s for s in SCENE_TITLES if s != scene]
        assert not {SCENE_TITLES[s] for s in others} & texts, scene
        assert not {words[s] for s in others} & texts, scene


def test_no_beat_leaves_a_shape_behind(played):
    _, ends, _, _ = played
    assert {beat: len(shapes) for beat, shapes in ends["strays"].items()} == dict.fromkeys(
        ends["strays"], 0)


def test_the_stack_writes_every_note_with_the_models_own_numbers(played):
    _, ends, _, (facts, trace, _) = played
    texts = ends["texts"]["stack"]
    assert set(stack_notes(facts).values()) <= texts
    assert sample(trace.text) in texts and "p(spam)" in texts
    assert f"{facts.n_layers}×" in texts


def test_the_flow_logs_every_step_of_cls_and_the_next_beat_takes_it_away(played):
    _, ends, _, (_, trace, _) = played
    rows = cls_rows(trace)
    verdict = "spam" if trace.p_spam > 0.5 else "ham"
    result = f"p(spam) = {trace.p_spam:.3f}: {verdict}"  # the classifier row's text, too
    for row in rows:
        assert {row.title, row.text} <= ends["texts"]["flow"]
        assert row.text == result or row.text not in ends["texts"]["moe"]
    assert LOG_TITLE in ends["texts"]["flow"] and LOG_TITLE not in ends["texts"]["moe"]
    for beat in ("flow", "moe", "ffn", "savings"):
        assert result in ends["texts"][beat]  # the stack's output says it from the flow on
    assert "p(spam)" not in ends["texts"]["moe"]


def test_each_log_row_appears_on_the_frame_matplotlib_first_shows_it(played):
    _, _, frames, (_, trace, _) = played
    flow = [texts for beat, texts in frames if beat == "flow"]
    steps = len(Stack.path()) - 1
    names = [name for *_, name in Stack.path()]
    for row in cls_rows(trace):
        piece, n = LOG_STEPS[row.key]
        reach = [k for k, name in enumerate(names) if name == piece][n - 1]
        times = [(i + 1) / len(flow) for i in range(len(flow))]
        expected = next(i for i, t in enumerate(times) if t * steps > reach - LOG_FADE)
        drawn = next(i for i, texts in enumerate(flow) if row.text in texts)
        assert abs(drawn - expected) <= 1, row.key


def test_the_log_heading_comes_in_no_later_than_its_first_row(played):
    _, _, frames, (_, trace, _) = played
    flow = [texts for beat, texts in frames if beat == "flow"]
    first_row = next(i for i, texts in enumerate(flow) if cls_rows(trace)[0].text in texts)
    assert next(i for i, texts in enumerate(flow) if LOG_TITLE in texts) <= first_row


def test_the_log_bars_are_as_long_as_the_router_probabilities(played):
    video, _, _, (_, trace, _) = played
    for key, probs in (("moe1", trace.cls_probs[0]), ("moe2", trace.cls_probs[1])):
        widths = np.array([bar.width for bar in video.log.bars[key]])
        assert widths == pytest.approx(video.frame.dx(20.0) * probs, rel=1e-6)
    gauge = video.log.gauge
    assert gauge.width == pytest.approx(video.frame.dx((CHART_W - 8.0) * trace.p_spam), rel=1e-6)


def test_the_cls_token_ends_the_flow_at_the_output_and_hidden(played):
    video, _, _, _ = played
    dot = video.token.dot
    assert dot.get_center() == pytest.approx(video.frame.point(CX, Y["p"]), abs=1e-6)
    assert dot.get_fill_opacity() == 0


def test_the_moe_beat_counts_every_token_the_router_sent(played):
    _, ends, frames, (_, trace, probs) = played
    texts, n = ends["texts"]["moe"], len(trace.words)
    assert f"tokens per expert so far ({n})" in texts
    assert (f"Every one of the {n} tokens went to\nexactly one expert, chosen by the router."
            in texts)
    counts = np.bincount(trace.experts[0], minlength=3)
    assert {str(c) for c in counts if c} <= texts
    moe = set().union(*(t for beat, t in frames if beat == "moe"))
    for word in trace.words:  # every token is named as it goes through
        assert f"token “{word}”" in moe and f"“{word}”" in moe
    assert {f"{p:.2f}" for row in probs for p in row} <= moe


def test_each_tokens_readout_bars_are_its_own_router_probabilities(played):
    video, _, _, (_, _, probs) = played
    for slot, row in zip(video.readout.slots, probs, strict=True):
        widths = np.array([bar.width for bar in slot.bars])
        assert widths == pytest.approx(video.frame.dx(READOUT_BAR) * row, rel=1e-6)


def test_the_expert_and_savings_beats_write_the_real_sizes(played):
    _, ends, _, (facts, _, _) = played
    assert set(ffn_notes(facts).values()) <= ends["texts"]["ffn"]
    heading, bullets = savings(facts)
    texts = ends["texts"]["savings"]
    assert heading in texts
    assert {"\n".join(textwrap.wrap(b, SAVINGS_CHARS)) for b in bullets} <= texts


def test_each_beat_ends_on_the_picture_the_matplotlib_video_draws(played, tmp_path):
    _, ends, _, inputs = played
    for beat in BEATS:
        expected = matplotlib_frame(inputs, beat, tmp_path)
        assert max(tiles(ends["frames"][beat.step], expected)) < MOST_TILE_DIFFERENCE, beat.step


def test_a_wrong_beat_is_told_apart_from_the_right_one(played, tmp_path):
    _, ends, _, inputs = played
    expected = matplotlib_frame(inputs, BEATS[4], tmp_path)
    assert max(tiles(ends["frames"]["ffn"], expected)) > MOST_TILE_DIFFERENCE


def test_the_flow_lights_what_matplotlib_lights_at_every_moment():
    timeline = FlowTimeline()
    path = Stack.path()
    names = [name for *_, name in path]
    last_loop = max(k for k, name in enumerate(names) if name == "block")
    for t in np.linspace(0.01, 1, 97):
        x, y, heading = locate_in_steps(path, t)
        near = Stack.box_at(x, y, margin=DOT_R)
        piece = near or heading
        layer = (1 + (t * (len(path) - 1) >= last_loop)
                 if piece in (*BLOCK_PIECES, "block") else None)
        state = timeline.state(t)
        assert (state.piece, state.near, state.layer) == (piece, near, layer), t


def test_the_token_is_hidden_inside_boxes_and_shown_on_the_way_round():
    timeline = FlowTimeline()
    names = [name for *_, name in Stack.path()]
    steps = len(names) - 1
    inside = names.index("attn") / steps  # the token resting in the attention box
    assert timeline.token(inside).dot == 0 and timeline.token(inside).tag == 1
    loop = 10.5 / steps  # half way down the loop back
    assert timeline.token(loop).dot == 1 and timeline.token(loop).tag == 0
    assert timeline.token(1.0).dot == 0 and timeline.token(1.0).label == 0


class Swap(ManimVideo):
    """One beat: one text turns into another."""

    name = "swap"

    def __init__(self, old, new, **kwargs):
        super().__init__(**kwargs)
        self.old, self.new = old, new

    def timeline(self, scene):
        scene.add(self.old)
        yield Beat("swap", 1.0, 0.0), retext(self.old, self.new, 0.0, 1.0)


def test_retext_keeps_the_glyphs_that_stay_and_fades_the_ones_that_change():
    old, new = text("so far (3)", 12), text("so far (4)", 12)
    video, seen = Swap(old, new, fps=4, size=(64, 36)), []
    video.run(frame=lambda scene: seen.append(on_screen(scene)))
    assert seen[0] == {"so far (3)", "so far (4)"} and seen[-1] == {"so far (4)"}
    same, moved, gone, came = match_glyphs(old, new)
    assert len(same) == len("sofar(") + 1 and not moved  # the closing bracket stays too
    assert len(gone) == len(came) == 1


def test_retext_slides_the_glyphs_of_a_label_that_grows_to_their_new_place():
    old = text("p(spam)", 11, ha="center")
    new = text("p(spam) = 0.595: spam", 11, ha="center")
    video, firsts = Swap(old, new, fps=4, size=(64, 36)), []
    video.run(frame=lambda scene: firsts.append(new.lines[0][0].get_center()[0]))
    assert firsts[0] > firsts[-1]  # the "p" moves left as the rest comes in
    assert firsts[-1] == pytest.approx(text("p(spam) = 0.595: spam", 11, ha="center")
                                       .lines[0][0].get_center()[0])


class Zoom(ManimVideo):
    """One beat: a square zooms out of a small box on the left."""

    name = "zoom"

    def timeline(self, scene):
        self.square = manim.Square(side_length=2).set_fill("#000000", 1)
        yield Beat("zoom", 1.0, 0.0), [window(ZoomOut(self.square, (-3, 0, 0), 0.5), 0, 1)]


def test_a_zoom_grows_its_shapes_out_of_the_box_into_their_place():
    video, seen = Zoom(fps=4, size=(64, 36)), []
    video.run(frame=lambda scene: seen.append((video.square.get_center()[0], video.square.width,
                                               video.square.get_fill_opacity())))
    x, width, opacity = seen[0]
    assert -3 < x < -1 and 0.5 < width < 1.5 and opacity < 1
    assert seen[-1] == pytest.approx((0, 2, 1))


def test_render_draws_as_many_frames_as_the_matplotlib_video(tmp_path):
    video = ModelDiagramManimVideo(*story(), fps=2, size=SMALL)
    n = video.render(tmp_path / "frames")
    assert n == sum(sum(beat.frames(2)) for beat in BEATS)
    assert len(os.listdir(tmp_path / "frames")) == n


def test_the_video_needs_two_layers_of_three_experts(tmp_path):
    with pytest.raises(ValueError, match="3 experts"):
        ModelDiagramManimVideo(*story(n_experts=2), fps=2, size=SMALL).render(tmp_path)


def test_the_video_needs_a_scene_for_every_beat_before_it_draws(tmp_path, monkeypatch):
    monkeypatch.delattr(ModelDiagramManimVideo, "_savings")
    (tmp_path / "0000000.jpg").write_bytes(b"an old frame")
    with pytest.raises(ValueError, match="savings"):
        ModelDiagramManimVideo(*story(), fps=2, size=SMALL).render(tmp_path)
    assert (tmp_path / "0000000.jpg").exists()  # checked before old frames are deleted
