"""The Manim architecture video: the same beats, words and numbers as the matplotlib one."""

import os
import textwrap

import numpy as np
import pytest
from PIL import Image, ImageFilter

manim = pytest.importorskip("manim")

from moe_spam.data.vocab import Vocab  # noqa: E402
from moe_spam.viz.architecture.layout import FONT  # noqa: E402
from moe_spam.viz.architecture.scenes import VECTOR_CELLS  # noqa: E402
from moe_spam.viz.architecture.script import BEATS, caption, step_titles  # noqa: E402
from moe_spam.viz.architecture.video import CAPTION_CHARS, TITLE, ArchitectureVideo  # noqa: E402
from moe_spam.viz.architecture_manim.detail import (  # noqa: E402
    BAR_LENGTH,
    CELL_LIGHT,
    CELL_RANGE,
    GAUGE_X0,
    GAUGE_X1_SHARE,
    TOP_SHARES,
)
from moe_spam.viz.architecture_manim.model_map import MAP_RECT, ModelMapView  # noqa: E402
from moe_spam.viz.architecture_manim.tokens import PAD  # noqa: E402
from moe_spam.viz.architecture_manim.video import CLS_TARGET, ArchitectureManimVideo  # noqa: E402
from moe_spam.viz.canvas import Canvas  # noqa: E402
from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT, Glyphs  # noqa: E402
from moe_spam.viz.manim_kit.layout import Panel  # noqa: E402
from moe_spam.viz.manim_kit.stage import capture  # noqa: E402
from moe_spam.viz.style import FOOTER  # noqa: E402
from test_architecture import TEXTS, picks_of, tiny_model  # noqa: E402

SMALL = (256, 144)
COMPARED = (640, 360)  # the size the last frame of each beat is compared with matplotlib's at
TILES = (8, 6)  # the frame is compared tile by tile, so a missing or moved part shows
BLUR = 3  # pixels: hides text a pixel or two along (plain text is unhinted in Manim)
# Mean grey difference (0-255) allowed in any one tile. Calibrated on the tiny model: every
# beat's end stays under 1.32 against its own matplotlib frame (worst: spam tokenize). The
# same beat of the other message scores 1.77 for the classifier (the frames differ in a few
# words and p(spam) 0.595 against 0.605), 2.8 for the message and 5.3 or more for the rest.
# A short token or "0  ham" blanked (0.7-1.3) is lost in the noise; the text tests check those.
MOST_TILE_DIFFERENCE = 1.7


def inputs(**sizes):
    vocab = Vocab.build(TEXTS, min_count=1)
    return picks_of(tiny_model(vocab, **sizes), vocab)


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


def numbers(video):
    """What the beat's drawing says in shapes: bar heights, token places, the gauge's fill."""
    boxes = [(token[0].get_left()[0], token[0].get_center()[1]) for token in video.tokens.mobs]
    return {"bars": [bar.height for bar in video.attention_bars], "boxes": boxes,
            "fill": None if video.gauge_fill is None else video.gauge_fill.width,
            "cells": [[cell.get_fill_color().to_rgb()[0] for cell in column]
                      for column in video.cells]}


@pytest.fixture(scope="module")
def played():
    """The video played once; what each beat ends on, by ``(label, step)``."""
    picks = inputs()
    video = ArchitectureManimVideo(picks, fps=2, size=COMPARED)
    ends = {}

    def done(beat, scene):
        ends[video.segment.label, beat.step] = {
            "texts": on_screen(scene), "strays": strays(video, scene),
            "frame": capture(scene).convert("L"), "numbers": numbers(video)}

    video.run(beat_done=done)
    return video, ends, picks


def beat_words(picks):
    """``{(label, step): (note, heading, wrapped caption)}``, as the matplotlib video writes."""
    words = {}
    for number, (label, pick) in enumerate(picks.items(), start=1):
        titles = step_titles(label)
        for beat in BEATS[label]:
            words[label, beat.step] = (
                f"message {number} of {len(picks)}: {label}", titles[beat.step],
                "\n".join(textwrap.wrap(caption(beat.step, pick, label), CAPTION_CHARS)))
    return words


def test_the_video_plays_every_beat_of_both_messages_in_order(played):
    _, ends, picks = played
    assert list(ends) == [(label, beat.step) for label in picks for beat in BEATS[label]]


def test_every_beat_shows_its_own_titles_and_caption_and_no_other_beats(played):
    _, ends, picks = played
    words = beat_words(picks)
    for key, end in ends.items():
        assert {TITLE, FOOTER, *words[key]} <= end["texts"], key
        others = {w for other, said in words.items() if other != key for w in said}
        assert not (others - set(words[key])) & end["texts"], key


def test_no_beat_leaves_a_shape_behind(played):
    _, ends, _ = played
    assert {key: len(end["strays"]) for key, end in ends.items()} == dict.fromkeys(ends, 0)


def test_every_token_is_written_and_its_model_token_said_under_it(played):
    _, ends, picks = played
    for label, pick in picks.items():
        trace = pick.trace
        assert set(trace.words) <= ends[label, "tokenize"]["texts"]
        renamed = {t for w, t in zip(trace.words, trace.tokens, strict=True) if t != w}
        assert renamed <= ends[label, "tokenize"]["texts"]
        assert not renamed & ends[label, "attn1"]["texts"]  # the labels go with their scene


def test_the_embedding_cells_are_shaded_by_their_values(played):
    _, ends, picks = played
    values = picks["spam"].trace.embeddings[:, :VECTOR_CELLS]
    low, high = values.min(), values.max()
    greys = ends["spam", "embed"]["numbers"]["cells"]
    assert np.array(greys) == pytest.approx(CELL_LIGHT - CELL_RANGE * (values - low) /
                                            (high - low), abs=1 / 255)


def test_the_attention_bars_are_as_long_as_the_shares_and_the_top_ones_are_written(played):
    video, ends, picks = played
    for label, pick in picks.items():
        for layer, step in enumerate(("attn1", "attn2")):
            weights = pick.trace.cls_attention[layer]
            heights = ends[label, step]["numbers"]["bars"]
            expected = video.detail.dy(BAR_LENGTH) * weights / weights.max()
            assert heights == pytest.approx(expected, rel=1e-6)
            top = {f"{weights[i]:.1%}" for i in np.argsort(weights)[::-1][:TOP_SHARES]}
            assert top <= ends[label, step]["texts"]


def token_place(panel, xy):
    """Where a token box at layout ``xy`` has its left edge and its middle."""
    x, y, _ = panel.point(*xy)
    return x - PAD * FONT / POINTS_PER_UNIT, y


def test_the_tokens_fly_into_their_experts_boxes_and_back(played):
    video, ends, picks = played
    for label in picks:
        layout = video.layouts[label]
        for step, places in (("route1", layout.bins[0]), ("back1", layout.home),
                             ("route2", layout.bins[1])):
            expected = [token_place(video.detail, xy) for xy in places]
            assert ends[label, step]["numbers"]["boxes"] == pytest.approx(expected, abs=1e-6)


def test_the_classifier_reads_cls_and_fills_the_gauge_to_p_spam(played):
    video, ends, picks = played
    for label, pick in picks.items():
        layout, p = video.layouts[label], pick.trace.p_spam
        end = ends[label, "classify"]
        cls_place = (CLS_TARGET[0], layout.below + CLS_TARGET[1])
        assert end["numbers"]["boxes"][0] == pytest.approx(token_place(video.detail, cls_place))
        width = video.detail.dx((layout.width * GAUGE_X1_SHARE - GAUGE_X0) * p)
        assert end["numbers"]["fill"] == pytest.approx(width, rel=1e-6)
        verdict = "spam" if p > 0.5 else "ham"
        assert {f"p(spam) = {p:.3f}", f"The model says: {verdict}"} <= end["texts"]


def test_the_inset_writes_the_routers_last_probabilities_once_the_tokens_land(played):
    _, ends, picks = played
    for label, pick in picks.items():
        written = "router: " + "  ".join(f"{p:.2f}" for p in pick.trace.cls_probs[-1])
        assert written in ends[label, "route2"]["texts"]
        assert written not in ends[label, "route1"]["texts"]
        assert written not in ends[label, "classify"]["texts"]


def tile_differences(drawn, expected):
    """The mean blurred grey difference of each tile of two frames."""
    drawn, expected = (np.asarray(im.filter(ImageFilter.GaussianBlur(BLUR)), dtype=float)
                       for im in (drawn, expected))
    difference = np.abs(drawn - expected)
    rows, cols = TILES
    return [tile.mean() for band in np.array_split(difference, rows, axis=0)
            for tile in np.array_split(band, cols, axis=1)]


def matplotlib_ends(picks, folder):
    """The matplotlib video's last frame of every beat, by ``(label, step)``."""
    original, frames = ArchitectureVideo(picks), {}
    for context, beats in original.segments():
        for beat in beats:
            path = folder / f"{context.label}_{beat.step}.jpg"
            with Canvas(path) as canvas:
                original.draw(canvas, context, beat, 1.0)
            with Image.open(path) as img:
                frames[context.label, beat.step] = img.convert("L").resize(COMPARED,
                                                                          Image.LANCZOS)
    return frames


def test_each_beat_ends_on_the_picture_the_matplotlib_video_draws(played, tmp_path):
    _, ends, picks = played
    expected = matplotlib_ends(picks, tmp_path)
    worst = {key: max(tile_differences(end["frame"], expected[key])) for key, end in ends.items()}
    assert {key: d for key, d in worst.items() if d >= MOST_TILE_DIFFERENCE} == {}


def changed(before, after):
    return {piece for piece, look in after.items() if look != before[piece]}


def test_the_map_changes_only_the_pieces_whose_look_the_step_changes():
    state = ModelMapView.state
    assert changed(state("text", 16), state("tokenize", 16)) == {
        "text", "text:title", "tokenize", "tokenize:title"}
    assert changed(state("route1", 16), state("back1", 16)) == set()  # back1 shows route1's
    assert "layer0" in changed(state("embed", 16), state("attn1", 16))
    assert changed(state("text", 16), state("text", 64)) == {"embed"}  # its subtitle


def test_the_map_rewrites_titles_transforms_boxes_and_keeps_its_looks_as_built():
    view = ModelMapView(Panel(MAP_RECT, (0, 1), (0, 1)))
    view.write("text", 16)
    tops = [mob.get_top()[1] for mob in view.pieces.values()]
    assert tops == sorted(tops, reverse=True)  # written in from the top down
    lit = view.look("tokenize", view.state("tokenize", 16))
    size, title, box = (len(lit.get_family()), view.pieces["tokenize:title"],
                        view.pieces["tokenize"])
    moves = view.restyle("tokenize", 16, 0.1)
    assert len(moves) == 6  # two boxes transform; two titles fade out, then back in
    assert view.pieces["tokenize:title"] is not title  # the bold title came in instead
    assert view.pieces["tokenize"] is box  # the box stays, and changes its look
    assert view.restyle("tokenize", 16, 0.1) == []
    view.restyle("route1", 16, 0.1)
    assert len(view.look("tokenize", view.state("tokenize", 16)).get_family()) == size


def test_render_draws_as_many_frames_as_the_matplotlib_video(tmp_path):
    video = ArchitectureManimVideo(inputs(), fps=2, size=SMALL)
    n = video.render(tmp_path / "frames")
    assert n == sum(sum(beat.frames(2)) for label in ("spam", "ham") for beat in BEATS[label])
    assert len(os.listdir(tmp_path / "frames")) == n


@pytest.mark.parametrize("sizes", [{"n_experts": 2}, {"n_layers": 1}, {"n_layers": 3}])
def test_the_video_needs_two_layers_of_three_experts_before_it_draws(tmp_path, sizes):
    (tmp_path / "0000000.jpg").write_bytes(b"an old frame")
    with pytest.raises(ValueError, match="2 layers of 3 experts"):
        ArchitectureManimVideo(inputs(**sizes), fps=2, size=SMALL).render(tmp_path)
    assert (tmp_path / "0000000.jpg").exists()  # checked before old frames are deleted


def test_the_video_needs_both_messages_to_fit_before_it_draws(tmp_path, monkeypatch):
    from moe_spam.viz.architecture import video as original

    monkeypatch.setattr(original.PanelGrid, "size", classmethod(lambda cls: (30, 8)))
    (tmp_path / "0000000.jpg").write_bytes(b"an old frame")
    with pytest.raises(ValueError, match="does not fit"):
        ArchitectureManimVideo(inputs(), fps=2, size=SMALL).render(tmp_path)
    assert (tmp_path / "0000000.jpg").exists()


def test_the_video_needs_a_scene_for_every_beat_before_it_draws(tmp_path, monkeypatch):
    monkeypatch.delattr(ArchitectureManimVideo, "_classify")
    (tmp_path / "0000000.jpg").write_bytes(b"an old frame")
    with pytest.raises(ValueError, match="classify"):
        ArchitectureManimVideo(inputs(), fps=2, size=SMALL).render(tmp_path)
    assert (tmp_path / "0000000.jpg").exists()
