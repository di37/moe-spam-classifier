"""The Manim versions of the diagram shapes: the places, sizes and colours of viz/shapes.py."""

import pytest

manim = pytest.importorskip("manim")

from moe_spam.viz.canvas import HEADING_SIZE  # noqa: E402
from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT, Glyphs  # noqa: E402
from moe_spam.viz.manim_kit.layout import Panel, heading, layout_point, stroke_width  # noqa: E402
from moe_spam.viz.manim_kit.shapes import (  # noqa: E402
    LEADER_GAP,
    arrow,
    badge,
    box,
    brace,
    line,
    move_pulse,
    note,
    panel_box,
    plus,
    pulse,
)
from moe_spam.viz.shapes import HEIGHT, WIDTH  # noqa: E402
from moe_spam.viz.style import EXPERT_COLORS, HIGHLIGHT, INK, INK_2, SURFACE, ink_on  # noqa: E402

FRAME = Panel([0, 0, 1, 1], (0, WIDTH), (0, HEIGHT))


def hex_of(color):
    return color.to_hex().lower()


def test_a_lit_box_is_highlighted_bold_and_framed_in_ink():
    shape, words = box(FRAME, 50, 40, 20, 6, "router", lit=True)
    assert hex_of(shape.get_fill_color()) == HIGHLIGHT
    assert hex_of(shape.get_stroke_color()) == INK
    assert shape.get_stroke_width() == pytest.approx(stroke_width(2.2))
    assert shape.width == pytest.approx(FRAME.dx(20)) and shape.height == pytest.approx(
        FRAME.dy(6))
    assert words.source == "router" and (shape.z_index, words.z_index) == (3, 4)


def test_a_coloured_box_writes_its_label_in_the_ink_that_reads_on_it():
    _, words = box(FRAME, 50, 40, 20, 6, "expert 1", fill=EXPERT_COLORS[0])
    glyph = words.family_members_with_points()[0]
    assert hex_of(glyph.get_fill_color()) == ink_on(EXPERT_COLORS[0])


def test_a_dotted_panel_is_filled_and_outlined_in_dots():
    group = panel_box(FRAME, 10, 10, 60, 40, dotted=True)
    back, dots = group
    assert hex_of(back.get_fill_color()) == SURFACE
    assert isinstance(dots, manim.DashedVMobject) and len(dots) > 10
    assert group.z_index == 1


def test_arrows_and_lines_keep_their_matplotlib_order():
    assert arrow(FRAME, (10, 10), (30, 10)).z_index == 2
    assert line(FRAME, [(10, 10), (30, 10)], zorder=5).z_index == 5
    assert isinstance(line(FRAME, [(10, 10), (90, 10)], dotted=True), manim.DashedVMobject)


def test_the_plus_is_a_ring_of_its_radius_with_a_cross():
    ring, cross = plus(FRAME, 80, 45, 2, lit=True)
    assert ring.width == pytest.approx(FRAME.dx(4))
    assert len(cross) == 2 and hex_of(ring.get_stroke_color()) == INK


def test_a_note_leads_from_beside_its_text_to_its_target():
    words, leader = note(FRAME, 100, 50, "self-attention", leader_to=(80, 30))
    assert words.source == "self-attention"
    first, last = leader[0], leader[-1]
    assert first.get_start() == pytest.approx(FRAME.point(100 - LEADER_GAP, 50), abs=1e-3)
    assert last.get_end() == pytest.approx(FRAME.point(80, 30), abs=0.02)


def test_the_brace_runs_from_top_to_bottom_left_of_its_x():
    curve = brace(FRAME, 40, 10, 30, depth=2)
    assert curve.get_start() == pytest.approx(FRAME.point(40, 30))
    assert curve.get_end() == pytest.approx(FRAME.point(40, 10))
    assert curve.get_left()[0] == pytest.approx(FRAME.point(38, 0)[0], abs=1e-3)


def test_a_badge_is_a_coloured_square_with_a_bold_number():
    square, words = badge(FRAME, 20, 20, "2", EXPERT_COLORS[1])
    assert hex_of(square.get_fill_color()) == EXPERT_COLORS[1]
    assert words.source == "2" and (square.z_index, words.z_index) == (5, 6)


def test_the_token_sits_on_its_point_and_moves_there():
    token = pulse(FRAME, 30, 40, "[CLS]")
    assert token[0].get_center() == pytest.approx(FRAME.point(30, 40))
    assert token[1].anchor == pytest.approx(FRAME.point(30, 41.3))
    left = pulse(FRAME, 30, 40, "x", side="left")
    assert left[1].get_right()[0] < left[0].get_left()[0]
    move_pulse(token, FRAME, 70, 20)
    assert token[0].get_center() == pytest.approx(FRAME.point(70, 20))
    assert token.z_index == 6


def test_a_panel_whose_axis_runs_top_down_still_measures_lengths():
    panel = Panel([0, 0, 1, 1], (0, 100), (50, 0))
    assert panel.dy(10) > 0 and panel.dy(10) == pytest.approx(Panel(
        [0, 0, 1, 1], (0, 100), (0, 50)).dy(10))
    assert panel.point(0, 0)[1] > panel.point(0, 50)[1]  # y = 0 is at the top


def test_a_heading_is_written_like_the_canvas_writes_it():
    title = heading(0.33, 0.885, "Step 1")
    assert isinstance(title, Glyphs) and title.anchor == pytest.approx(layout_point(0.33, 0.885))
    glyph = title.family_members_with_points()[0]
    assert hex_of(glyph.get_fill_color()) == INK
    assert title.height < 1.2 * HEADING_SIZE / POINTS_PER_UNIT
    assert INK_2 != INK
