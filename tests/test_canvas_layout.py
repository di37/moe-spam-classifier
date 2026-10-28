"""Every frame: 2560x1440 at 30 fps, each layout drawn above a footer strip nothing else uses."""

import pytest
from PIL import Image

from moe_spam.viz.canvas import FOOTER_BAND, Canvas
from moe_spam.viz.encoder import FPS
from moe_spam.viz.style import DPI, FIGURE_PX, FOOTER, SOURCE_NOTE
from moe_spam.viz.video import GIF_FPS, VIDEO_ENCODER


def test_frames_are_2560_by_1440_on_the_16_by_9_inch_canvas_the_layouts_were_made_for():
    assert FIGURE_PX == (2560, 1440)
    assert (FIGURE_PX[0] / DPI, FIGURE_PX[1] / DPI) == (16.0, 9.0)


def test_videos_play_at_30_fps_and_the_gifs_keep_their_pace():
    assert FPS == 30 and VIDEO_ENCODER.fps == FPS
    assert FPS / VIDEO_ENCODER.gif_every == GIF_FPS == 7.5


def test_layouts_are_mapped_into_the_space_above_the_footer():
    with Canvas() as canvas:
        ax = canvas.axes([0.1, 0.0, 0.5, 1.0])
        bottom = canvas.text(0.2, 0.0, "bottom")
        top = canvas.text(0.2, 1.0, "top")
        assert ax.get_position().bounds == pytest.approx((0.1, FOOTER_BAND, 0.5, 1 - FOOTER_BAND))
        assert bottom.get_position() == pytest.approx((0.2, FOOTER_BAND))
        assert top.get_position() == pytest.approx((0.2, 1.0))


def test_every_frame_carries_the_footer_and_the_data_credit(tmp_path):
    path = tmp_path / "frame.jpg"
    with Canvas(path) as canvas:
        texts = {text.get_text() for text in canvas.figure.texts}
    assert FOOTER in texts and SOURCE_NOTE in texts
    with Image.open(path) as img:
        assert img.size == FIGURE_PX


def test_the_footer_strip_stays_clear_of_anything_at_a_layouts_bottom_edge():
    with Canvas() as canvas:
        canvas.text(0.015, 0.0, "lowest caption, with descenders: gjpqy", fontsize=12)
        ax = canvas.axes([0, 0, 1, 1])
        ax.axis("off")  # its frame's bottom edge is what is measured; no layout ticks at y = 0
        figure = canvas.figure
        figure.draw_without_rendering()
        renderer = figure.canvas.get_renderer()
        boxes = {text.get_text(): text.get_window_extent(renderer) for text in figure.texts}
    lowest = boxes["lowest caption, with descenders: gjpqy"]
    for credit in (FOOTER, SOURCE_NOTE):
        assert boxes[credit].y1 < lowest.y0
        assert boxes[credit].y1 <= ax.get_window_extent().y0
