"""YouTube thumbnails: which frame, which part of it, and the card drawn around it."""

import pytest
from PIL import Image, ImageDraw

import moe_spam.cli.thumbnail_commands as thumbnail_commands
from moe_spam.cli.main import main
from moe_spam.cli.narration_commands import VIDEOS, NarrateCommand
from moe_spam.errors import MoeSpamError
from moe_spam.narration.timeline import Timeline
from moe_spam.viz.thumbnails.card import (
    NAVY,
    ORANGE,
    PICTURE_HEIGHT,
    SIZE,
    TITLE_SIZES,
    Shot,
    Thumbnail,
    frame_at,
    picture,
    render,
    save,
    title_font,
)
from moe_spam.viz.thumbnails.series import THUMBNAILS
from moe_spam.viz.video import Beat
from test_narration import BEATS, FPS, TAIL, TinyScript, silent_video

RED, BLUE = (200, 30, 30), (30, 60, 200)
WHOLE = (0.0, 0.0, 1.0)
TINY = Thumbnail("00_tiny", "tiny", "PART 1 OF 7", "Tiny title", "a tiny subline",
                 Shot("b", WHOLE, fraction=1.0))
KEYS = ["00_introduction", "01_architecture", "02_how_it_works", "03_training_moe",
        "04_training_moe_noaux", "05_inference", "06_why_moe", "07_model_diagram",
        "08_conclusion"]
PILLS = ["INTRODUCTION", *(f"PART {k} OF 7" for k in range(1, 8)), "CONCLUSION"]


def rgb(color):
    return tuple(int(color[k:k + 2], 16) for k in (1, 3, 5))


def near(pixel, color, tolerance=14):
    return all(abs(a - b) <= tolerance for a, b in zip(pixel, color, strict=True))


def frame(color=RED, size=(2560, 1440)):
    return Image.new("RGB", size, color)


def halves(left=RED, right=BLUE, size=(2560, 1440)):
    image = frame(left, size)
    image.paste(right, (size[0] // 2, 0, size[0], size[1]))
    return image


def drawer():
    return ImageDraw.Draw(Image.new("RGB", SIZE))


# --- the shot ------------------------------------------------------------------------------

def test_a_shot_is_a_share_of_the_way_through_its_beat():
    timeline = Timeline(BEATS, fps=FPS, tail=TAIL)  # a: frames 0-14, b: frames 15-34
    assert Shot("b", WHOLE, fraction=0.0).seconds(timeline) == pytest.approx(1.5)
    assert Shot("b", WHOLE, fraction=1.0).seconds(timeline) == pytest.approx(3.4)  # b's last
    assert Shot("a", WHOLE, fraction=0.5).seconds(timeline) == pytest.approx(0.7)


def test_a_shot_can_pick_a_later_beat_with_the_same_step():
    timeline = Timeline((Beat("x", 1.0, 0.0), Beat("y", 1.0, 0.0), Beat("x", 1.0, 0.0)), fps=10)
    assert Shot("x", WHOLE, fraction=0.0).seconds(timeline) == pytest.approx(0.0)
    assert Shot("x", WHOLE, fraction=0.0, occurrence=-1).seconds(timeline) == pytest.approx(2.0)


def test_a_shot_of_a_beat_the_video_lacks_is_refused():
    with pytest.raises(MoeSpamError, match="no beat 'z'"):
        Shot("z", WHOLE).seconds(Timeline(BEATS, fps=FPS, tail=TAIL))


@pytest.mark.parametrize("crop, fraction", [((0.5, 0.0, 0.5), 0.5), ((-0.1, 0.0, 1.0), 0.5),
                                            ((0.0, 0.0, 1.1), 0.5), (WHOLE, 1.5)])
def test_a_shot_outside_its_frame_or_beat_is_refused(crop, fraction):
    with pytest.raises(ValueError):
        Shot("a", crop, fraction=fraction)


# --- the picture and the card --------------------------------------------------------------

def test_the_picture_is_the_crop_scaled_to_the_width_of_the_thumbnail():
    image = picture(halves(), (0.5, 0.0, 1.0))
    assert image.size == (SIZE[0], PICTURE_HEIGHT)
    assert near(image.getpixel((5, 5)), BLUE) and near(image.getpixel((SIZE[0] - 5, 5)), BLUE)


def test_a_crop_that_runs_off_the_bottom_of_the_frame_is_refused():
    with pytest.raises(MoeSpamError, match="runs off the frame"):
        picture(frame(), (0.0, 0.9, 1.0))


def test_the_card_puts_the_picture_on_top_and_the_navy_band_below():
    image = render(frame(), TINY)
    assert image.size == SIZE and image.mode == "RGB"
    assert near(image.getpixel((SIZE[0] // 2, 20)), RED)
    assert near(image.getpixel((SIZE[0] - 20, SIZE[1] - 20)), rgb(NAVY))


def test_the_card_draws_an_orange_pill_and_white_words_on_the_band():
    band = render(frame(), TINY).crop((0, PICTURE_HEIGHT - 60, SIZE[0], SIZE[1]))
    colors = [color for _, color in band.getcolors(maxcolors=SIZE[0] * SIZE[1])]
    assert any(near(color, rgb(ORANGE), 4) for color in colors)
    assert any(min(color) >= 250 for color in colors)


def test_the_title_is_drawn_at_the_largest_size_that_fits_one_line():
    assert title_font(drawer(), "Short").size == TITLE_SIZES[0]
    assert title_font(drawer(), "A rather long title for a thumbnail").size < TITLE_SIZES[0]


def test_a_title_too_long_for_one_line_is_refused():
    with pytest.raises(MoeSpamError, match="does not fit"):
        title_font(drawer(), "a title far too long to fit on one line of a thumbnail, at all")


def test_a_subline_too_long_for_one_line_is_refused():
    wordy = Thumbnail("00_tiny", "tiny", "PART 1 OF 7", "Tiny title",
                      "a subline that goes on and on, far past the right edge of the thumbnail",
                      Shot("b", WHOLE))
    with pytest.raises(MoeSpamError, match="does not fit"):
        render(frame(), wordy)


def test_save_writes_a_jpeg_within_youtubes_limit(tmp_path):
    out = save(render(frame(), TINY), tmp_path / "thumbnails" / "tiny.jpg")
    with Image.open(out) as written:
        assert written.format == "JPEG" and written.size == SIZE
    assert out.stat().st_size <= 2_000_000


def test_save_refuses_a_file_over_the_limit(tmp_path):
    with pytest.raises(MoeSpamError, match="over"):
        save(render(halves(), TINY), tmp_path / "tiny.jpg", max_bytes=100)


def test_frame_at_reads_the_frame_shown_at_a_time(tmp_path):
    video = silent_video(tmp_path, frames=35)  # frame k is (k * 7 % 255, 40, 90), at 10 fps
    assert frame_at(video, 0.0).size == (32, 32)
    assert near(frame_at(video, 2.0).getpixel((16, 16)), (140, 40, 90))


def test_frame_at_explains_a_video_it_cannot_read(tmp_path):
    with pytest.raises(MoeSpamError, match="could not read"):
        frame_at(tmp_path / "missing.mp4", 1.0)


# --- the series ----------------------------------------------------------------------------

def test_the_series_has_one_thumbnail_per_video_in_playlist_order():
    assert [t.key for t in THUMBNAILS] == KEYS
    assert [t.pill for t in THUMBNAILS] == PILLS
    assert sorted(t.video for t in THUMBNAILS) == sorted(VIDEOS)


def test_every_title_and_subline_fits_one_line():
    draw = drawer()
    for thumbnail in THUMBNAILS:
        assert title_font(draw, thumbnail.title).size >= TITLE_SIZES[-1]
        assert render(frame(), thumbnail).size == SIZE


# --- the command ---------------------------------------------------------------------------

def tiny_series(monkeypatch):
    """The command draws just ``TINY``, from the tiny script's beats and video."""
    script = staticmethod(lambda name, checkpoint: TinyScript())
    monkeypatch.setattr(NarrateCommand, "script", script)
    monkeypatch.setattr(thumbnail_commands, "THUMBNAILS", (TINY,))


def test_thumbnails_draws_each_thumbnail_from_its_video(tiny_project, monkeypatch, capsys):
    silent_video(tiny_project, frames=35)
    tiny_series(monkeypatch)
    assert main(["thumbnails"]) == 0
    with Image.open(tiny_project / "youtube" / "thumbnails" / "00_tiny.jpg") as written:
        assert written.size == SIZE
    assert "00_tiny.jpg" in capsys.readouterr().out


def test_thumbnails_asks_for_the_rendered_video(tiny_project, monkeypatch, capsys):
    tiny_series(monkeypatch)
    assert main(["thumbnails"]) == 1
    assert "moe-spam tiny-manim" in capsys.readouterr().err
