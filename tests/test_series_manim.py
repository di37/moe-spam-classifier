"""The introduction and conclusion, played in Manim: each scene shows its words and numbers."""

import textwrap

import pytest

manim = pytest.importorskip("manim")

from moe_spam.viz.manim_kit.glyphs import Glyphs  # noqa: E402
from moe_spam.viz.manim_kit.shapes import TEXT_Z  # noqa: E402
from moe_spam.viz.series.script import (  # noqa: E402
    CAPTION_CHARS,
    CONCLUSION_BEATS,
    CONCLUSION_TITLE,
    CONCLUSION_TITLES,
    INTRO_BEATS,
    INTRO_TITLE,
    INTRO_TITLES,
    PARTS,
    REPOSITORY,
    TITLE,
    conclusion_captions,
    intro_captions,
)
from moe_spam.viz.series.video import ConclusionManimVideo, IntroManimVideo  # noqa: E402
from moe_spam.viz.style import FOOTER  # noqa: E402
from test_series import conclusion_story, intro_story  # noqa: E402
from test_why_moe_manim import on_screen, strays  # noqa: E402

SMALL = (256, 144)


def play(video):
    """Plays ``video`` once; at each beat's end: the texts on screen, the stray shapes, and the
    texts of the scene's own drawings that sit below the boxes and panels they are drawn on."""
    texts, stray, buried = {}, {}, {}

    def done(beat, scene):
        texts[beat.step] = on_screen(scene)
        stray[beat.step] = strays(video, scene)
        buried[beat.step] = [m.source for shape in video._shown for m in shape.get_family()
                             if isinstance(m, Glyphs) and m.z_index < TEXT_Z]

    video.run(beat_done=done)
    return texts, stray, buried


@pytest.fixture(scope="module")
def intro():
    return play(IntroManimVideo(intro_story(), fps=2, size=SMALL))


@pytest.fixture(scope="module")
def conclusion():
    return play(ConclusionManimVideo(conclusion_story(), fps=2, size=SMALL))


def wrap(words):
    return "\n".join(textwrap.wrap(words, CAPTION_CHARS))


@pytest.mark.parametrize("which", ["intro", "conclusion"])
def test_every_scene_shows_its_own_title_and_caption_and_no_other(request, which):
    texts, _, _ = request.getfixturevalue(which)
    beats, titles, title, words = (
        (INTRO_BEATS, INTRO_TITLES, INTRO_TITLE, intro_captions(intro_story()))
        if which == "intro" else
        (CONCLUSION_BEATS, CONCLUSION_TITLES, CONCLUSION_TITLE,
         conclusion_captions(conclusion_story())))
    assert list(texts) == [beat.step for beat in beats]
    for step, shown in texts.items():
        assert {title, FOOTER, titles[step], wrap(words[step])} <= shown
        others = [s for s in titles if s != step]
        assert not {titles[s] for s in others} & shown
        assert not {wrap(words[s]) for s in others} & shown


@pytest.mark.parametrize("which", ["intro", "conclusion"])
def test_no_scene_leaves_a_shape_behind(request, which):
    _, stray, _ = request.getfixturevalue(which)
    assert {step: len(shapes) for step, shapes in stray.items()} == dict.fromkeys(stray, 0)


@pytest.mark.parametrize("which", ["intro", "conclusion"])
def test_no_text_is_hidden_under_a_box_or_panel(request, which):
    _, _, buried = request.getfixturevalue(which)
    assert buried == dict.fromkeys(buried, [])


def test_the_intro_shows_the_series_the_messages_the_numbers_and_the_parts(intro):
    texts, _, _ = intro
    assert TITLE in texts["series"]
    assert any("spam" in t and "0.998" in t for t in texts["task"])
    assert {"444,417", "70%", "98.3%"} <= texts["numbers"]
    assert set(PARTS) <= texts["parts"] and set(PARTS) <= texts["begin"]
    assert "Start here" in texts["begin"] and "Start here" not in texts["parts"]


def test_the_conclusion_shows_the_runs_numbers_and_the_thanks(conclusion):
    texts, _, _ = conclusion
    assert {"80%", "36%"} <= texts["balance"]
    assert {"32,768", "98,304", "32,960"} <= texts["compute"]
    assert {"15", "16", "17"} <= texts["accuracy"]
    assert {"Thank you for watching", REPOSITORY} <= texts["thanks"]
