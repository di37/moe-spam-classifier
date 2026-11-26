"""The series' introduction and conclusion: their words, numbers, narration and commands."""

import os
import textwrap

import pytest

from moe_spam.analysis.benchmark import LayerCost
from moe_spam.cli.main import main
from moe_spam.narration.scripts.series import ConclusionNarration, IntroNarration
from moe_spam.narration.timeline import Timeline
from moe_spam.viz.series.script import (
    CAPTION_CHARS,
    CONCLUSION_BEATS,
    CONCLUSION_TITLES,
    INTRO_BEATS,
    INTRO_TITLES,
    PARTS,
    REPOSITORY,
    ConclusionStory,
    IntroStory,
    conclusion_captions,
    intro_captions,
    stats,
)
from test_cli import MOE, copy_run
from test_lessons import why_story
from test_narration_scripts import MISREAD

MOE_NAME = "Tiny BERT + MoE"


def intro_story():
    return IntroStory(why=why_story(), messages=(("WIN a free prize! Call 09061701461 now", 0.998),
                                                 ("see you at lunch tomorrow?", 0.002)),
                      total_params=444_417, active_params=312_065, accuracy=1 - 17 / 1027,
                      n_test=1027)


def conclusion_story(moe_errors=17):
    return ConclusionStory(
        n_experts=3, busiest_with=0.36, busiest_without=0.80,
        costs={c.name: c for c in LayerCost.for_sizes(64, 256, 3)},
        results=(("bag-of-words", 16), ("dense Tiny BERT", 15), (MOE_NAME, moe_errors)),
        moe=MOE_NAME, n_test=1027)


def text_of(script):
    return " ".join(line.text for line in script.lines())


# --- the words on screen -------------------------------------------------------------------

def test_every_scene_has_a_numbered_title_and_a_caption_of_two_lines_at_most():
    for beats, titles, words in ((INTRO_BEATS, INTRO_TITLES, intro_captions(intro_story())),
                                 (CONCLUSION_BEATS, CONCLUSION_TITLES,
                                  conclusion_captions(conclusion_story()))):
        steps = [beat.step for beat in beats]
        assert set(titles) == set(words) == set(steps)
        assert [titles[step].split(".")[0] for step in steps] == \
            [str(k) for k in range(1, len(steps) + 1)]
        for step in steps:
            assert len(textwrap.wrap(words[step], CAPTION_CHARS)) <= 2, step


def test_the_parts_are_the_playlists_seven_in_its_order():
    assert len(PARTS) == 7
    assert PARTS[0] == "How the model reads a message"
    assert PARTS[5] == "Why a mixture of experts?"
    assert PARTS[6] == "The model as an architecture diagram"


def test_the_intros_numbers_are_the_models_own():
    assert stats(intro_story()) == (("444,417", "parameters in the model"),
                                    ("70%", "of them used by each token"),
                                    ("98.3%", "of the 1,027 test messages right"))


def test_the_conclusion_quotes_the_runs():
    words = conclusion_captions(conclusion_story())
    assert "80%" in words["balance"] and "36%" in words["balance"]
    assert "33%" in words["balance"]
    assert "1,027" in words["accuracy"]
    assert REPOSITORY in words["thanks"]


# --- what is said ------------------------------------------------------------------------------

@pytest.mark.parametrize("script", [IntroNarration(intro_story()),
                                    ConclusionNarration(conclusion_story())])
def test_every_line_lands_on_its_scene_and_fits_with_room_to_spare(script):
    cues = Timeline(script.beats()).cues(script.lines())
    assert [cue.line.beat for cue in cues] == [line.beat for line in script.lines()]
    for cue in cues:
        assert cue.line.estimate * 1.15 <= cue.room, cue.line.text
        assert not MISREAD & set(cue.line.speech), cue.line.speech


def test_the_intro_names_the_number_of_experts():
    assert "split into 3 experts" in text_of(IntroNarration(intro_story()))


def test_the_conclusion_says_the_runs_numbers_and_thanks_the_viewer():
    text = text_of(ConclusionNarration(conclusion_story()))
    assert "80% of the tokens" in text and "With it, 36%" in text
    assert "a third of the work" in text
    assert "the dense Tiny BERT makes the fewest mistakes" in text
    assert "Thank you for staying until the end" in text


def test_the_conclusion_does_not_claim_a_loss_the_runs_did_not_show():
    text = text_of(ConclusionNarration(conclusion_story(moe_errors=14)))
    assert "fewest mistakes" in text and "dense Tiny BERT makes" not in text


def test_both_videos_are_narrated_under_their_command_names():
    intro, conclusion = IntroNarration(intro_story()), ConclusionNarration(conclusion_story())
    assert (intro.video, intro.render_command) == ("intro_manim", "intro-manim")
    assert (conclusion.video, conclusion.render_command) == ("conclusion_manim",
                                                             "conclusion-manim")


# --- the commands ------------------------------------------------------------------------------

def record_runs():
    """The runs the two videos quote: the MoE run, its no-balancing twin, dense, baseline."""
    main(["train", "--steps", "2", "--no-video"])
    main(["train", "--steps", "2", "--experts", "1", "--no-video"])
    main(["baselines"])
    copy_run("moe_steps2", "moe")
    copy_run("moe_steps2", "moe_noaux")
    copy_run("dense_steps2", "dense")


def test_narrate_dry_run_reads_both_from_the_runs(tiny_project, capsys):
    record_runs()
    capsys.readouterr()
    assert main(["narrate", "intro", MOE, "--dry-run"]) == 0
    assert main(["narrate", "conclusion", MOE, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "intro_manim:" in out and "conclusion_manim:" in out
    assert "Thank you for staying until the end" in out


@pytest.mark.parametrize("video", ["intro", "conclusion"])
def test_each_command_draws_its_video(tiny_project, capsys, video):
    pytest.importorskip("manim")
    record_runs()
    capsys.readouterr()
    assert main([f"{video}-manim", MOE, "--fps", "1", "--no-video"]) == 0
    drawn = len(os.listdir(f"frames/{video}_manim"))
    assert f"drew {drawn} frames" in capsys.readouterr().out
    beats = INTRO_BEATS if video == "intro" else CONCLUSION_BEATS
    assert drawn == sum(sum(beat.frames(1)) for beat in beats)
