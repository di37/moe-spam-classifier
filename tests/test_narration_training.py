"""Narrating the training lessons: the story rebuilt from the run's record, told on its beats."""

import pytest

from moe_spam.cli.main import main
from moe_spam.data.dataset import SpamData
from moe_spam.errors import MoeSpamError
from moe_spam.narration.scripts.training import PHASE, TrainingNarration, saved_lesson
from moe_spam.narration.timeline import Timeline
from moe_spam.training.config import TrainingConfig
from moe_spam.training.trainer import Trainer
from moe_spam.viz.training.lesson import TrainingLesson, chapters
from moe_spam.viz.training.story import TrainingStory
from moe_spam.viz.video import VIDEO_ENCODER
from test_cli import copy_run
from test_narration_scripts import MISREAD
from test_training_lesson import facts, make_history, make_trace


@pytest.fixture
def filmed_run(tiny_project, synthetic_messages):
    """A short run that kept a frame state at every logged step, as `moe-spam train` does."""
    config = TrainingConfig(steps=10, frame_every=5)
    return Trainer(config, data=SpamData.prepare(synthetic_messages)).run()


def narration(aux_weight=0.01, busiest_end=0.36, p_spam=0.97):
    history = make_history(busiest_end)
    story = TrainingStory(facts(history, aux_weight), make_trace(p_spam=p_spam), is_spam=True)
    return TrainingNarration(story, len(history.kept), "training_test", "train --steps 200")


def flat(parts):
    return [beat for _, beats in parts for beat in beats]


def text_of(script):
    return " ".join(line.text for line in script.lines())


# --- the story, read back ----------------------------------------------------------------------

def test_saved_lesson_tells_the_run_exactly_as_its_video_did(filmed_run):
    video = TrainingLesson.of(filmed_run)
    story, kept, name, command = saved_lesson(filmed_run.config.run_name)
    shown = video.story
    assert (name, command) == (filmed_run.name, "train --steps 10")
    assert kept == len(filmed_run.history.kept)
    assert story.objective() == shown.objective()
    assert story.data_caption() == shown.data_caption()
    assert story.start_caption() == shown.start_caption()
    assert [story.training_caption(i) for i in range(kept)] == \
        [shown.training_caption(i) for i in range(kept)]
    assert story.final_caption() == shown.final_caption()
    assert story.prediction_caption() == shown.prediction_caption()
    assert story.takeaway() == shown.takeaway()


def test_the_lesson_plays_its_shared_chapters(filmed_run):
    video = TrainingLesson.of(filmed_run)
    assert flat(video.segments()) == flat(chapters(len(filmed_run.history.kept), video.fps))


@pytest.mark.parametrize("settings, command", [
    ({}, "train"),
    ({"aux_weight": 0.0}, "train --aux-weight 0"),
    ({"steps": 1_000_000, "lr": 0.0005, "seed": 2},
     "train --steps 1000000 --lr 0.0005 --seed 2"),
    ({"frame_every": 10, "no_video": True}, "train --frame-every 10"),  # it is filmed anyway
])
def test_train_command_names_every_setting_that_is_not_its_default(settings, command):
    assert TrainingConfig(**settings).train_command == command


def test_saved_lesson_asks_for_the_run_first(tiny_project):
    with pytest.raises(MoeSpamError, match="train it first"):
        saved_lesson("moe")


# --- what the lesson says ----------------------------------------------------------------------

def test_the_narration_keeps_the_lessons_timing_with_each_phase_named():
    script = narration()
    lesson_frames = sum(sum(beat.frames(30)) for beat in flat(chapters(script.kept)))
    timeline = Timeline(script.beats())
    assert timeline.frames == lesson_frames + round(VIDEO_ENCODER.hold_last * 30)
    steps = [beat.step for beat in script.beats()]
    assert "training" not in steps
    phases = [step for step in steps if step.startswith(PHASE.format(""))]
    assert len(phases) == script.kept
    assert sorted(set(phases)) == [PHASE.format(p) for p in range(len(script.story.phases))]
    first_of_phase = [steps.index(PHASE.format(p)) for p in range(len(script.story.phases))]
    assert first_of_phase == sorted(first_of_phase)  # the phases follow each other in order


def test_the_video_and_its_render_command_come_from_the_record():
    script = narration()
    assert (script.video, script.render_command) == ("training_test", "train --steps 200")


@pytest.mark.parametrize("aux_weight, busiest_end", [(0.01, 0.36), (0.0, 0.8), (0.0, 0.5)])
def test_every_line_lands_on_a_beat_fits_and_is_spoken_plainly(aux_weight, busiest_end):
    script = narration(aux_weight, busiest_end)
    for cue in Timeline(script.beats()).cues(script.lines()):
        assert cue.line.estimate <= cue.room, cue.line.text
        assert not MISREAD & set(cue.line.speech), cue.line.speech


def test_the_title_names_the_runs_setting():
    assert "with load balancing" in text_of(narration(aux_weight=0.01))
    assert "without load balancing" in text_of(narration(aux_weight=0.0))


def test_the_phases_quote_the_run_at_the_end_of_each_phase():
    script = narration(busiest_end=0.8)
    story, text = script.story, text_of(script)
    end = story.facts.snapshots[story.phases[0][1]]
    assert f"Errors fall to {end.errors}" in text
    assert f"layer 2's busiest expert grows to {end.busiest(1):.0%}" in text


@pytest.mark.parametrize("aux_weight, why", [(0.01, "load-balancing loss pushes back"),
                                             (0.0, "Nothing in the loss")])
def test_the_phases_follow_on_and_the_last_says_why_the_split_moves(aux_weight, why):
    lines = narration(aux_weight).lines()
    phases = [line for line in lines if line.beat.startswith(PHASE.format(""))]
    assert why in phases[-1].text
    assert all(line.text.startswith("Errors") for line in phases[:-1])


def test_the_end_follows_the_storys_own_judgements():
    script = narration(aux_weight=0.0, busiest_end=0.8, p_spam=0.97)
    lines = {line.beat: line.text for line in script.lines()}
    assert lines["takeaway"] == script.story.takeaway()[0]
    assert "one expert takes most of layer 2's tokens" in lines["final"]
    assert f"expert {script.story.cls_expert + 1}" in lines["prediction"]
    assert "calls it spam, which is right" in lines["prediction"]
    wrong = {line.beat: line.text for line in narration(p_spam=0.2).lines()}
    assert "calls it ham, which is wrong" in wrong["prediction"]


# --- the command -------------------------------------------------------------------------------

def test_narrate_dry_run_tells_a_saved_training_run(tiny_project, capsys):
    main(["train", "--steps", "2", "--no-video"])
    copy_run("moe_steps2", "moe")
    capsys.readouterr()
    assert main(["narrate", "training-moe", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "training_moe:" in out and "with load balancing" in out


def test_narrate_asks_for_the_training_video(tiny_project, capsys):
    main(["train", "--steps", "2", "--aux-weight", "0", "--no-video"])
    copy_run("moe_noaux_steps2", "moe_noaux")
    capsys.readouterr()
    assert main(["narrate", "training-moe-noaux"]) == 1
    assert "moe-spam train --steps 2 --aux-weight 0" in capsys.readouterr().err
