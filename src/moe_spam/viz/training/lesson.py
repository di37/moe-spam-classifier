"""A training run told as a lesson.

Its chapters: title, data, the untrained model, training, the trained model, a prediction on an
unseen message, and the takeaway.

The training chapter shows every kept step once and holds it for a few frames; nothing between two
kept steps is invented. Every caption comes from ``TrainingStory``, which quotes the run itself.
"""

import numpy as np

from moe_spam.analysis.examples import ExampleFinder
from moe_spam.model.checkpoint import Checkpoint
from moe_spam.paths import PATHS
from moe_spam.viz.training import cards
from moe_spam.viz.training.frames import TrainingFrames
from moe_spam.viz.training.story import LessonFacts, TrainingStory
from moe_spam.viz.video import FPS, Beat, Video

CHAPTERS = ("title", "data", "start", "training", "final", "prediction", "takeaway")
CHAPTER_NAMES = {"data": "The data", "start": "Before training", "training": "Training",
                 "final": "Final model", "prediction": "Prediction", "takeaway": "Takeaway"}
NUMBERED = {key: f"{i}. {name}" for i, (key, name) in enumerate(CHAPTER_NAMES.items(), start=1)}
TRAINING_SECONDS = 24  # every kept step shares this, a few frames each
STILL_SECONDS = {"start": 5.0, "final": 6.0}
BEATS = {"title": Beat("title", 1.0, 4.0), "data": Beat("data", 2.0, 5.0),
         "prediction": Beat("prediction", 6.0, 4.0), "takeaway": Beat("takeaway", 1.0, 5.0)}


def spread(total, count):
    """Splits ``total`` frames over ``count`` steps as evenly as possible, at least one each."""
    if total <= count:
        return (1,) * count
    edges = np.round(np.linspace(0, total, count + 1)).astype(int)
    return tuple(int(n) for n in np.diff(edges))


def still(step, seconds, fps):
    """A beat drawn once and held for ``seconds`` in all."""
    return Beat(step, 1 / fps, seconds - 1 / fps)


def chapters(kept, fps=FPS):
    """Returns the lesson's segments in order: ``(context, [beat])``.

    Args:
        kept: How many steps the run kept; each one is a training segment of its own, and its
            context is its index.
        fps: Frames per second.
    """
    parts = [("title", [BEATS["title"]]), ("data", [BEATS["data"]]),
             ("start", [still("start", STILL_SECONDS["start"], fps)])]
    counts = spread(TRAINING_SECONDS * fps, kept)
    parts += [(index, [Beat("training", 1 / fps, (n - 1) / fps)])
              for index, n in enumerate(counts)]
    parts += [("final", [still("final", STILL_SECONDS["final"], fps)]),
              ("prediction", [BEATS["prediction"]]), ("takeaway", [BEATS["takeaway"]])]
    return parts


def lesson_story(history, config, data, checkpoint):
    """Returns the ``TrainingStory`` of a run, predicting its readable test spam.

    Args:
        history: What the run logged, with its kept steps.
        config: Its ``TrainingConfig``.
        data: The ``SpamData`` it was trained and tested on.
        checkpoint: Its trained model.
    """
    pick = ExampleFinder(checkpoint.vocab).ranked(checkpoint.model,
                                                  list(data.test_messages))["spam"]
    facts = LessonFacts.of(history, total_steps=config.steps, aux_weight=config.aux_weight,
                           seed=config.seed, n_train=len(data.train_ids),
                           train_spam=int(data.train_labels.sum()), n_test=len(data.test_ids),
                           n_spam=data.n_spam)
    return TrainingStory(facts, pick.trace, is_spam=True)


class TrainingLesson(Video):
    """A training run told as a lesson.

    Attributes:
        frames: The run's ``TrainingFrames`` (the dashboard).
        story: Its ``TrainingStory`` (every caption).
        name: The video's name (``training_moe``, ``training_moe_noaux``, ...).
    """

    def __init__(self, frames, story, name, paths=PATHS, fps=FPS):
        """Creates the lesson of ``frames`` told by ``story``; see the attributes."""
        super().__init__(paths, fps)
        self.frames = frames
        self.story = story
        self.name = name
        self._half_width = frames.half_width

    @classmethod
    def of(cls, run, paths=PATHS, fps=FPS):
        """Returns the lesson of a finished ``TrainingRun``, predicting its readable spam pick."""
        story = lesson_story(run.history, run.config, run.data, Checkpoint.load(run.checkpoint))
        return cls(TrainingFrames.of(run), story, run.name, paths, fps)

    def segments(self):
        """Returns the chapters in order; each kept step is a segment of its own."""
        return chapters(len(self.frames.history.kept), self.fps)

    def draw(self, canvas, context, beat, t):
        """Draws one frame of the chapter ``beat.step``."""
        chapter, story = beat.step, self.story
        last = len(self.frames.history.kept) - 1
        if chapter == "title":
            cards.draw_title(canvas, story, list(CHAPTER_NAMES.values()), t)
        elif chapter == "data":
            examples = self.frames.history.kept[0][2].examples
            cards.draw_data(canvas, story, examples, NUMBERED["data"], t)
        elif chapter == "prediction":
            cards.draw_prediction(canvas, story, NUMBERED["prediction"], t)
        elif chapter == "takeaway":
            cards.draw_takeaway(canvas, story, t)
        else:
            index, caption = self._dashboard(chapter, context, last)
            self.frames.draw(canvas, index, caption, NUMBERED[chapter], self._half_width)

    def _dashboard(self, chapter, context, last):
        """``(kept step, caption)`` of a dashboard chapter: start, training or final."""
        if chapter == "start":
            return 0, self.story.start_caption()
        if chapter == "final":
            return last, self.story.final_caption()
        return context, self.story.training_caption(context)
