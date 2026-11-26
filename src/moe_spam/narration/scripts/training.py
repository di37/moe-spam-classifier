"""What a training lesson says, from the story the run's own record tells.

The training video is made at the end of ``moe-spam train``. To narrate it later, the lesson's
story is rebuilt from what the run saved: its settings, every logged step (a filmed run keeps
a frame at each one), its checkpoint, and the same train/test split.
"""

import dataclasses

from moe_spam.data.dataset import SpamData
from moe_spam.model.checkpoint import Checkpoint
from moe_spam.narration.lines import Line
from moe_spam.narration.scripts.base import NarrationScript
from moe_spam.records import RecordStore
from moe_spam.training.config import TrainingConfig
from moe_spam.training.history import History
from moe_spam.training.runs import load_history
from moe_spam.training.scores import HAM_FLAGGED, SPAM_MISSED
from moe_spam.training.trainer import RECORD_PREFIX
from moe_spam.viz.training.lesson import chapters, lesson_story
from moe_spam.viz.training.story import ROUTED_LAYER, error_trend, share_trend

PHASE = "phase{}"  # the training chapter's beats, named by the caption phase they belong to
ERROR_WORDS = {"fall": "fall to", "rise": "rise to", "stay": "stay at"}
SHARE_WORDS = {"grows": "grows to", "shrinks": "shrinks to", "stays": "stays at"}
ROUTING_SPOKEN = {"dominant": "one expert takes most of layer 2's tokens",
                  "unused": "one of layer 2's experts is almost unused",
                  "even": "layer 2's tokens are split almost evenly",
                  "uneven": "layer 2's tokens are split unevenly"}


def saved_history(run, store):
    """Returns the ``History`` a filmed run logged, rebuilt from its CSV, every step kept."""
    loads = load_history(run, store).loads  # also says how to train the run if it is missing
    history = History()
    for i, row in enumerate(store.read_csv(f"{RECORD_PREFIX}{run}")):
        step = int(row["step"])
        history.log(step, {}, {SPAM_MISSED: row[SPAM_MISSED], HAM_FLAGGED: row[HAM_FLAGGED]},
                    [layer[i] for layer in loads])
        history.keep(step, None)
    return history


def saved_lesson(run, store=None):
    """Returns a finished run's narration inputs: ``(story, kept steps, video, command)``.

    Args:
        run: The run's name, e.g. ``moe_noaux``.
        store: Where the run records are; the project's by default.

    Raises:
        MoeSpamError: If the run has not been trained.
    """
    store = store or RecordStore()
    history = saved_history(run, store)
    record = store.read_json(f"{RECORD_PREFIX}{run}")
    config = TrainingConfig(**record["args"])
    story = lesson_story(history, config, SpamData.prepare(),
                         Checkpoint.load(record["checkpoint"]["path"]))
    return story, len(history.kept), f"{RECORD_PREFIX}{run}", config.train_command


class TrainingNarration(NarrationScript):
    """A training lesson: the setting, the data, four phases of training, and the outcome.

    Attributes:
        story: The lesson's ``TrainingStory``.
        kept: How many steps the run kept as frames.
        video: The training video's name, e.g. ``training_moe_noaux``.
        render_command: The ``moe-spam`` command that trains the run and films it.
    """

    def __init__(self, story, kept, video, render_command):
        """Creates the narration of the lesson ``story`` told over ``kept`` steps."""
        self.story = story
        self.kept = kept
        self.video = video
        self.render_command = render_command

    def beats(self):
        """Returns the lesson's beats, each training beat named after its caption phase."""
        return tuple(dataclasses.replace(beat, step=PHASE.format(self.story.phase(context)))
                     if beat.step == "training" else beat
                     for context, beats in chapters(self.kept) for beat in beats)

    def lines(self):
        """Returns one line per chapter, and one per phase of the training chapter."""
        story = self.story
        setting = "with" if story.facts.balanced else "without"
        message = "spam" if story.is_spam else "ham"
        called, verdict = story.verdict
        return (
            Line("title", f"Training {setting} load balancing: watch the routers learn."),
            Line("data", "It learns from most of the messages, and is tested on the rest, "
                         "which it never sees."),
            Line("start", "Each dot is a test message, placed by layer 2's router."),
            *(self._phase(p) for p in range(len(story.phases))),
            Line("final", f"Trained: {story.final.errors} test mistakes, and "
                          f"{ROUTING_SPOKEN[story.final_routing]}."),
            Line("prediction", f"An unseen {message} message: its [CLS] goes to expert "
                               f"{story.cls_expert + 1}, and the model calls it {called}, "
                               f"which is {verdict}."),
            Line("takeaway", story.takeaway()[0]),
        )

    def _phase(self, p):
        """The line of training phase ``p``: the phase's end, or, last, what pushes the split.

        The phases before the last are quoted back to back, so each line goes on from where
        the one before ended.
        """
        beat = PHASE.format(p)
        if p == len(self.story.phases) - 1:
            return Line(beat, "The load-balancing loss pushes back when tokens pile onto one "
                              "expert." if self.story.facts.balanced else
                              "Nothing in the loss asks the router to spread its tokens out.")
        first, last = self.story.phases[p]
        start, end = self.story.facts.snapshots[first], self.story.facts.snapshots[last]
        before, after = start.busiest(ROUTED_LAYER), end.busiest(ROUTED_LAYER)
        return Line(beat, f"Errors {ERROR_WORDS[error_trend(start.errors, end.errors)]} "
                          f"{end.errors}, and layer 2's busiest expert "
                          f"{SHARE_WORDS[share_trend(before, after)]} {after:.0%}.")
