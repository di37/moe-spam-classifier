"""The series' first and last videos: ``intro-manim`` and ``conclusion-manim``.

Each gathers its numbers from the trained model and the saved run records, then draws with
Manim.
"""

from moe_spam.analysis.model_facts import ModelFacts
from moe_spam.cli.common import Command, ManimCommand, add_video_options, ranked_examples
from moe_spam.cli.lesson_commands import MODEL_NAMES, why_moe_story
from moe_spam.data.dataset import SpamData
from moe_spam.model.bert import N_EXPERTS, N_LAYERS
from moe_spam.model.checkpoint import Checkpoint
from moe_spam.paths import PATHS
from moe_spam.training.config import MOE_RUN, NOAUX_RUN
from moe_spam.training.runs import load_summary
from moe_spam.viz.series.script import ConclusionStory, IntroStory

BUSIEST_LAYER = 2  # the layer whose router collapses without load balancing


def intro_story(checkpoint, data, store=None):
    """Gathers the introduction's numbers from the trained MoE model and its run record."""
    facts = ModelFacts.of(checkpoint.model)
    picks = ranked_examples(checkpoint, data)
    return IntroStory(why=why_moe_story(checkpoint, data, store),
                      messages=tuple((pick.text, pick.trace.p_spam) for pick in picks.values()),
                      total_params=facts.total_params, active_params=facts.active_params,
                      accuracy=load_summary(MOE_RUN, store).accuracy, n_test=len(data.test_ids))


def conclusion_story(checkpoint, data, store=None):
    """Gathers the conclusion's numbers from the trained models and the saved runs."""
    why = why_moe_story(checkpoint, data, store)
    balanced, unbalanced = load_summary(MOE_RUN, store), load_summary(NOAUX_RUN, store)
    return ConclusionStory(n_experts=why.n_experts,
                           busiest_with=balanced.busiest(BUSIEST_LAYER),
                           busiest_without=unbalanced.busiest(BUSIEST_LAYER), costs=why.costs,
                           results=tuple((name, errors) for name, errors, _ in why.results),
                           moe=MODEL_NAMES[MOE_RUN], n_test=len(data.test_ids))


class SeriesVideoCommand(ManimCommand, Command):
    """A video of the series' own, drawn with Manim from the trained model and the runs.

    Subclasses set ``story`` to the function that gathers the video's story from
    ``(checkpoint, data)``.
    """

    story = None

    def add_arguments(self, parser):
        """Adds the video options."""
        add_video_options(parser, PATHS.checkpoint(MOE_RUN))

    def inputs(self, args):
        """Returns the video's ``(story,)``, gathered from the checkpoint and the runs."""
        checkpoint = Checkpoint.load(args.checkpoint).require(n_layers=N_LAYERS,
                                                              n_experts=N_EXPERTS)
        return (self.story(checkpoint, SpamData.prepare()),)


class IntroManimCommand(SeriesVideoCommand):
    """``moe-spam intro-manim``: the series' introduction."""

    name = "intro-manim"
    help = 'draw the series\' introduction with Manim (needs: pip install -e ".[manim]")'
    manim_video = ("moe_spam.viz.series.video", "IntroManimVideo")
    story = staticmethod(intro_story)


class ConclusionManimCommand(SeriesVideoCommand):
    """``moe-spam conclusion-manim``: what the series showed, and a thank-you."""

    name = "conclusion-manim"
    help = 'draw the series\' conclusion with Manim (needs: pip install -e ".[manim]")'
    manim_video = ("moe_spam.viz.series.video", "ConclusionManimVideo")
    story = staticmethod(conclusion_story)
