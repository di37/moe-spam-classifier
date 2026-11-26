"""What the series' introduction and conclusion say."""

from moe_spam.narration.lines import Line
from moe_spam.narration.scripts.base import NarrationScript
from moe_spam.viz.series.script import CONCLUSION_BEATS, INTRO_BEATS


class IntroNarration(NarrationScript):
    """The series, the task, the idea, the real numbers, and the seven parts.

    Attributes:
        story: The video's ``IntroStory``.
    """

    video = "intro_manim"
    render_command = "intro-manim"

    def __init__(self, story):
        """Creates the narration of the introduction drawn from ``story``."""
        self.story = story

    def beats(self):
        """Returns the video's beats."""
        return INTRO_BEATS

    def lines(self):
        """Returns the lines; the FFN and expert scenes share one."""
        return (
            Line("series", "This series builds a mixture-of-experts model from scratch, and "
                           "watches it learn."),
            Line("task", "A tiny BERT reads text messages and decides: spam, or not."),
            Line("ffn", f"Each feed-forward layer is split into {self.story.n_experts} experts, "
                        f"and a router sends every token to just one."),
            Line("numbers", "Every number you'll see comes from the trained model itself."),
            Line("parts", "Seven short parts: reading a message, routing, training with and "
                          "without balancing, speed, why experts, and the full diagram."),
            Line("begin", "Let's begin."),
        )


class ConclusionNarration(NarrationScript):
    """What the series showed, from the runs' own numbers, and a thank-you.

    Attributes:
        story: The video's ``ConclusionStory``.
    """

    video = "conclusion_manim"
    render_command = "conclusion-manim"

    def __init__(self, story):
        """Creates the narration of the conclusion drawn from ``story``."""
        self.story = story

    def beats(self):
        """Returns the video's beats."""
        return CONCLUSION_BEATS

    def lines(self):
        """Returns the lines, one per scene."""
        s = self.story
        verdict = ("On this task the experts even make the fewest mistakes, but MoE pays off "
                   "most at scale." if s.best == s.moe else
                   f"On a task this small, the {s.best} makes the fewest mistakes. MoE pays "
                   f"off at scale.")
        return (
            Line("route", "A router sends each token to one expert, and scales its output by "
                          "its probability."),
            Line("balance", f"Without load balancing, one expert took {s.busiest_without:.0%} "
                            f"of the tokens. With it, {s.busiest_with:.0%}."),
            Line("compute", f"Mixture of experts adds capacity, not compute: {s.work_share} of "
                            f"the work of a dense layer with the same weights."),
            Line("accuracy", verdict),
            Line("thanks", "Thank you for staying until the end. The code and exercises are "
                           "linked below."),
        )
