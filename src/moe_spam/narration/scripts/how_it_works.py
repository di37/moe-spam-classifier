"""What the how-it-works video says: the model, then one token through the router's maths."""

from moe_spam.narration.lines import Line
from moe_spam.narration.scripts.base import NarrationScript
from moe_spam.viz.how_it_works.script import BEATS


class HowItWorksNarration(NarrationScript):
    """The diagram, the [CLS] token's route, softmax, argmax, the scaled output and balancing.

    Attributes:
        trace: The spam message the video follows (a ``MessageTrace``).
        step: The token whose routing the equations show (a ``RouterStep``).
    """

    video = "how_it_works_manim"
    render_command = "how-it-works-manim"

    def __init__(self, trace, step, balance, n_messages):
        """Creates the narration from the video's inputs (the balance is left to the screen)."""
        self.trace = trace
        self.step = step

    def beats(self):
        """Returns the video's beats."""
        return BEATS

    def lines(self):
        """Returns the lines, one per scene."""
        first, second = (experts[0] + 1 for experts in self.trace.experts)
        n_experts = len(self.step.probs)
        return (
            Line("build", "The model, box by box, in the order a message goes through it."),
            Line("flow", f"Follow one spam message: its [CLS] goes to expert {first}, then "
                         f"expert {second}."),
            Line("softmax", "The router scores each expert; softmax turns the scores into "
                            "probabilities."),
            Line("argmax", f"Only the likeliest, expert {self.step.expert + 1}, does any work."),
            Line("scale", "Its output is scaled by that probability, then added back to the "
                          "token."),
            Line("gradient", "The choice has no gradient. The probability does, so the router "
                             "can learn."),
            Line("balance", f"A load-balancing loss keeps every expert busy: 1 means perfectly "
                            f"even, {n_experts} means one expert takes all."),
        )
