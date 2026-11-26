"""What the why-MoE video says over its six scenes."""

from moe_spam.narration.lines import Line
from moe_spam.narration.scripts.base import NarrationScript
from moe_spam.viz.why_moe.script import BEATS


class WhyMoeNarration(NarrationScript):
    """From one feed-forward network to experts, and why it does not pay at this size.

    Attributes:
        story: The video's ``WhyMoeStory``.
    """

    video = "why_moe_manim"
    render_command = "why-moe-manim"

    def __init__(self, story):
        """Creates the narration of the video drawn from ``story``."""
        self.story = story

    def beats(self):
        """Returns the video's beats."""
        return BEATS

    def lines(self):
        """Returns the lines, one per scene."""
        e = self.story.n_experts
        best = min(self.story.results, key=lambda result: result[1])[0]
        return (
            Line("dense", "Every token goes through the same feed-forward network."),
            Line("wide", f"{e} times wider gives more capacity, but {e} times the work."),
            Line("moe", f"Now cut it into {e} experts, and add a router that sends each "
                        f"token to just one."),
            Line("tradeoff", "As many weights as the wide network, but the work of the "
                             "small one."),
            Line("specialize", "After training, each expert handles different kinds of "
                               "tokens."),
            Line("verdict", f"On a task this small, the {best} makes the fewest mistakes. "
                            f"MoE pays off in far larger models."),
        )
