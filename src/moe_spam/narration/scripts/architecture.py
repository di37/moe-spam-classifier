"""What the architecture video says: one message walked through slowly, a second quickly."""

from moe_spam.narration.lines import Line
from moe_spam.narration.scripts.base import NarrationScript, verdict
from moe_spam.viz.architecture.script import BEATS


def destination(label, pick):
    """Returns the line on where a message's layer-2 [CLS] goes, and how many go there too."""
    how_many = (f"all {pick.total}" if pick.same == pick.total
                else f"{pick.same} of {pick.total}")
    expert = pick.trace.experts[-1][0] + 1
    # Spoken numbers are slow ("one hundred twenty-four"), so this line is kept short.
    return f"[CLS] goes to expert {expert}, like {how_many} {label} messages."


class ArchitectureNarration(NarrationScript):
    """A spam and a ham message through the model, in the order the video plays them.

    Attributes:
        picks: ``{label: Pick}``, in the video's order.
    """

    video = "architecture_manim"
    render_command = "architecture-manim"

    def __init__(self, picks):
        """Creates the narration of the video that follows ``picks``."""
        self.picks = picks

    def beats(self):
        """Returns every message's beats, in the order the video plays the messages."""
        return tuple(beat for label in self.picks for beat in BEATS[label])

    def lines(self):
        """Returns the walk through the first message, then the recap of the second."""
        (first_label, first), (second_label, second) = self.picks.items()
        return self._walk(first_label, first) + self._recap(second_label, second)

    @staticmethod
    def _walk(label, pick):
        n_experts = len(pick.trace.cls_probs[0])
        return (
            Line("text", f"First, a real {label} message."),
            Line("tokenize", "It is cut into tokens, with [CLS] in front."),
            Line("embed", f"Each token becomes {pick.trace.d_model} numbers."),
            Line("attn1", "Attention mixes in the other tokens."),
            Line("route1", f"The router sends each token to one of {n_experts} experts."),
            Line("attn2", "Layer 2 does it all again."),
            Line("route2", destination(label, pick)),
            Line("classify", f"The classifier reads only [CLS], and says {verdict(pick.trace)}."),
        )

    @staticmethod
    def _recap(label, pick):
        return (
            Line("text", f"Now a {label} message, faster, through the same steps."),
            Line("route1", "Again, each token goes to just one expert."),
            Line("route2", destination(label, pick)),
            Line("classify", f"The verdict: {verdict(pick.trace)}."),
        )
