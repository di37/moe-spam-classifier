"""What the inference video says: the work counted, then the measured times."""

from moe_spam.narration.lines import Line
from moe_spam.narration.scripts.base import NarrationScript
from moe_spam.viz.inference.script import BEATS, compare


def versus(comparison):
    """Returns ``compare``'s words ready for a "than" or "as": ``"2.1× slower than"``."""
    return f"{comparison} as" if comparison == "as fast" else f"{comparison} than"


class InferenceNarration(NarrationScript):
    """Three layers on the same tokens, then what the saving is worth in time.

    Attributes:
        trace: The message the video streams (a ``MessageTrace``).
        measured: The saved benchmark record the video shows.
    """

    video = "inference_manim"
    render_command = "inference-manim"

    def __init__(self, trace, measured, d_ff):
        """Creates the narration from the video's inputs (the width is left to the screen)."""
        self.trace = trace
        self.measured = measured

    def beats(self):
        """Returns the video's beats."""
        return BEATS

    def lines(self):
        """Returns the lines; the measured ones compare the record's own times."""
        n_experts = len(self.trace.cls_probs[0])
        large, models = self.measured["sizes"]["large"], self.measured["models"]
        many = compare(large["ms_per_1k_tokens"]["moe"], large["ms_per_1k_tokens"]["wide"])
        one = compare(large["latency_us"]["moe"], large["latency_us"]["wide"])
        whole = compare(models["moe"]["one_message_ms"], models["dense"]["one_message_ms"])
        return (
            Line("setup", f"Three versions of one layer read the same tokens: a dense one, one "
                          f"{n_experts} times wider, and an MoE layer that runs one expert per "
                          f"token."),
            Line("totals", "MoE saves compute, not memory."),
            Line("throughput", f"Big batches, large experts: MoE is {versus(many)} the wide "
                               f"layer."),
            Line("latency", f"One message at a time, it is {one}: nearly every expert runs."),
            Line("models", f"End to end, the whole MoE classifier is {versus(whole)} the "
                           f"dense one."),
        )
