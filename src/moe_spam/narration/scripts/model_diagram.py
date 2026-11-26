"""What the model-diagram video says: the stack, one message through it, and the savings."""

from moe_spam.narration.lines import Line
from moe_spam.narration.scripts.base import NarrationScript, verdict
from moe_spam.viz.model_diagram.script import BEATS


class ModelDiagramNarration(NarrationScript):
    """The architecture diagram, with the trained model's own sizes.

    Attributes:
        facts: The trained model's ``ModelFacts``.
        trace: The message the video follows (a ``MessageTrace``).
    """

    video = "model_diagram_manim"
    render_command = "model-diagram-manim"

    def __init__(self, facts, trace, probs):
        """Creates the narration from the video's inputs (the router's numbers stay on screen)."""
        self.facts = facts
        self.trace = trace

    def beats(self):
        """Returns the video's beats."""
        return BEATS

    def lines(self):
        """Returns the lines, one per scene."""
        facts = self.facts
        share = round(100 * facts.active_params / facts.total_params)
        return (
            Line("stack", f"The whole model, bottom to top: tokens, embeddings, "
                          f"{facts.n_layers} encoder blocks, and a classifier."),
            Line("flow", f"A test message's [CLS] token climbs through both blocks, and the log "
                         f"on the right records what each step does to it. The verdict: "
                         f"{verdict(self.trace)}."),
            Line("moe", f"Inside an MoE layer, the router sends each of the message's "
                        f"{len(self.trace.words)} tokens to one of {facts.n_experts} experts."),
            Line("ffn", "Each expert is a small feed-forward network."),
            Line("savings", f"The model holds about {round(facts.total_params / 1000)} thousand "
                            f"parameters, but each token passes through only {share} percent "
                            f"of them."),
        )
