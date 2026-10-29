"""The model's stack as Manim shapes, in the places ``model_diagram.stack.Stack`` draws them.

Each piece of ``stack.PIECES`` is one group: the arrow that leads to it, its box and its notes.
A piece has two looks, lit and not (the input and the grey panel only one). The output's
"p(spam)", the brace's "layer 1 of 2" and the [CLS] tag are drawn by the video, since they
change on their own.
"""

from manim import VGroup

from moe_spam.viz.manim_kit.shapes import arrow, box, brace, line, note, panel_box, plus
from moe_spam.viz.model_diagram.stack import (
    ATTN_FILL,
    BLOCK,
    CX,
    LEFT_NOTES_X,
    MOE_FILL,
    PANEL,
    PLUS_R,
    RESIDUAL_X,
    RIGHT_NOTES_X,
    SIZE,
    STACK_FILL,
    Y,
)
from moe_spam.viz.model_diagram_manim.looks import Looks
from moe_spam.viz.style import INK, INK_2, MONO, MUTED, SURFACE

UNLIT = ("input", "panel")  # the pieces that look the same lit or not
# as Stack draws them: the arrow into the stack, the brace and its labels, the residual's ends
INPUT_GAP, BRACE_GAP, LABEL_GAP, LAYER_DROP, BLOCK_NOTE_LIFT = 1.0, 1.0, 3.0, 3.2, 5.0
BLOCK_NOTE_SHIFT, CONTEXT_LIFT, EMBED_NOTE_Y, RESIDUAL_GAP, P_GAP = 1.5, 1.2, 4.0, 0.9, 1.0
SAMPLE_SIZE, TIMES_SIZE, LAYER_SIZE, RESULT_SIZE = 10, 17, 10.5, 11
BLOCK_LW, LIT_BLOCK_LW = 1.4, 2.0
TEXT_Z = 3  # matplotlib's text zorder, for the texts Stack writes with ax.text


def top(piece):
    """The top of ``piece``'s box."""
    return Y[piece] + SIZE[piece][1] / 2


def bottom(piece):
    """The bottom of ``piece``'s box."""
    return Y[piece] - SIZE[piece][1] / 2


def left(piece):
    """The left side of ``piece``'s box."""
    return CX - SIZE[piece][0] / 2


class StackDrawing(Looks):
    """The stack's pieces on screen; a piece's key is whether it is lit.

    Attributes:
        panel: The full-frame panel (160 × 90) it is drawn in.
        notes: ``{piece: annotation}`` from ``stack_notes``.
        sample: The input message, as ``sample`` writes it.
        n_layers: How many times the block repeats.
    """

    def __init__(self, panel, notes, sample, n_layers):
        """Creates an empty stack; see the attributes."""
        super().__init__(self._piece)
        self.panel, self.notes, self.sample, self.n_layers = panel, notes, sample, n_layers

    @staticmethod
    def key(piece, lit):
        """The key of ``piece``'s look when ``lit`` (or not) is asked for."""
        return bool(lit) and piece not in UNLIT

    def appear_lit(self, piece, lit):
        """Returns the animation that writes ``piece`` in, lit or not."""
        return self.appear(piece, self.key(piece, lit))

    def light(self, lit):
        """Returns the transforms that light the pieces in ``lit`` and no others."""
        return self.restyle({piece: self.key(piece, piece in lit) for piece in self.pieces})

    def result(self, words):
        """The text above the output: "p(spam)", or what the classifier said."""
        return self.panel.text(CX, Y["p"], words, RESULT_SIZE, INK, weight="bold", ha="center",
                               va="center").set_z_index(TEXT_Z)

    def layer(self, layer):
        """The "layer 1 of 2" under the brace's "2×"."""
        mid = (BLOCK[1] + BLOCK[3]) / 2
        return self.panel.text(PANEL[0] - LABEL_GAP, mid - LAYER_DROP,
                               f"layer {layer}\nof {self.n_layers}", LAYER_SIZE, INK,
                               weight="bold", ha="right", va="top").set_z_index(TEXT_Z)

    def _piece(self, piece, lit):
        return VGroup(*getattr(self, f"_{piece}")(lit))

    def _arrow(self, start, end):
        return arrow(self.panel, (CX, start), (CX, end))

    def _box(self, piece, label, lit, fill=SURFACE):
        return box(self.panel, CX, Y[piece], *SIZE[piece], label, fill=fill, lit=lit)

    def _note(self, x, y, piece, leader_to=None, ha="right"):
        return note(self.panel, x, y, self.notes[piece], leader_to, ha=ha)

    def _input(self, lit):
        words = self.panel.text(CX, Y["input"], self.sample, SAMPLE_SIZE, INK, family=MONO,
                                ha="center", va="center").set_z_index(TEXT_Z)
        return words, self._arrow(Y["input"] + INPUT_GAP, bottom("tokens"))

    def _tokens(self, lit):
        return (self._box("tokens", "Tokenized text", lit),
                self._note(LEFT_NOTES_X, Y["tokens"], "tokens", (left("tokens"), Y["tokens"])))

    def _panel(self, lit):
        x0, y0, x1, y1 = PANEL
        return (panel_box(self.panel, x0, y0, x1, y1, fill=STACK_FILL),)

    def _embed(self, lit):
        y = Y["embed"]
        return (self._arrow(top("tokens"), bottom("embed")),
                self._box("embed", "Token + position embedding", lit),
                self._note(LEFT_NOTES_X, y + CONTEXT_LIFT, "context", (left("embed"), y)),
                self._note(RIGHT_NOTES_X, EMBED_NOTE_Y, "embed", (2 * CX - left("embed"), y),
                           ha="left"))

    def _block(self, lit):
        x0, y0, x1, y1 = BLOCK
        times = self.panel.text(PANEL[0] - LABEL_GAP, (y0 + y1) / 2, f"{self.n_layers}×",
                                TIMES_SIZE, INK, weight="bold", ha="right", va="center")
        return (panel_box(self.panel, x0, y0, x1, y1, fill=SURFACE, edge=INK if lit else INK_2,
                          lw=LIT_BLOCK_LW if lit else BLOCK_LW),
                brace(self.panel, PANEL[0] - BRACE_GAP, y0, y1), times.set_z_index(TEXT_Z),
                self._note(LEFT_NOTES_X - BLOCK_NOTE_SHIFT, y0 + BLOCK_NOTE_LIFT, "block"),
                self._arrow(top("embed"), bottom("norm1")))

    def _norm1(self, lit):
        return (self._box("norm1", "LayerNorm 1", lit),)

    def _attn(self, lit):
        return (self._arrow(top("norm1"), bottom("attn")),
                self._box("attn", self.notes["attn"], lit, fill=ATTN_FILL))

    def _add1(self, lit):
        return (self._arrow(top("attn"), bottom("add1")),
                *self._residual(bottom("norm1") - RESIDUAL_GAP, Y["add1"]),
                plus(self.panel, CX, Y["add1"], PLUS_R, lit))

    def _norm2(self, lit):
        return self._arrow(top("add1"), bottom("norm2")), self._box("norm2", "LayerNorm 2", lit)

    def _moe(self, lit):
        return self._arrow(top("norm2"), bottom("moe")), self._box("moe", "MoE", lit, MOE_FILL)

    def _add2(self, lit):
        return (self._arrow(top("moe"), bottom("add2")),
                *self._residual(top("add1") + RESIDUAL_GAP, Y["add2"]),
                plus(self.panel, CX, Y["add2"], PLUS_R, lit))

    def _final(self, lit):
        return (self._arrow(top("add2"), bottom("final")),
                self._box("final", "Final LayerNorm ([CLS])", lit))

    def _output(self, lit):
        return (self._arrow(top("final"), bottom("output")),
                self._box("output", "Linear output layer", lit),
                self._arrow(top("output"), Y["p"] - P_GAP),
                self._note(LEFT_NOTES_X, Y["output"], "output", (left("output"), Y["output"])))

    def _residual(self, y_from, y_to):
        """The skip connection: from the stack's line, up the side, into the ⊕."""
        return (line(self.panel, [(CX, y_from), (RESIDUAL_X, y_from), (RESIDUAL_X, y_to)], MUTED),
                arrow(self.panel, (RESIDUAL_X, y_to), (CX + PLUS_R, y_to)))
