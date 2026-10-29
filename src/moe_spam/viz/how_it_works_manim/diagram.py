"""The README's diagram as Manim shapes, in the places ``Flowchart`` draws them.

Each piece (``flowchart.PIECES``) is one group of shapes: the arrow that leads to it, its box
and its label. A piece has one look per state of the diagram (lit or not, the chosen expert,
the running layer). Changing state transforms only the pieces whose look changes, and each
look is built once.
"""

from dataclasses import dataclass

import numpy as np
from manim import Transform, VGroup, Write

from moe_spam.viz.how_it_works.flowchart import (
    ARROWS,
    BOXES,
    EXPERT_HALF,
    EXPERT_X,
    EXPERT_Y,
    FRAME,
    HALF,
    LOOP,
    MID,
    ROUTER,
)
from moe_spam.viz.manim_kit.marks import arrow, box, polygon
from moe_spam.viz.style import AXIS, EXPERT_COLORS, HIGHLIGHT, INK, INK_2, MUTED, SURFACE, blend

ARROW_HEAD, EXPERT_HEAD = 12, 11  # arrow mutation scales, as the flowchart's
BOX_ROUND, FRAME_ROUND, EXPERT_ROUND = 0.5, 0.8, 0.4
LABEL_SIZE, ROUTER_SIZE, TOP1_SIZE = 11, 10, 9
FRAME_INSET = (0.8, 0.5)  # the block's label, from the frame's top-left corner
LOOP_LABEL_LIFT = 2.4
EXPERT_FADE = 0.3  # an unlit expert's box: this much of its colour over the surface
WHITE = "#ffffff"


@dataclass(frozen=True)
class DiagramState:
    """What the diagram shows; the fields are ``Flowchart.draw``'s arguments."""

    lit: tuple = ()
    chosen: int = 0
    layer: int | None = None
    all_experts: bool = False

    def look(self, piece):
        """What decides ``piece``'s look in this state."""
        lit = piece in self.lit
        if piece == "block":
            return lit, self.layer
        if piece == "experts":
            return lit, self.chosen, self.all_experts
        return (lit,)


class Diagram:
    """The diagram's pieces on screen, and the moves between their looks.

    Attributes:
        panel: The flow panel (``Panel``) the diagram is drawn in.
        pieces: ``{piece: group of shapes}`` of the pieces on screen.
    """

    def __init__(self, panel):
        """Creates an empty diagram in ``panel``."""
        self.panel = panel
        self.pieces = {}
        self._shown = {}
        self._looks = {}

    def appear(self, piece, state):
        """Returns the animation that writes ``piece`` in, in its look in ``state``."""
        self.pieces[piece] = self.look(piece, state).copy()
        self._shown[piece] = state.look(piece)
        return Write(self.pieces[piece])

    def restyle(self, state):
        """Returns the transforms of the pieces on screen whose look ``state`` changes."""
        moves = []
        for piece, mob in self.pieces.items():
            if state.look(piece) != self._shown[piece]:
                moves.append(Transform(mob, self.look(piece, state)))  # it moves to a copy
                self._shown[piece] = state.look(piece)
        return moves

    def show(self, state):
        """Gives every piece its look in ``state`` at once."""
        for piece, mob in self.pieces.items():
            if state.look(piece) != self._shown[piece]:
                # become() aligns both sides, so it gets a copy: the kept look stays as built
                mob.become(self.look(piece, state).copy())
                self._shown[piece] = state.look(piece)

    def look(self, piece, state):
        """``piece`` as it looks in ``state`` (built once; never put on screen itself)."""
        key = (piece, state.look(piece))
        if key not in self._looks:
            self._looks[key] = self._draw(piece, *state.look(piece))
        return self._looks[key]

    def _draw(self, piece, lit, *more):
        group = VGroup()
        if piece in ARROWS:
            x0, x1 = ARROWS[piece]
            group.add(arrow(self.panel, [(x0, MID), (x1, MID)], ARROW_HEAD, MUTED, 1.2))
        if piece in BOXES:
            group.add(self._box(piece, lit))
        else:
            group.add({"block": self._block, "router": self._router, "experts": self._experts,
                       "loop": self._loop}[piece](lit, *more))
        return group

    def _box(self, piece, lit):
        x0, x1, label = BOXES[piece]
        return VGroup(
            box(self.panel, x0, x1, MID - HALF, MID + HALF, BOX_ROUND,
                HIGHLIGHT if lit else SURFACE, INK if lit else AXIS, 2 if lit else 1.1),
            self.panel.text((x0 + x1) / 2, MID, label, LABEL_SIZE, INK if lit else INK_2,
                            weight="bold" if lit else "normal", ha="center", va="center",
                            linespacing=1.15))

    def _block(self, lit, layer):
        x0, x1, y0, y1 = FRAME
        name = "encoder block (×2)" if layer is None else f"encoder block: layer {layer} of 2"
        return VGroup(
            box(self.panel, x0, x1, y0, y1, FRAME_ROUND, None, INK if lit else AXIS,
                1.6 if lit else 1.1),
            self.panel.text(x0 + FRAME_INSET[0], y1 - FRAME_INSET[1], name, LABEL_SIZE,
                            INK if lit or layer else INK_2, weight="bold", va="top"))

    def _router(self, lit):
        x, h = ROUTER
        return VGroup(
            polygon(self.panel, [(x - h, MID), (x, MID + h), (x + h, MID), (x, MID - h)],
                    HIGHLIGHT if lit else SURFACE, INK if lit else AXIS, 2 if lit else 1.1),
            self.panel.text(x, MID, "router", ROUTER_SIZE, INK if lit else INK_2,
                            weight="bold" if lit else "normal", ha="center", va="center"),
            self.panel.text(x, MID - h - 0.5, "top-1", TOP1_SIZE, INK_2, ha="center", va="top"))

    def _experts(self, lit, chosen, all_experts):
        (x0, x1), group = EXPERT_X, VGroup()
        for e, (y, color) in enumerate(zip(EXPERT_Y, EXPERT_COLORS, strict=True)):
            on = e == chosen or (lit and all_experts)
            bright = lit and on
            group.add(
                arrow(self.panel, [(ROUTER[0] + ROUTER[1], MID), (x0, y)], EXPERT_HEAD,
                      INK if on else MUTED, 1.6 if on else 1.0, dashed=not on),
                box(self.panel, x0, x1, y - EXPERT_HALF, y + EXPERT_HALF, EXPERT_ROUND,
                    color if bright else blend(color, EXPERT_FADE)),
                self.panel.text((x0 + x1) / 2, y, f"expert {e + 1}", ROUTER_SIZE,
                                WHITE if bright else INK, ha="center", va="center"))
        return group

    def _loop(self, lit):
        (lx0, ly0), (lx1, ly1), rad = LOOP
        # matplotlib's arc3 bends the line by ``rad`` of its length, measured on screen
        across = np.array([ly1 - ly0, -(lx1 - lx0)]) * rad
        scale = np.array([self.panel.dx(1), self.panel.dy(1)])
        control = np.array([(lx0 + lx1) / 2, (ly0 + ly1) / 2]) + across * scale[::-1] / scale
        return VGroup(
            arrow(self.panel, [(lx0, ly0), tuple(control), (lx1, ly1)], ARROW_HEAD,
                  INK if lit else MUTED, 1.4 if lit else 1.1),
            self.panel.text((lx0 + lx1) / 2, ly0 + LOOP_LABEL_LIFT, "×2", LABEL_SIZE,
                            INK if lit else INK_2, weight="bold", ha="center", va="bottom"))

