"""The map of the model down the left of every frame, in the places ``ModelMap.draw`` uses.

Each layer's box, each block and each block's title is one piece with a look per step: lit or
not (and, for the embeddings block, the model's width). Changing step changes only the pieces
whose look changes, and each look is built once: a box and its colours transform, while a
title, whose glyphs change from regular to bold, fades out and comes back in its new weight
(glyph outlines of two weights neither morph nor cross-fade cleanly). The arrows between the
blocks never change.
"""

from manim import Create, FadeIn, LaggedStart, Transform, VGroup, Write

from moe_spam.viz.architecture.map import BLOCK_HALF_HEIGHT, ModelMap
from moe_spam.viz.architecture_manim.marks import rounded, span
from moe_spam.viz.manim_kit.marks import arrow
from moe_spam.viz.manim_kit.stage import FadeAway, window
from moe_spam.viz.style import AXIS, EXPERT_COLORS, HIGHLIGHT, INK, INK_2, MUTED, SURFACE, ink_on

# These mirror the numbers written into ModelMap.draw and ModelMap._block.
MAP_RECT = (0.01, 0.02, 0.27, 0.9)  # ArchitectureVideo.draw's axes for the map
LAYER_X0, LAYER_X1, LAYER_ROUND, LAYER_TEXT_X, LAYER_INSET = 0.04, 0.96, 0.02, 0.07, 0.008
BLOCK_X0, BLOCK_X1, BLOCK_ROUND = 0.12, 0.88, 0.015
TEXT_X, TITLE_LIFT, SUBTITLE_DROP = 0.15, 0.009, 0.016
ARROW_X, ARROW_HEAD = 0.5, 10
SQUARE_X, SQUARE_PITCH, SQUARE_W, SQUARE_H = 0.70, 0.055, 0.042, 0.028
DIM_SQUARE, DIM_NUMBER = 0.45, 0.6  # an unlit block's expert squares and numbers (alpha)
TITLE_SIZE, NOTE_SIZE, NUMBER_SIZE, NOTE_SPACING = 11, 8.5, 8, 1.15
WRITE_LAG = 0.15  # the pieces are written in one after another, top to bottom
TITLE = ":title"  # a block's title is the piece named after the block, plus this


class ModelMapView:
    """The map's pieces on screen, and the moves between their looks.

    Attributes:
        panel: The map's panel (a ``Panel`` 0-1 across and up).
        pieces: ``{piece: group of shapes}`` of the pieces on screen.
        arrows: The arrows from block to block.
    """

    def __init__(self, panel):
        """Creates an empty map in ``panel``."""
        self.panel = panel
        self.pieces = {}
        self.arrows = VGroup()
        self._shown = {}
        self._looks = {}

    @staticmethod
    def state(step, d_model):
        """``{piece: look}`` of the map while ``step`` is shown, for a model ``d_model`` wide.

        The pieces come top to bottom, each block's title after the block.
        """
        lit = ModelMap.ALIASES.get(step, step)
        placed = [(y1, f"layer{k}", (any(name == lit for name, *_, y in ModelMap.BLOCKS
                                         if y0 < y < y1),))
                  for k, (y0, y1, *_) in enumerate(ModelMap.LAYERS)]
        for name, _, subtitle, y in ModelMap.BLOCKS:
            top = y + BLOCK_HALF_HEIGHT
            placed += [(top, name, (name == lit, subtitle.format(d_model=d_model))),
                       (top, name + TITLE, (name == lit,))]
        return {piece: look for _, piece, look in sorted(placed, key=lambda p: -p[0])}

    def write(self, step, d_model):
        """Returns the animation that writes the whole map in, lit for ``step``."""
        state = self.state(step, d_model)
        self.pieces = {piece: self.look(piece, state).copy() for piece in state}
        self._shown = dict(state)
        centres = [y for *_, y in ModelMap.BLOCKS]
        self.arrows = VGroup(*(
            arrow(self.panel, [(ARROW_X, ya - BLOCK_HALF_HEIGHT),
                               (ARROW_X, yb + BLOCK_HALF_HEIGHT)], ARROW_HEAD, MUTED, 1)
            for ya, yb in zip(centres, centres[1:], strict=False)))
        return LaggedStart(*(Write(mob) for mob in self.pieces.values()), Create(self.arrows),
                           lag_ratio=WRITE_LAG)

    def restyle(self, step, d_model, fade):
        """Returns the moves of the pieces whose look changes for ``step``, over ``fade``.

        ``fade`` is the share of the beat they take; a title is out by half way.
        """
        moves = []
        for piece, look in self.state(step, d_model).items():
            if look == self._shown[piece]:
                continue
            self._shown[piece] = look
            target = self.look(piece, {piece: look})
            if piece.endswith(TITLE):
                written = target.copy()
                moves += [window(FadeAway(self.pieces[piece]), 0, fade / 2),
                          window(FadeIn(written), fade / 2, fade)]
                self.pieces[piece] = written
            else:  # it moves to a copy of the look
                moves.append(window(Transform(self.pieces[piece], target), 0, fade))
        return moves

    def look(self, piece, state):
        """``piece`` as it looks in ``state`` (built once; never put on screen itself)."""
        key = (piece, state[piece])
        if key not in self._looks:
            if piece.startswith("layer"):
                self._looks[key] = self._layer(int(piece[-1]), *state[piece])
            elif piece.endswith(TITLE):
                self._looks[key] = self._title(piece.removesuffix(TITLE), *state[piece])
            else:
                self._looks[key] = self._block(piece, *state[piece])
        return self._looks[key]

    def _layer(self, k, active):
        y0, y1, title, note = ModelMap.LAYERS[k]
        p = self.panel
        return VGroup(
            rounded(p, LAYER_X0, y0, LAYER_X1, y1, LAYER_ROUND, None, INK if active else AXIS,
                    1.6 if active else 1),
            p.text(LAYER_TEXT_X, y1 - LAYER_INSET, title, TITLE_SIZE, INK if active else INK_2,
                   weight="bold", va="top"),
            p.text(LAYER_TEXT_X, y0 + LAYER_INSET, note, NOTE_SIZE, INK_2 if active else MUTED,
                   linespacing=NOTE_SPACING))

    @staticmethod
    def _place(name):
        """``(title, y centre)`` of block ``name``."""
        _, title, _, y = next(block for block in ModelMap.BLOCKS if block[0] == name)
        return title, y

    def _title(self, name, active):
        title, y = self._place(name)
        return self.panel.text(TEXT_X, y + TITLE_LIFT, title, TITLE_SIZE,
                               INK if active else INK_2, weight="bold" if active else "normal",
                               va="center")

    def _block(self, name, active, subtitle):
        _, y = self._place(name)
        p = self.panel
        group = VGroup(
            rounded(p, BLOCK_X0, y - BLOCK_HALF_HEIGHT, BLOCK_X1, y + BLOCK_HALF_HEIGHT,
                    BLOCK_ROUND, HIGHLIGHT if active else SURFACE, INK if active else AXIS,
                    2 if active else 1),
            p.text(TEXT_X, y - SUBTITLE_DROP, subtitle, NOTE_SIZE, INK_2 if active else MUTED,
                   va="center"))
        if name.startswith("route"):
            for e, color in enumerate(EXPERT_COLORS):
                x = SQUARE_X + SQUARE_PITCH * e
                square = span(p, x, y - SQUARE_H / 2, x + SQUARE_W, y + SQUARE_H / 2, color)
                number = p.text(x + SQUARE_W / 2, y, str(e + 1), NUMBER_SIZE, ink_on(color),
                                ha="center", va="center")
                if not active:
                    square.set_opacity(DIM_SQUARE)
                    number.set_opacity(DIM_NUMBER)
                group.add(square, number)
        return group
