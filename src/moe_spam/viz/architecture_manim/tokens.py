"""The token boxes: each word of the message in monospace, in a box, as ``scenes._token`` draws.

A token's look is its place and colours (a ``Look``). The tokens of one message stay on screen
from the tokenizer to the classifier, and each change of look (moving into an expert's box,
taking its colour, lighting up, dimming) is a transform to that look, built once.
"""

from dataclasses import dataclass

from manim import Transform, VGroup

from moe_spam.viz.architecture.layout import FONT
from moe_spam.viz.architecture_manim.marks import corners
from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT, text
from moe_spam.viz.manim_kit.marks import paint
from moe_spam.viz.style import AXIS, INK, MONO, SURFACE, ink_on

PAD = 0.25  # the box's pad and corner radius, in font sizes: matplotlib's "round,pad=0.25"
TOKEN_Z = 4  # tokens draw over the experts' boxes and their labels, as in scenes._fly


@dataclass(frozen=True)
class Look:
    """How one token looks; the fields are ``scenes._token``'s arguments.

    Attributes:
        xy: Its place, in the detail panel's characters and lines (left, middle).
        fill: The box's fill.
        edge: The box's edge colour.
        lw: The edge's width, in points.
        alpha: How opaque the whole token is.
    """

    xy: tuple
    fill: str = SURFACE
    edge: str = AXIS
    lw: float = 1.0
    alpha: float = 1.0


def token(panel, word, look, size=FONT):
    """``word`` in its box, as ``look`` says: ``VGroup(box, words)``."""
    at = panel.point(*look.xy)
    words = text(word, size, INK if look.fill == SURFACE else ink_on(look.fill), family=MONO,
                 va="center", at=at)
    left, bottom, right, top = words.box  # the text's layout box, which the patch pads
    pad = PAD * size / POINTS_PER_UNIT
    box = corners(left - pad, bottom - pad, right + pad, top + pad, pad, pad)
    group = VGroup(paint(box, look.fill, look.edge, look.lw), words)
    if look.alpha < 1:
        group.set_opacity(look.alpha)
    return group.set_z_index(TOKEN_Z)


class Tokens:
    """The tokens of one message on screen, and the moves between their looks.

    Attributes:
        panel: The detail panel (a ``Panel``).
        words: What each token says, ``[CLS]`` first.
        mobs: The tokens on screen, once they have appeared.
    """

    def __init__(self, panel, words):
        """Creates the tokens of ``words``, none of them on screen yet."""
        self.panel = panel
        self.words = tuple(words)
        self.mobs = []
        self._shown = []
        self._looks = {}

    def appear(self, looks):
        """Returns the tokens in ``looks``, one per word, for the scene to bring in."""
        self.mobs = [self.look(i, look).copy() for i, look in enumerate(looks)]
        self._shown = list(looks)
        return self.mobs

    def change(self, i, look):
        """Returns the transform of token ``i`` to ``look``, or None if it has that look."""
        if look == self._shown[i]:
            return None
        self._shown[i] = look
        return Transform(self.mobs[i], self.look(i, look))  # it moves to a copy

    def shown(self, i):
        """The look token ``i`` has (or will have, once this beat's moves are played)."""
        return self._shown[i]

    def look(self, i, look):
        """Token ``i`` as it looks in ``look`` (built once; never put on screen itself)."""
        key = (i, look)
        if key not in self._looks:
            self._looks[key] = token(self.panel, self.words[i], look)
        return self._looks[key]
