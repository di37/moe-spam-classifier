"""The [CLS] token's trip up the stack, worked out ahead from the matplotlib video's rules.

At each frame the matplotlib video decides where the token is, which piece it lights, which
layer the brace names and whether the dot is hidden in a box (a box lights up and gets a
"[CLS]" tag instead). ``FlowTimeline`` samples those rules over the beat once, so the Manim
scene knows when each change happens and can make it a short transform. The token itself
changes smoothly: the dot fades as it nears a box, and its label slides over to the tag
beside the box and back, instead of popping. Gaps between boxes too short to see the dot in
are bridged: the tag glides from box to box.
"""

from dataclasses import dataclass

import numpy as np
from manim import RoundedRectangle, VGroup
from matplotlib.colors import to_hex, to_rgb

from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT
from moe_spam.viz.manim_kit.shapes import pulse
from moe_spam.viz.model_diagram.stack import CX, SIZE, Stack, Y
from moe_spam.viz.model_diagram.video import BLOCK_PIECES, DOT_R
from moe_spam.viz.motion import locate_in_steps
from moe_spam.viz.style import INK, ink_on
from moe_spam.viz.video import ease

SAMPLES = 4000  # the beat is sampled this finely (a frame at 30 fps is 1/330 of the flow)
FADE_DISTANCE = 0.35  # the dot fades in over this many units once it leaves a box's margin
BLIP = 0.006  # the dot stays hidden through gaps shorter than about twice this share of the beat
SIDE_RAMP = 2.0  # units off the centre line over which the label moves from left to above
TOKEN_IN = 0.01  # the share of the beat the token takes to fade in at the start
# as the matplotlib video draws the token and its tag
LABEL, LABEL_SIZE, LABEL_LIFT, TAG_GAP, TAG_PAD = "[CLS]", 10, 1.9, 0.8, 0.3
DOT_Z, TAG_Z, LABEL_Z = 6, 7, 8
TAGGED = tuple(piece for piece in SIZE if piece != "p")  # at the output, the result says it


@dataclass(frozen=True)
class FlowState:
    """What the matplotlib video draws at one moment of the flow.

    Attributes:
        piece: The piece lit (the box the token is near, or the one it heads for).
        near: The box the token is within ``DOT_R`` of, or None.
        layer: The layer the brace names, or None.
    """

    piece: str
    near: str | None
    layer: int | None


@dataclass(frozen=True)
class TokenLook:
    """How the token looks at one moment.

    Attributes:
        x: Where the token is (data units).
        y: Where the token is.
        seen: How far the dot is out (0 inside a box's margin, 1 well clear of every box).
        tag: How far the label has gone over to the tag beside a box (0 to 1).
        side: How far the label has gone from the dot's left to above it (0 to 1).
        tag_x: The right edge of the tag, or None where there is no box to tag.
        fade: How far the whole token has faded in.
    """

    x: float
    y: float
    seen: float
    tag: float
    side: float
    tag_x: float | None
    fade: float

    @property
    def dot(self):
        """The dot's opacity."""
        return self.seen * self.fade

    @property
    def label(self):
        """The label's opacity: it shows beside the dot or on the tag."""
        return (self.seen + self.tag) * self.fade

    @property
    def backing(self):
        """The opacity of the tag's dark box."""
        return self.tag * self.fade


def clearance(x, y, piece):
    """How far ``(x, y)`` is outside ``piece``'s box (negative inside), along x or y."""
    w, h = SIZE[piece]
    return max(abs(x - CX) - w / 2, abs(y - Y[piece]) - h / 2)


class FlowTimeline:
    """The matplotlib flow's rules, sampled over the beat.

    Attributes:
        path: The token's waypoints, ``Stack.path()``.
        steps: How many steps the path has; waypoint ``k`` is reached at ``k / steps``.
        alphas: The sampled moments, as shares of the beat.
        states: The ``FlowState`` at each of them.
    """

    def __init__(self):
        """Samples the flow."""
        self.path = Stack.path()
        self.steps = len(self.path) - 1
        names = [name for *_, name in self.path]
        self._last_loop = max(k for k, name in enumerate(names) if name == "block")
        self.alphas = np.arange(1, SAMPLES + 1) / SAMPLES
        self.states = [self.state(alpha) for alpha in self.alphas]
        self._dot = _without_blips(np.array([self._raw_dot(a) for a in self.alphas]),
                                   round(BLIP * SAMPLES))

    def state(self, alpha):
        """The ``FlowState`` at ``alpha``, by the matplotlib video's ``_draw_flow``."""
        x, y, heading = locate_in_steps(self.path, alpha)
        near = Stack.box_at(x, y, margin=DOT_R)
        piece = near or heading
        second = alpha * self.steps >= self._last_loop
        layer = 1 + second if piece in (*BLOCK_PIECES, "block") else None
        return FlowState(piece, near, layer)

    def changes(self, field):
        """``[(alpha, before, after)]``: when ``field`` of the state changes, from the start."""
        values = [getattr(state, field) for state in self.states]
        return [(float(a), before, after) for a, before, after in
                zip(self.alphas[1:], values, values[1:], strict=False) if before != after]

    def first(self, field, value):
        """The first moment ``field`` of the state is ``value``, or None."""
        return next((float(a) for a, s in zip(self.alphas, self.states, strict=True)
                     if getattr(s, field) == value), None)

    def token(self, alpha):
        """The ``TokenLook`` at ``alpha``."""
        x, y, _ = locate_in_steps(self.path, alpha)
        seen = float(np.interp(alpha, self.alphas, self._dot))
        nearest = min(SIZE, key=lambda piece: clearance(x, y, piece))
        tag_x = self._tag_x(alpha)
        tag = (1 - seen) * (nearest in TAGGED and tag_x is not None)
        side = min(1.0, abs(x - CX) / SIDE_RAMP)
        return TokenLook(x, y, seen, tag, side, tag_x, min(1.0, alpha / TOKEN_IN))

    def _raw_dot(self, alpha):
        """The dot's opacity by its distance from the nearest box, blips and all."""
        x, y, _ = locate_in_steps(self.path, alpha)
        nearest = min(clearance(x, y, piece) for piece in SIZE)
        return float(np.clip((nearest - DOT_R) / FADE_DISTANCE, 0, 1))

    def _tag_x(self, alpha):
        """Where the tag's right edge is: beside the box left behind, gliding to the next.

        It first goes out to the wider box's side, then along to the next box's, so it never
        cuts across the corner of a box on its way.
        """
        at = float(np.clip(alpha, 0, 1)) * self.steps
        k = min(int(at), self.steps - 1)
        here, there = (_tag_edge(self.path[j][2]) for j in (k, k + 1))
        if here is None or there is None:
            return here if there is None else there
        share, out = ease(at - k), min(here, there)
        if share < 1 / 2:
            return here + ease(2 * share) * (out - here)
        return out + ease(2 * share - 1) * (there - out)


def _tag_edge(piece):
    """The right edge of the tag beside ``piece``'s box, or None if it gets no tag."""
    return CX - SIZE[piece][0] / 2 - TAG_GAP if piece in TAGGED else None


def _without_blips(values, reach):
    """``values`` with every bump narrower than about ``2 · reach`` samples taken out."""
    padded = np.pad(values, reach, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1)
    eroded = np.pad(windows.min(axis=1), reach, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(eroded, 2 * reach + 1).max(axis=1)


class Token(VGroup):
    """The travelling [CLS] token: its dot, its label, and the dark tag the label sits on.

    Attributes:
        dot: The dot.
        label: The "[CLS]" label.
        tag: The tag's dark rounded box.
    """

    def __init__(self, panel):
        """Creates the token at the bottom of the stack, in ``panel`` (the full frame)."""
        beside = pulse(panel, CX, 0, LABEL, DOT_R, LABEL_SIZE, LABEL_LIFT, side="left")
        above = pulse(panel, CX, 0, LABEL, DOT_R, LABEL_SIZE, LABEL_LIFT, side="above")
        tagged = panel.text(CX, 0, LABEL, LABEL_SIZE, INK, weight="bold", ha="right",
                            va="center")
        pad = TAG_PAD * LABEL_SIZE / POINTS_PER_UNIT
        tag = RoundedRectangle(corner_radius=pad, width=tagged.layout_width + 2 * pad,
                               height=_layout_height(panel) + 2 * pad)
        tag.set_fill(to_hex(INK), 0).set_stroke(width=0)
        super().__init__(beside[0].set_z_index(DOT_Z), tag.set_z_index(TAG_Z),
                         beside[1].set_z_index(LABEL_Z))
        self.dot, self.tag, self.label = self.submobjects
        center = beside[0].get_center()
        self._beside = beside[1].get_center() - center
        self._above = above[1].get_center() - center
        self._tagged = tagged.get_center() - panel.point(CX, 0)
        self._tag_shift = np.array([-tagged.layout_width / 2, 0, 0]) - self._tagged
        self._panel = panel

    def show(self, look):
        """Puts the token where ``look`` says, in its look there."""
        point = self._panel.point(look.x, look.y)
        self.dot.move_to(point).set_fill(opacity=look.dot).set_stroke(opacity=look.dot)
        beside = point + self._beside + look.side * (self._above - self._beside)
        tagged = (beside if look.tag_x is None
                  else self._panel.point(look.tag_x, look.y) + self._tagged)
        center = beside + look.tag * (tagged - beside)
        color = np.array(to_rgb(INK)) + look.tag * (np.array(to_rgb(ink_on(INK)))
                                                    - np.array(to_rgb(INK)))
        self.label.move_to(center).set_fill(to_hex(color), opacity=look.label)
        self.tag.move_to(center + self._tag_shift).set_fill(opacity=look.backing)
        return self


def _layout_height(panel):
    """The height matplotlib gives the label's line (what its tag is padded around)."""
    lowest = panel.text(CX, 0, LABEL, LABEL_SIZE, weight="bold", va="top").baselines[0]
    highest = panel.text(CX, 0, LABEL, LABEL_SIZE, weight="bold",
                         va="bottom").baselines[0]
    return highest - lowest
