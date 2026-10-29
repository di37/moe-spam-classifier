"""The block on the left: the tokens, self-attention, and the FFN that grows and splits.

It is drawn as ``why_moe.diagram.draw_block`` draws it, on the full-frame panel, and it is one
set of shapes for the whole video. The first scene draws the dense block in from the tokens
up. Then the FFN's box itself turns into the 3× wider one, and the wide box is cut into three
that move apart, take their colours and become the experts, while the arrow into the FFN
shrinks to make room for the router. The router's choices are ``routing``'s.
"""

from manim import UP, Create, FadeIn, GrowFromCenter, LaggedStart, Transform, VGroup
from manim.utils.rate_functions import smoothstep

from moe_spam.viz.manim_kit.change import NUDGE
from moe_spam.viz.manim_kit.marks import box as rounded
from moe_spam.viz.manim_kit.marks import polygon
from moe_spam.viz.manim_kit.shapes import BOX_Z, TEXT_Z, arrow, box, line
from moe_spam.viz.manim_kit.stage import FadeAway, window
from moe_spam.viz.style import EXPERT_COLORS, INK, INK_2, MUTED, SURFACE, blend
from moe_spam.viz.why_moe.diagram import (
    ATTN_Y,
    CHIP_Y,
    CX,
    DENSE_W,
    EXPERT_W,
    FFN_H,
    FFN_Y,
    GAP,
    JOIN_Y,
    OUT_Y,
    ROUTER_Y,
    expert_x,
)
from moe_spam.viz.why_moe_manim.measure import chip_boxes, chip_rounding

# draw_block's sizes and styles, which it writes inline
ATTN_W, ATTN_H = 30.0, 4.0  # the self-attention box
CHIP_SIZE, OUT_SIZE, ROUTER_SIZE = 10, 10.5, 9.5  # font sizes
CHIP_LIFT, ATTN_GAP, OUT_GAP = 1.6, 2.0, 1.0  # the arrow up from the chips, and the one out
CHIP_LW, ROUTED_LW, CHIP_FILL = 0.8, 1.4, 0.3  # a chip's edge, plain and routed; routed fill
ROUTER_HALF, ROUTER_LW = 2.6, 1.4  # the router's diamond
EXPERT_FILL = 0.35  # an expert's colour over the surface, once the FFN is split
LIT_LW, UNLIT_LW = 1.6, 1.0  # a router line with tokens on it, and one without

BUILD = {"chips": (0.0, 0.14), "chip arrow": (0.1, 0.18), "attention": (0.14, 0.24),
         "in arrow": (0.22, 0.3), "ffn": (0.26, 0.4), "out arrow": (0.36, 0.44),
         "out text": (0.4, 0.5)}  # the first scene: the dense block, from the tokens up
RELABEL = (0.7, 0.9)  # the wide scene: the hidden width changes once the box is nearly wide
CUT, SPLIT, ROUTER_IN = 0.24, 0.4, 0.15  # the MoE scene: cut, gaps open, router grows in
NAMED = (0.2, 0.32)  # the experts' names come in as the cut pieces finish tiling the box


def ffn_label(d_model, hidden):
    """The label of an FFN of hidden width ``hidden``, as ``draw_block`` writes it."""
    return f"FFN\n{d_model} → {hidden} → {d_model}"


def expert_label(e, d_model, d_ff, tally=None):
    """Expert ``e``'s label; ``tally`` = ``(tokens it got, tokens routed)`` adds a line."""
    words = f"expert {e + 1}\n{d_model} → {d_ff} → {d_model}"
    return words if tally is None else f"{words}\n{tally[0]} of {tally[1]} tokens"


def stack(mob, n):
    """Turns ``mob`` (on screen, between beats) into ``n`` copies of itself, one on another.

    It looks the same. A ``Transform`` of one shape into ``n`` adds the missing ``n - 1`` as
    faded copies, which would show through; stacked copies are all solid from the start.
    """
    mob.push_self_into_submobjects()
    mob.add(*(mob.submobjects[0].copy() for _ in range(n - 1)))


class Chip(VGroup):
    """One token's chip under the block.

    Attributes:
        box: Its rounded box.
        word: The token, written in the box.
        expert: The expert the trained router sends it to.
        extent: ``(x0, x1, y0, y1)`` of the box, in data units.
    """

    def __init__(self, box_, word, expert, extent):
        super().__init__(box_, word)
        self.box, self.word, self.expert, self.extent = box_, word, expert, extent


class Block:
    """The block's shapes on screen, and the moves of the scenes that change it.

    Attributes:
        panel: The full-frame panel (160 × 90).
        story: The ``WhyMoeStory``.
        chips: The token chips (``Chip``), left to right.
        ffn: The FFN's box; once split, its three submobjects are the experts' boxes.
        labels: What is written in the FFN or the experts now.
        routes: The router's line to each expert (once split).
        parts: Every other shape of the block on screen, by name.
    """

    def __init__(self, panel, story, chips):
        """Builds the dense block of ``story``; ``chips`` are ``(word, x, expert)``."""
        self.panel, self.story = panel, story
        self.chips = [self.chip(chip, extent, routed=False) for chip, extent in
                      zip(chips, chip_boxes(chips, CHIP_Y, CHIP_SIZE), strict=True)]
        self.ffn, words = box(panel, CX, FFN_Y, DENSE_W, FFN_H,
                              ffn_label(story.d_model, story.d_ff))
        self.labels = list(words.lines)
        self.routes = []
        self.parts = {
            "chip arrow": arrow(panel, (CX, CHIP_Y + CHIP_LIFT), (CX, ATTN_Y - ATTN_GAP)),
            "attention": box(panel, CX, ATTN_Y, ATTN_W, ATTN_H, "Self-attention", fill=INK_2),
            "in arrow": arrow(panel, (CX, ATTN_Y + ATTN_H / 2), (CX, FFN_Y - FFN_H / 2)),
            "out arrow": arrow(panel, (CX, FFN_Y + FFN_H / 2), (CX, OUT_Y - OUT_GAP)),
            "out text": panel.text(CX, OUT_Y, "to the next block", OUT_SIZE, INK_2,
                                   ha="center", va="center")}

    def shown(self):
        """The block's shapes on screen now."""
        return [*self.chips, self.ffn, *self.labels, *self.routes, *self.parts.values()]

    def chip(self, chip, extent, routed):
        """The ``Chip`` of ``(word, x, expert)`` in the box ``extent``, plain or routed."""
        word, x, expert = chip
        words = self.panel.text(x, CHIP_Y, word, CHIP_SIZE, INK, ha="center", va="center")
        return Chip(self.chip_box(extent, expert, routed), words.set_z_index(TEXT_Z), expert,
                    extent)

    def chip_box(self, extent, expert, routed):
        """A chip's box: outlined in grey, or in ``expert``'s colour once it is routed."""
        x0, x1, y0, y1 = extent
        color = EXPERT_COLORS[expert]
        shape = rounded(self.panel, x0, x1, y0, y1, chip_rounding(self.panel, CHIP_SIZE),
                        blend(color, CHIP_FILL) if routed else SURFACE,
                        color if routed else INK_2, ROUTED_LW if routed else CHIP_LW)
        return shape.set_z_index(TEXT_Z)  # drawn with its word, as matplotlib draws a bbox

    def build(self):
        """The first scene: the dense block is drawn in, from the tokens up."""
        p = self.parts
        return [window(LaggedStart(*(FadeIn(c, shift=UP * NUDGE) for c in self.chips),
                                   lag_ratio=0.2), *BUILD["chips"]),
                window(Create(p["chip arrow"]), *BUILD["chip arrow"]),
                window(FadeIn(p["attention"], shift=UP * NUDGE), *BUILD["attention"]),
                window(Create(p["in arrow"]), *BUILD["in arrow"]),
                window(Create(self.ffn), *BUILD["ffn"]),
                window(FadeIn(VGroup(*self.labels), shift=UP * NUDGE), *BUILD["ffn"]),
                window(Create(p["out arrow"]), *BUILD["out arrow"]),
                window(FadeIn(p["out text"], shift=UP * NUDGE), *BUILD["out text"])]

    def widen(self):
        """The wide scene: the FFN's box widens to ``n_experts`` times, over the whole beat.

        Its hidden width is only ever shown at its real values: the old one fades into the
        new one near the end, rather than counting through widths that are not there.
        """
        s = self.story
        wide, words = box(self.panel, CX, FFN_Y, s.n_experts * (EXPERT_W + GAP), FFN_H,
                          ffn_label(s.d_model, s.n_experts * s.d_ff))
        old, new = self.labels[1], words.lines[1]
        self.labels = [self.labels[0], new]
        return [window(Transform(self.ffn, wide, rate_func=smoothstep), 0, 1),
                window(FadeAway(old), *RELABEL), window(FadeIn(new), *RELABEL)]

    def split(self, fade):
        """The MoE scene's first part: the wide FFN is cut into experts, and a router comes in.

        Args:
            fade: The share of the beat the change from the last scene takes.
        """
        n = self.story.n_experts
        cut = [self.expert(e, EXPERT_W + GAP, 0.0)[0] for e in range(n)]
        experts = [self.expert(e, EXPERT_W, EXPERT_FILL) for e in range(n)]
        router = self.router()
        self.routes = [self.route(e, lit=False) for e in range(n)]
        joins = VGroup(*(line(self.panel, [(expert_x(e, n), FFN_Y + FFN_H / 2), (CX, JOIN_Y)])
                         for e in range(n)))
        short_in = arrow(self.panel, (CX, ATTN_Y + ATTN_H / 2), (CX, ROUTER_Y - ROUTER_HALF))
        short_out = arrow(self.panel, (CX, JOIN_Y), (CX, OUT_Y - OUT_GAP))
        old, self.labels = self.labels, [words for _, words in experts]
        self.parts.update(router=router, joins=joins)
        p = self.parts
        stack(self.ffn, n)  # one solid copy per expert, so all three cut pieces are opaque
        return [window(Transform(self.ffn, VGroup(*cut), rate_func=smoothstep), fade / 2, CUT),
                window(Transform(self.ffn, VGroup(*(b for b, _ in experts)),
                                 rate_func=smoothstep), CUT, SPLIT),
                window(FadeAway(VGroup(*old)), 0, fade / 2),
                window(FadeIn(VGroup(*self.labels)), *NAMED),
                window(Transform(p["in arrow"], short_in), fade / 2, CUT),
                window(Transform(p["out arrow"], short_out), fade / 2, CUT),
                window(GrowFromCenter(router), ROUTER_IN, SPLIT),
                window(Create(VGroup(*self.routes)), CUT, SPLIT),
                window(Create(joins), CUT, SPLIT)]

    def expert(self, e, width, fill):
        """Expert ``e``'s box ``width`` wide, ``fill`` of its colour, and its two-line label."""
        s = self.story
        return box(self.panel, expert_x(e, s.n_experts), FFN_Y, width, FFN_H,
                   expert_label(e, s.d_model, s.d_ff), fill=blend(EXPERT_COLORS[e], fill))

    def router(self):
        """The router's diamond and its name."""
        h = ROUTER_HALF
        diamond = polygon(self.panel, [(CX - h, ROUTER_Y), (CX, ROUTER_Y + h),
                                       (CX + h, ROUTER_Y), (CX, ROUTER_Y - h)],
                          SURFACE, INK, ROUTER_LW).set_z_index(BOX_Z)
        name = self.panel.text(CX, ROUTER_Y, "router", ROUTER_SIZE, INK, ha="center",
                               va="center").set_z_index(TEXT_Z)
        return VGroup(diamond, name)

    def route(self, e, lit):
        """The router's line to expert ``e``: in its colour once tokens go that way."""
        end = (expert_x(e, self.story.n_experts), FFN_Y - FFN_H / 2)
        return line(self.panel, [(CX, ROUTER_Y + ROUTER_HALF), end],
                    color=EXPERT_COLORS[e] if lit else MUTED, lw=LIT_LW if lit else UNLIT_LW)
