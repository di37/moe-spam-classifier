"""The three feed-forward layers, one lane each, as ``inference.lanes`` draws them, in Manim.

Every lane has its name, what it is, an arrow into its network and what one token costs it.
The dense lanes have one network, ``d_ff`` or 3 × ``d_ff`` wide; the MoE lane has a router in
front of its experts. While a message streams, the current token's word is in a box at the
start of every lane, and a dot carries the token along each lane: into the dense networks, and
in the MoE lane into the router, then under the experts it does not use into the one it picks.
The networks that work on the token light up. The shapes on screen are recoloured frame by frame
from a ``stream.StreamState``; their places, sizes and colours are the matplotlib lanes'.
"""

import numpy as np
from manim import RIGHT, Create, DrawBorderThenFill, FadeIn, LaggedStart, VGroup
from matplotlib.colors import to_hex, to_rgb

from moe_spam.analysis.benchmark import LAYERS
from moe_spam.viz.canvas import Canvas
from moe_spam.viz.inference.lanes import BLOCK_H, BLOCK_W, BLOCK_X, LANE_Y, LIT, lane_labels
from moe_spam.viz.inference.video import LANES_RECT
from moe_spam.viz.inference_manim.slot import Slot
from moe_spam.viz.inference_manim.stream import ARRIVE, ROUTER_AT
from moe_spam.viz.manim_kit.change import NUDGE
from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT
from moe_spam.viz.manim_kit.layout import stroke_width
from moe_spam.viz.manim_kit.marks import arrow, box, circle, polygon, rect
from moe_spam.viz.manim_kit.stage import window
from moe_spam.viz.motion import locate
from moe_spam.viz.style import AXIS, EXPERT_COLORS, INK, INK_2, MONO, MUTED, SURFACE, ink_on
from moe_spam.viz.video import ease

# where and how inference.lanes draws things, in its 0-100 panel
TEXT_X, TITLE_LIFT, SUBTITLE_LIFT, COST_DROP = 1, 12, 8.6, 9.5
TITLE_SIZE, SUBTITLE_SIZE, COST_SIZE, BLOCK_SIZE, ROUTER_SIZE, WORD_SIZE = 13, 10, 10, 11, 9, 13
ARROW_FROM, ARROW_TO, MOE_ARROW_FROM = 9, 0.5, 14  # the arrows, back from BLOCK_X
ARROW_HEAD, ARROW_LW = 10, 1.0  # annotate's "-|>": its text's size (10 in STYLE), 1 pt
ROUTER_BACK, ROUTER_HALF, ROUTER_GAP, ROUTER_DROP = 5, (2.2, 3.5), 2.4, 5.2
EXPERT_GAP, BLOCK_LW, IDLE_LW, WORKING_LW, ROUTER_LW = 0.4, 1.2, 1.2, 2.0, 1.2
WORD_PAD, WORD_LW = 0.3, 1.5  # the word's "round,pad=0.3" box, in its font size
WORD_BBOX = {"boxstyle": f"round,pad={WORD_PAD}", "facecolor": SURFACE, "edgecolor": AXIS,
             "linewidth": WORD_LW}
# the travelling token: a dot as the other videos' pulse, but smaller to fit between the lanes
DOT_RADIUS, DOT_LW, DOT_Z = 0.5, 1.5, 6
DOT_INSET = 1.5  # a dot ends this far inside its network
HOP = BLOCK_H / 2 + 1.1  # the MoE dot passes this far below the lane, under the experts
HOP_X = BLOCK_X - 1.2  # where it goes down: between the router and the first expert
LANE_START, LANE_SPAN = 0.15, 0.5  # the setup draws lane k in from k × start, over span
PART_LAG = 0.2  # a lane's network, or each expert, starts drawing this much after the last
MEASURE_Y = 50  # where the word boxes are measured (any height will do)
PANEL_LIMITS = (0, 100)  # the lanes' panel runs 0-100 both ways


def mix(color, other, amount):
    """``amount`` of the way from ``color`` to ``other`` (hex)."""
    a, b = np.array(to_rgb(color)), np.array(to_rgb(other))
    return to_hex(a + (b - a) * float(np.clip(amount, 0, 1)))


def expert_color(e):
    """Expert ``e``'s colour."""
    return EXPERT_COLORS[e % len(EXPERT_COLORS)]


def cost_line(costs, layer):
    """What one token costs ``layer``, as ``inference.lanes.Lanes`` writes it."""
    macs = costs[layer].macs_per_token
    if layer != "moe":
        return f"per token: {macs:,} multiply-adds"
    one_expert = costs["dense"].macs_per_token
    return (f"per token: {one_expert:,} + {macs - one_expert} for the router = {macs:,} "
            f"multiply-adds")


def word_boxes(words):
    """``{word: (left, right, bottom, top)}``: its box, in inches from its anchor, as drawn."""
    with Canvas() as canvas:
        ax = canvas.axes(LANES_RECT)
        ax.set_xlim(*PANEL_LIMITS)
        ax.set_ylim(*PANEL_LIMITS)
        texts = [ax.text(TEXT_X, MEASURE_Y, word, family=MONO, fontsize=WORD_SIZE, va="center",
                         bbox=WORD_BBOX) for word in sorted(set(words))]
        canvas.figure.draw_without_rendering()
        x, y = ax.transData.transform((TEXT_X, MEASURE_Y))
        dpi = canvas.figure.dpi
        boxes = {}
        for t in texts:
            e = t.get_bbox_patch().get_window_extent()
            boxes[t.get_text()] = ((e.x0 - x) / dpi, (e.x1 - x) / dpi, (e.y0 - y) / dpi,
                                   (e.y1 - y) / dpi)
    return boxes


class Lanes:
    """The three lanes on screen, and the moves that bring them in and light them up.

    Attributes:
        panel: The lanes' panel (a ``Panel``, 0-100 both ways).
        words: The streamed tokens.
        choices: The expert the router picks for each token.
        static: The shapes that never change: names, arrows, costs, the router's label.
        blocks: ``{layer: (box, label)}`` of the two dense networks.
        router: The router's diamond.
        experts: ``(box, idle label, working label)`` of each expert.
        dots: ``{layer: dot}``: the token travelling along each lane.
        slots: ``{layer: (box, even tokens' word, odd tokens' word)}``: the word box.
        dot_radius: The dots' radius, in x data units.
    """

    def __init__(self, panel, costs, d_ff, n_experts, words, choices):
        """Creates the lanes of these layers, for this message and its routing."""
        self.panel, self.words, self.choices = panel, tuple(words), tuple(choices)
        self.dot_radius = DOT_RADIUS
        labels = lane_labels(d_ff, n_experts)
        self.static = {layer: self._names(layer, labels[layer], costs) for layer in LAYERS}
        self.blocks = {layer: self._block(layer, networks * d_ff, networks) for layer, networks in
                       (("dense", 1), ("wide", n_experts))}
        self.router = self._router()
        self.experts = [self._expert(e) for e in range(n_experts)]
        self.dots = {layer: circle(panel, BLOCK_X, LANE_Y[layer], DOT_RADIUS, INK, SURFACE,
                                   DOT_LW).set_opacity(0).set_z_index(DOT_Z) for layer in LAYERS}
        self.slots = {layer: (Slot(), Slot(), Slot()) for layer in LAYERS}
        self._boxes, self._looks = word_boxes(self.words), {}

    def shapes(self):
        """Every shape the lanes put on screen."""
        return [*self.static.values(), *(s for pair in self.blocks.values() for s in pair),
                self.router, *(s for parts in self.experts for s in parts),
                *self.dots.values(), *(s for pair in self.slots.values() for s in pair)]

    def lit_shapes(self):
        """The shapes that light up."""
        return [*(s for pair in self.blocks.values() for s in pair), self.router,
                *(s for parts in self.experts for s in parts)]

    def streaming(self):
        """The shapes that come on screen as the stream starts (all unseen until it lights)."""
        return [*self.dots.values(), *(s for pair in self.slots.values() for s in pair),
                *(working for _, _, working in self.experts)]

    def appear(self):
        """The moves that draw the lanes in, one after the other, over the setup scene."""
        moves = []
        for k, layer in enumerate(LAYERS):
            start, half, quarter = LANE_START * k, LANE_SPAN / 2, LANE_SPAN / 4
            parts = (self._moe_parts() if layer == "moe" else
                     [DrawBorderThenFill(self.blocks[layer][0]), FadeIn(self.blocks[layer][1])])
            names = self.static[layer]
            moves += [window(FadeIn(names[:2], shift=RIGHT * NUDGE), start, start + half),
                      window(Create(names[2]), start + quarter, start + half),
                      window(LaggedStart(*parts, lag_ratio=PART_LAG), start + quarter,
                             start + LANE_SPAN),
                      window(FadeIn(names[3:]), start + half, start + LANE_SPAN)]
        return moves

    def _moe_parts(self):
        return [DrawBorderThenFill(self.router),
                *(DrawBorderThenFill(shape) for shape, _, _ in self.experts),
                FadeIn(VGroup(*(idle for _, idle, _ in self.experts)))]

    def show(self, state):
        """Gives the lanes their look in ``state`` (a ``StreamState``)."""
        expert = self.choices[state.token]
        edge = mix(AXIS, INK, state.lit)
        for layer, (frame, *texts) in self.slots.items():
            self._frame(frame, layer, state.words, edge)
            for parity, slot in enumerate(texts):
                token, strength = next(((t, w) for t, w in state.words if t % 2 == parity),
                                       (None, 0.0))
                self._text(slot, layer, token, strength)
        self._dots(state, expert)
        self.show_layers(state.lit, state.router, expert)

    def show_layers(self, lit, router, expert):
        """Lights the dense networks and ``expert`` this much, and the router ``router`` much.

        An expert's "(idle)" label fades out before its working label fades in, so the two
        are never drawn over each other.
        """
        for shape, label in self.blocks.values():
            shape.set_fill(mix(SURFACE, LIT, lit))
            label.set_fill(mix(INK, ink_on(LIT), lit))
        self.router.set_fill(mix(SURFACE, expert_color(expert), router))
        for e, (shape, idle, working) in enumerate(self.experts):
            level = lit if e == expert else 0.0
            shape.set_fill(mix(SURFACE, expert_color(e), level))
            shape.set_stroke(width=stroke_width(IDLE_LW + (WORKING_LW - IDLE_LW) * level))
            idle.set_opacity(float(np.clip(1 - 2 * level, 0, 1)))
            working.set_opacity(float(np.clip(2 * level - 1, 0, 1)))

    def dot_track(self, layer, expert, samples=200):
        """Where the dot of ``layer`` goes on its way to ``expert``: data ``(x, y)`` points."""
        return [self._dot_at(layer, expert, frac) for frac in np.linspace(0, ARRIVE, samples)]

    def _frame(self, slot, layer, words, edge):
        """The word box: as wide as the words' boxes, weighed by how strongly each is drawn."""
        strength = sum(w for _, w in words)
        if strength <= 0:
            slot.empty()
            return
        extents = sum(np.array(self._boxes[self.words[t]]) * w for t, w in words) / strength
        slot.hold((tuple(extents), edge), self._box, layer, extents, edge)
        slot.set_opacity(strength)

    def _box(self, layer, extents, edge):
        """The word box at ``extents`` (inches from the word's anchor), edged in ``edge``."""
        p, y = self.panel, LANE_Y[layer]
        left, right, bottom, top = extents
        units = p.dx(1), p.dy(1)  # inches per data unit, across and up
        corner = WORD_PAD * WORD_SIZE / POINTS_PER_UNIT / units[1]  # box() takes the smaller
        return box(p, TEXT_X + left / units[0], TEXT_X + right / units[0], y + bottom / units[1],
                   y + top / units[1], corner, SURFACE, edge, WORD_LW)

    def _text(self, slot, layer, token, strength):
        """Shows ``token``'s word in ``slot``, ``strength`` strongly (nothing if 0 or None)."""
        if token is None or strength <= 0:
            slot.empty()
            return
        slot.hold(token, self._word_copy, layer, token)
        slot.set_opacity(strength)

    def _word_copy(self, layer, token):
        """A copy of token ``token``'s word in ``layer`` (the word itself stays as built)."""
        key = (layer, token)
        if key not in self._looks:
            self._looks[key] = self.panel.text(TEXT_X, LANE_Y[layer], self.words[token],
                                               WORD_SIZE, INK, family=MONO, va="center")
        return self._looks[key].copy()

    def _dots(self, state, expert):
        for layer, dot in self.dots.items():
            if state.dot is None:
                dot.set_opacity(0)
                continue
            x, y = self._dot_at(layer, expert, state.dot)
            dot.move_to(self.panel.point(x, y))
            fill = mix(INK, expert_color(expert), state.router) if layer == "moe" else INK
            dot.set_fill(fill, opacity=state.dot_opacity).set_stroke(opacity=state.dot_opacity)

    def _dot_at(self, layer, expert, frac):
        """The dot's data ``(x, y)`` at ``frac`` of its token's turn."""
        legs = self._legs(layer, expert)
        waypoints, start, end = next((leg for leg in legs if frac <= leg[2]), legs[-1])
        x, y, _ = locate(waypoints, ease((frac - start) / (end - start)))
        return x, y

    def _legs(self, layer, expert):
        """``(waypoints, start, end)`` of each leg of the dot's way, in shares of a turn."""
        y = LANE_Y[layer]
        if layer != "moe":
            return [(((BLOCK_X - ARROW_FROM, y, None), (BLOCK_X + DOT_INSET, y, None)), 0.0,
                     ARRIVE)]
        rx, cx = BLOCK_X - ROUTER_BACK, BLOCK_X + (expert + 0.5) * BLOCK_W
        return [(((BLOCK_X - MOE_ARROW_FROM, y, None), (rx, y, None)), 0.0, ROUTER_AT),
                (((rx, y, None), (rx + ROUTER_HALF[0], y, None), (HOP_X, y - HOP, None),
                  (cx, y - HOP, None), (cx, y - BLOCK_H / 2 + DOT_INSET, None)), ROUTER_AT,
                 ARRIVE)]

    def _names(self, layer, label, costs):
        """``VGroup(title, subtitle, arrow, cost)`` of a lane."""
        p, y = self.panel, LANE_Y[layer]
        title, subtitle, _ = label
        start = BLOCK_X - (MOE_ARROW_FROM if layer == "moe" else ARROW_FROM)
        end = BLOCK_X - ROUTER_BACK - ROUTER_GAP if layer == "moe" else BLOCK_X - ARROW_TO
        return VGroup(
            p.text(TEXT_X, y + TITLE_LIFT, title, TITLE_SIZE, INK, weight="bold", va="center"),
            p.text(TEXT_X, y + SUBTITLE_LIFT, subtitle, SUBTITLE_SIZE, INK_2, va="center"),
            arrow(p, [(start, y), (end, y)], ARROW_HEAD, MUTED, ARROW_LW),
            p.text(BLOCK_X, y - COST_DROP, cost_line(costs, layer), COST_SIZE, INK_2,
                   va="center"),
            *([p.text(BLOCK_X - ROUTER_BACK, y - ROUTER_DROP, "router", ROUTER_SIZE, INK_2,
                      ha="center")] if layer == "moe" else []))

    def _block(self, layer, wide, networks):
        y = LANE_Y[layer]
        return (rect(self.panel, BLOCK_X, y - BLOCK_H / 2, BLOCK_W * networks, BLOCK_H, SURFACE,
                     AXIS, BLOCK_LW),
                self.panel.text(BLOCK_X + BLOCK_W * networks / 2, y, f"{wide} wide", BLOCK_SIZE,
                                INK, ha="center", va="center"))

    def _router(self):
        rx, y, (w, h) = BLOCK_X - ROUTER_BACK, LANE_Y["moe"], ROUTER_HALF
        return polygon(self.panel, [(rx - w, y), (rx, y + h), (rx + w, y), (rx, y - h)], SURFACE,
                       INK, ROUTER_LW)

    def _expert(self, e):
        y, color = LANE_Y["moe"], expert_color(e)
        x, width = BLOCK_X + e * BLOCK_W + EXPERT_GAP, BLOCK_W - 2 * EXPERT_GAP
        middle = (x + width / 2, y)
        return (rect(self.panel, x, y - BLOCK_H / 2, width, BLOCK_H, SURFACE, color, IDLE_LW),
                self.panel.text(*middle, f"expert {e + 1}  (idle)", BLOCK_SIZE, INK, ha="center",
                                va="center"),
                self.panel.text(*middle, f"expert {e + 1}", BLOCK_SIZE, ink_on(color),
                                ha="center", va="center").set_opacity(0))
