"""The trained router's choices, one token after another, as the MoE scene shows them.

The matplotlib scene colours one more chip at a time (``routed`` grows from 0.35 to 0.95 of
the beat, eased) and counts each expert's tokens so far. Here each token also travels: a dot
leaves its chip, goes up through self-attention to the router, takes its expert's colour
there and runs along the router's line to the expert. As it arrives, its chip takes the
expert's colour, the line lights up if it is that expert's first token, and every expert's
count moves on by one token. Each count is one of the real counts after that many tokens.
"""

import math

import numpy as np
from manim import FadeIn, Succession, Transform, UpdateFromAlphaFunc, VGroup, VMobject

from moe_spam.viz.manim_kit.marks import circle
from moe_spam.viz.manim_kit.shapes import PULSE_RADIUS, PULSE_Z, box
from moe_spam.viz.manim_kit.stage import FadeAway, window
from moe_spam.viz.style import EXPERT_COLORS, INK, SURFACE, blend
from moe_spam.viz.why_moe.diagram import ATTN_Y, CX, EXPERT_W, FFN_H, FFN_Y, ROUTER_Y, expert_x
from moe_spam.viz.why_moe_manim.block import ATTN_H, EXPERT_FILL, expert_label

ROUTED_FROM, ROUTED_OVER = 0.35, 0.6  # mirrors the video: ease((t - 0.35) / 0.6) of the chips
TRAVEL, LIGHT, DOT_FADE = 0.12, 0.04, 0.04  # shares of the beat: the trip, the arrival, the fade
APPEAR = 0.15  # the share of its trip a dot takes to come out of its chip
DOT_LW = 1.5  # the dot's rim, as the travelling token's


def unease(share):
    """The inverse of ``video.ease``: where on ``[0, 1]`` the smoothstep reaches ``share``."""
    return 0.5 - math.sin(math.asin(1 - 2 * share) / 3)


def arrival(k, n):
    """The share of the beat at which the ``k``-th of ``n`` chips is routed (``k`` from 1)."""
    return ROUTED_FROM + ROUTED_OVER * unease(k / n)


def route(block):
    """The moves that send ``block``'s chips to their experts; updates what it shows."""
    moves, counts, tallies = [], [0] * block.story.n_experts, []
    for k, chip in enumerate(block.chips, 1):
        at, e = arrival(k, len(block.chips)), chip.expert
        moves += [travel(block, chip, at),
                  window(Transform(chip.box, block.chip_box(chip.extent, e, routed=True)),
                         at - LIGHT, at)]
        if not counts[e]:
            moves.append(window(Transform(block.routes[e], block.route(e, lit=True)),
                                at - LIGHT, at))
        counts[e] += 1
        recount, tallies = _recount(block, counts, k, tallies, at)
        moves += recount
    block.labels += tallies
    return moves


def _recount(block, counts, k, tallies, at):
    """Every expert's count after ``k`` tokens: the old counts fade into the new ones.

    The first count adds a line to each label, so its two lines move up to make room.

    Returns:
        ``(moves, the new count lines)``.
    """
    s, moves = block.story, []
    labels = [box(block.panel, expert_x(e, s.n_experts), FFN_Y, EXPERT_W, FFN_H,
                  expert_label(e, s.d_model, s.d_ff, (c, k)),
                  fill=blend(EXPERT_COLORS[e], EXPERT_FILL))[1] for e, c in enumerate(counts)]
    if tallies:
        moves.append(window(FadeAway(VGroup(*tallies)), at - LIGHT, at))
    else:
        moves += [window(Transform(head, VGroup(*label.lines[:2])), at - LIGHT, at)
                  for head, label in zip(block.labels, labels, strict=True)]
    new = [label.lines[2] for label in labels]
    moves.append(window(FadeIn(VGroup(*new)), at - LIGHT, at))
    return moves, new


def travel(block, chip, at):
    """A dot from ``chip`` up through the router to its expert, arriving at ``at``."""
    panel, e = block.panel, chip.expert
    x0, x1, _, y1 = chip.extent
    stops = [panel.point(x, y) for x, y in
             (((x0 + x1) / 2, y1), (CX, ATTN_Y - ATTN_H / 2), (CX, ROUTER_Y),
              (expert_x(e, block.story.n_experts), FFN_Y - FFN_H / 2))]
    track = VMobject().set_points_as_corners(stops)
    legs = np.linalg.norm(np.diff(stops, axis=0), axis=1)
    at_router = legs[:2].sum() / legs.sum()
    dot = circle(panel, x0, y1, PULSE_RADIUS, INK, SURFACE, DOT_LW).set_z_index(PULSE_Z)
    color = EXPERT_COLORS[e]

    def move(mob, alpha):
        opacity = min(1.0, alpha / APPEAR)
        mob.move_to(track.point_from_proportion(alpha))
        mob.set_fill(color if alpha >= at_router else INK, opacity=opacity)
        mob.set_stroke(opacity=opacity)

    trip = Succession(UpdateFromAlphaFunc(dot.set_opacity(0), move, run_time=TRAVEL),
                      FadeAway(dot, run_time=DOT_FADE))
    return window(trip, at - TRAVEL, min(1.0, at + DOT_FADE), adding=[dot])
