"""The router's softmax, the argmax and the scaled output, drawn with one token's numbers.

They are drawn as ``router_panels`` draws them. Each function returns an ``Act``: what its
scene puts on screen and the animations of its beat, timed in fractions of the beat after the
scene's change (``fade``). The places are the matplotlib panels' own, in the detail panel's
100 × 25 box.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from manim import LEFT, Create, FadeIn, GrowFromEdge, LaggedStart, Transform, VGroup

from moe_spam.viz.how_it_works.router_panels import BAR_LENGTH, BAR_X, CELL, SCORES_SHARE, STRIP_X
from moe_spam.viz.how_it_works.router_panels import LEFT as DRAW_X
from moe_spam.viz.how_it_works.script import W_ROUTER
from moe_spam.viz.manim_kit.change import NUDGE
from moe_spam.viz.manim_kit.marks import arrow, box, cells, rect
from moe_spam.viz.manim_kit.stage import FadeAway, window
from moe_spam.viz.style import EXPERT_COLORS, INK, INK_2, MONO, MUTED, blend, ink_on

# where router_panels puts things, in the detail panel's data units
X_LABEL_Y, STRIP_Y, STRIP_H, X_NOTE_Y, W_NOTE_Y = 21.7, 21.0, 1.4, 23.4, 18.9
ROW_TOP, ROW_PITCH, LABEL_LIFT, SCORE_GAP, PAD = 16.4, 2.0, 0.7, 1.0, 0.2
NOTE_Y, BAR_TOP, BAR_PITCH, BAR_H, VALUE_GAP = 9.6, 6.8, 2.5, 1.6, 0.8
CARD_X, CARD_W, CARD_H, CARD_TOP, CARD_PITCH = 80, 18, 4.0, 17.5, 5.2
CARD_NAME_LIFT, CARD_STATUS_LIFT, CARD_ROUND, CARD_FADE = 2.6, 1.1, 0.5, 0.15
POINTER_START, POINTER_END, POINTER_HEAD = (4.5, 0.8), (79.5, 2.0), 16
GRID_PITCH, GRID_Y, GRID_SIZE, GRID_LABEL_Y = 16.5, 8.0, 9.6, 6.6
HEADING_Y, STEP_ARROW, STEP_LABEL_Y, STEP_Y, RESIDUAL_Y = 21.5, (6.4, 0.5), 13.9, 12.8, 2.4
NOTE_SIZE, ROW_SIZE, SCORE_SIZE = 10.5, 11, 13
OVERLAY_Z = 1  # outlines drawn over the cells and bars they frame
INTRO = 0.1  # how long a scene's first shapes take to fade in
GRID_STRETCH = 1.1  # the scale scene's grids are all in by 1 / this of the beat
RESIDUAL_AT = 0.9  # the residual note comes in at the end of the scale scene


@dataclass
class Act:
    """What one scene draws.

    Attributes:
        shown: The shapes it leaves on screen (the next scene takes them away).
        moves: The animations of its beat.
        named: Shapes the video keeps a hand on, by name.
    """

    shown: list
    moves: list
    named: dict = field(default_factory=dict)


def softmax(panel, step, fade):
    """Each row of ``W_router`` scores one expert against ``x``, then softmax gives ``p``."""
    n, start = len(step.x), fade + INTRO
    x_part = VGroup(
        panel.text(DRAW_X, X_LABEL_Y, "$x$", 18, INK, va="center"),
        cells(panel, STRIP_X, STRIP_Y, step.x, CELL, STRIP_H, n, np.abs(step.x).max()),
        panel.text(STRIP_X, X_NOTE_Y, f"the token “{step.word}” after self-attention: {n} "
                   f"numbers", NOTE_SIZE, INK_2, va="center"),
        panel.text(STRIP_X, W_NOTE_Y, f"{W_ROUTER}: one row of weights per expert", NOTE_SIZE,
                   INK_2, va="center"))
    rows, scores, frames = [], [], []
    for e, (row, color) in enumerate(zip(step.weights, EXPERT_COLORS, strict=True)):
        y = ROW_TOP - ROW_PITCH * e
        rows.append(VGroup(
            panel.text(DRAW_X, y + LABEL_LIFT, f"expert {e + 1}", ROW_SIZE, color, weight="bold",
                       va="center"),
            cells(panel, STRIP_X, y, row, CELL, STRIP_H, len(row), np.abs(step.weights).max())))
        scores.append(panel.text(STRIP_X + CELL * n + SCORE_GAP, y + LABEL_LIFT,
                                 rf"$w_{e + 1} \cdot x = {step.logits[e]:+.2f}$", SCORE_SIZE,
                                 INK, va="center"))
        frames.append(rect(panel, STRIP_X - PAD, y - PAD, CELL * n + 2 * PAD, STRIP_H + 2 * PAD,
                           None, INK, 1.6).set_z_index(OVERLAY_Z))
    highlight, bars = frames[0].copy(), probability_bars(panel, step.probs)
    note = panel.text(DRAW_X, NOTE_Y, "softmax of the 3 scores:", NOTE_SIZE, INK_2, va="center")
    each = (SCORES_SHARE - start) / len(rows)  # the scores, one row at a time
    moves = [window(LaggedStart(FadeIn(x_part), *map(FadeIn, rows), lag_ratio=0.3), fade / 2,
                    start),
             window(Create(highlight), start, start + each / 4),
             window(FadeAway(highlight), SCORES_SHARE - each / 4, SCORES_SHARE)]
    for e, score in enumerate(scores):
        row_start = start + e * each
        moves.append(window(FadeIn(score, shift=LEFT * NUDGE), row_start + each / 2,
                            row_start + each))
        if e + 1 < len(frames):  # the multiplication moves on to the next row
            moves.append(window(Transform(highlight, frames[e + 1]), row_start + 3 * each / 4,
                                row_start + each))
    moves += [window(FadeIn(note), SCORES_SHARE, SCORES_SHARE + INTRO),
              *bars.grow(SCORES_SHARE, 1 - INTRO)]
    return Act([x_part, *rows, *scores, note, bars], moves, {"bars": bars})


SOFTMAX_VALUES = ((SCORES_SHARE - INTRO / 2, SCORES_SHARE + INTRO), (1 - 1.5 * INTRO, 1.0))


class Bars(VGroup):
    """The router's probabilities, one bar per expert (``draw_bars``).

    Attributes:
        labels: ``p_1``... beside the bars.
        bars: The bars, ``BAR_LENGTH × p`` long.
        values: The probabilities, at the end of each bar.
    """

    def __init__(self, labels, bars, values):
        super().__init__(*labels, *bars, *values)
        self.labels, self.bars, self.values = list(labels), list(bars), list(values)

    def grow(self, start, end):
        """The bars growing from their left ends, labels first and values at full length."""
        return [window(FadeIn(VGroup(*self.labels)), start, start + INTRO),
                window(LaggedStart(*(GrowFromEdge(bar, LEFT) for bar in self.bars),
                                   lag_ratio=0.15), start, end),
                window(FadeIn(VGroup(*self.values)), end - INTRO, end)]


def bar_y(e):
    """The bottom of expert ``e``'s probability bar."""
    return BAR_TOP - BAR_PITCH * e


def probability_bars(panel, probs):
    """The ``Bars`` of ``probs``, as ``router_panels.draw_bars`` draws them at full length."""
    labels, bars, values = [], [], []
    for e, (p, color) in enumerate(zip(probs, EXPERT_COLORS, strict=True)):
        y = bar_y(e)
        labels.append(panel.text(DRAW_X, y + BAR_H / 2, f"$p_{e + 1}$", 16, color, va="center"))
        bars.append(rect(panel, BAR_X, y, BAR_LENGTH * p, BAR_H, color))
        values.append(panel.text(BAR_X + BAR_LENGTH * p + VALUE_GAP, y + BAR_H / 2, f"{p:.2f}",
                                 ROW_SIZE, INK, family=MONO, va="center"))
    return Bars(labels, bars, values)


def argmax(panel, step, d_ff, fade, bars):
    """``i = argmax p``: the top bar's expert runs on the token; the others do no work."""
    i, work = step.expert, 2 * len(step.x) * d_ff
    note = panel.text(DRAW_X, NOTE_Y, "the router's probabilities", NOTE_SIZE, INK_2,
                      va="center")
    outline = rect(panel, BAR_X, bar_y(i), BAR_LENGTH * step.p_i, BAR_H, None, INK, 2)
    cards = []
    for e, color in enumerate(EXPERT_COLORS):
        y, on = CARD_TOP - CARD_PITCH * e, e == i
        text_color = ink_on(color) if on else INK_2
        cards.append(VGroup(
            box(panel, CARD_X, CARD_X + CARD_W, y, y + CARD_H, CARD_ROUND,
                color if on else blend(color, CARD_FADE)),
            panel.text(CARD_X + CARD_W / 2, y + CARD_NAME_LIFT, f"expert {e + 1}", 12, text_color,
                       weight="bold", ha="center", va="center"),
            panel.text(CARD_X + CARD_W / 2, y + CARD_STATUS_LIFT,
                       f"runs: {work:,} multiply-adds" if on else "skipped: no work", 10,
                       ink_on(color) if on else MUTED, ha="center", va="center")))
    start = (BAR_X + BAR_LENGTH * step.p_i + POINTER_START[0], bar_y(i) + POINTER_START[1])
    end = (POINTER_END[0], CARD_TOP - CARD_PITCH * i + POINTER_END[1])
    pointer = arrow(panel, [start, end], POINTER_HEAD, INK, 1.8)
    moves = [window(FadeIn(note), fade / 2, fade),  # the softmax note fades out with its scene
             window(Create(outline.set_z_index(OVERLAY_Z)), fade, fade + 2 * INTRO),
             window(LaggedStart(*map(FadeIn, cards), lag_ratio=0.3), fade, fade + 3 * INTRO),
             window(Create(pointer), fade + INTRO, 1.0)]
    return Act([bars, note, outline, *cards, pointer], moves)


def scale(panel, step, fade):
    """``y = p_i · FFN_i(x)``: the token through the chosen expert, then scaled by ``p_i``.

    The scaling is shown as it is computed: a copy of ``FFN_i(x)`` moves over and every one
    of its numbers turns into ``p_i`` times itself.
    """
    i, out_max = step.expert, np.abs(step.ffn_out).max()
    ffn = rf"\mathrm{{FFN}}_{{{i + 1}}}(x)"
    specs = ((step.x, f"$x$ ({len(step.x)})", np.abs(step.x).max()),
             (step.hidden, f"hidden ({len(step.hidden)}), after GELU", np.abs(step.hidden).max()),
             (step.ffn_out, f"${ffn}$ ({len(step.ffn_out)})", out_max),
             (step.y, rf"$y = {step.p_i:.2f} \cdot {ffn}$", out_max))
    steps = ("", "$W_1$, GELU", "$W_2$", rf"$\times\,{step.p_i:.2f}$")
    heading = panel.text(DRAW_X, HEADING_Y, f"expert {i + 1}: {len(step.x)} → "
                         f"{len(step.hidden)} → {len(step.x)}", 12, EXPERT_COLORS[i],
                         weight="bold", va="center")
    moves, shown, grids = [window(FadeIn(heading), fade / 2, fade + INTRO)], [heading], []
    share = 1 / (len(specs) * GRID_STRETCH)
    for k, (values, label, vmax) in enumerate(specs):
        x0, start, end = DRAW_X + GRID_PITCH * k, max(fade, k * share), (k + 1) * share
        grids.append(square_grid(panel, x0, GRID_Y, values, GRID_SIZE, vmax))
        caption = panel.text(x0 + GRID_SIZE / 2, GRID_LABEL_Y, label, 11, INK_2, ha="center",
                             va="top")
        parts = [caption]
        if k:
            parts += [arrow(panel, [(x0 - STEP_ARROW[0], STEP_Y), (x0 - STEP_ARROW[1], STEP_Y)],
                            12, MUTED, 1.2),
                      panel.text(x0 - (STEP_ARROW[0] + STEP_ARROW[1]) / 2, STEP_LABEL_Y, steps[k],
                                 11, INK if k == 3 else INK_2, ha="center")]
        moves.append(window(FadeIn(VGroup(*parts)), start, end))
        if k + 1 < len(specs):
            moves.append(window(FadeIn(grids[k]), start, end))
        else:  # y: FFN_i(x)'s cells move over and fade to p_i times themselves
            moving = grids[k - 1].copy()
            moves.append(window(Transform(moving, grids[k]), start, end, adding=[moving]))
            grids[k] = moving
        shown += parts
    note = panel.text(DRAW_X, RESIDUAL_Y, "$y$ is then added back to the token (a residual "
                      "connection), and the token moves on.", 11, INK_2, va="center")
    moves.append(window(FadeIn(note), RESIDUAL_AT, 1.0))
    return Act([*shown, *grids, note], moves, {"scaled": grids[-1]})


def square_grid(panel, x0, y0, values, size, vmax):
    """``values`` as a square grid ``size`` wide with its bottom-left at ``(x0, y0)``."""
    cols = math.ceil(math.sqrt(len(values)))
    cell = size / cols
    rows = math.ceil(len(values) / cols)
    return cells(panel, x0, y0 + (rows - 1) * cell, values, cell, cell, cols, vmax)
