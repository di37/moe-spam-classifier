"""What each step draws in the detail panel, in the places and colours ``ArchitectureScenes`` uses.

The panel is measured in characters (x) and lines (y, downwards) of the token font, as
``PanelGrid`` measures it. Each function returns shapes at their final look; the video
decides when they come in. Token boxes are in ``tokens``.
"""

from dataclasses import dataclass

import numpy as np
from manim import VGroup

from moe_spam.viz.architecture.layout import FONT
from moe_spam.viz.architecture.scenes import VECTOR_CELLS
from moe_spam.viz.architecture_manim.marks import rounded, span
from moe_spam.viz.manim_kit.marks import polyline
from moe_spam.viz.style import AXIS, EXPERT_COLORS, HIGHLIGHT, INK, INK_2, MONO, blend

# These mirror the numbers written into ArchitectureScenes.
MESSAGE_X, MESSAGE_Y, MESSAGE_SIZE = 0.5, 0.6, FONT + 1
LABEL_DROP, LABEL_SIZE = 1.0, FONT - 3  # the model's own token, under a renamed word
CELL_DROP, CELL_PITCH, CELL_W, CELL_H = 0.7, 0.21, 1.6, 0.19
CELL_LIGHT, CELL_RANGE = 0.92, 0.8  # a cell's grey: lightest for the smallest number
BAR_DROP, BAR_W, BAR_LENGTH = 0.65, 1.2, 1.7  # the largest share's bar is BAR_LENGTH lines
SHARE_DX, SHARE_DY, SHARE_SIZE, TOP_SHARES = 1.6, 1.9, FONT - 2, 3
NOTE_X, NOTE_DROP, NOTE_SIZE = 0.5, 0.8, FONT - 1
BIN_ROUND, BIN_LW, BIN_TINT, BIN_LABEL = 0.6, 2, 0.08, (1, 0.9)
BIN_Z, BIN_LABEL_Z = 1, 3  # under the tokens that fly in (scenes._fly draws them at 4)
STEPS_DX, STEPS_SIZE = 7, FONT  # the classifier's steps, right of the [CLS] token
GAUGE_DROP, GAUGE_X0, GAUGE_X1_SHARE, GAUGE_H = 3.5, 2.0, 0.72, 1.0
MID_REACH, MID_LW, HALF_LIFT, END_DROP, VALUE_DX, VALUE_DROP, VERDICT_DROP = (
    0.3, 1.2, 0.6, 1.8, 2, 0.5, 3.6)
HALF_SIZE, END_SIZE, VALUE_SIZE, VERDICT_SIZE = FONT - 2, FONT - 1, FONT + 2, FONT + 8
FILL_Z, MID_Z = 1, 2  # the gauge's fill over its track, the 0.5 line over both


def message(panel, layout):
    """The message, a line of italics per wrapped line, at the top of the panel."""
    return VGroup(*(panel.text(MESSAGE_X, MESSAGE_Y + i, line, MESSAGE_SIZE, INK_2,
                               style="italic", va="center")
                    for i, line in enumerate(layout.text_lines)))


def renamed(panel, trace, layout):
    """``{token: label}``: what the model gets, under each word it renames ([NUM], [UNK]...)."""
    return {i: panel.text(x, y + LABEL_DROP, model_token, LABEL_SIZE, INK_2, family=MONO,
                          va="center")
            for i, (word, model_token, (x, y)) in enumerate(zip(trace.words, trace.tokens,
                                                               layout.home, strict=True))
            if model_token != word}


def embedding_cells(panel, trace, layout):
    """Each token's first ``VECTOR_CELLS`` embedding numbers as a column of greys under it."""
    values = trace.embeddings[:, :VECTOR_CELLS]
    low, high = values.min(), values.max()
    columns = []
    for (x, y), vector in zip(layout.home, values, strict=True):
        column = VGroup()
        for k, v in enumerate(vector):
            grey = CELL_LIGHT - CELL_RANGE * (v - low) / (high - low)  # darker = larger
            top = y + CELL_DROP + CELL_PITCH * k
            column.add(span(panel, x, top, x + CELL_W, top + CELL_H, (grey,) * 3))
        columns.append(column)
    return columns


@dataclass(frozen=True)
class Attention:
    """What one self-attention step draws.

    Attributes:
        bars: How much ``[CLS]`` takes from each token, one bar under each.
        shares: The largest shares, written beside their bars.
        note: The line under the token rows.
    """

    bars: list
    shares: VGroup
    note: object


def attention(panel, trace, layout, layer):
    """The bars of ``[CLS]``'s attention in ``layer``, its largest shares and the note."""
    weights = trace.cls_attention[layer]
    bars = [span(panel, x, y + BAR_DROP, x + BAR_W, y + BAR_DROP + BAR_LENGTH * w / weights.max(),
                 INK_2) for (x, y), w in zip(layout.home, weights, strict=True)]
    shares = VGroup(*(panel.text(layout.home[i][0] + SHARE_DX, layout.home[i][1] + SHARE_DY,
                                 f"{weights[i]:.1%}", SHARE_SIZE, INK, va="center")
                      for i in np.argsort(weights)[::-1][:TOP_SHARES]))
    note = panel.text(NOTE_X, layout.below + NOTE_DROP,
                      "[CLS] reads from each token (bars, sum = 100%); the largest share goes "
                      f"to “{trace.words[int(weights.argmax())]}”", NOTE_SIZE, INK_2,
                      va="center")
    return Attention(bars, shares, note)


def expert_bins(panel, layout):
    """Each expert's box, tinted in its colour and named, for the tokens to fly into."""
    bins = []
    for e, (x0, y0, x1, y1) in enumerate(layout.bin_boxes):
        color = EXPERT_COLORS[e]
        box = rounded(panel, x0, y0, x1, y1, BIN_ROUND, blend(color, BIN_TINT), color, BIN_LW)
        label = panel.text(x0 + BIN_LABEL[0], y0 + BIN_LABEL[1], f"expert {e + 1}", FONT, INK,
                           weight="bold", va="center")
        bins.append(VGroup(box.set_z_index(BIN_Z), label.set_z_index(BIN_LABEL_Z)))
    return bins


def classifier_steps(panel, trace, at):
    """What the classifier does to the final ``[CLS]``, written right of it at ``at``."""
    steps = f"→  LayerNorm  →  Linear({trace.d_model} → 1)  →  sigmoid  →  p(spam)"
    return panel.text(at[0] + STEPS_DX, at[1], steps, STEPS_SIZE, INK, va="center")


@dataclass(frozen=True)
class Gauge:
    """p(spam) as a bar from 0 (ham) to 1 (spam), and the model's verdict.

    Attributes:
        frame: The track, the line at 0.5 and the labels at the ends.
        fill: The bar, as long as p(spam).
        value: ``p(spam) = ...``.
        verdict: What the model says.
    """

    frame: VGroup
    fill: object
    value: object
    verdict: object


def gauge(panel, trace, layout, top):
    """The gauge of ``trace.p_spam``, its track's top ``GAUGE_DROP`` lines under ``top``."""
    y, x0, x1 = top + GAUGE_DROP, GAUGE_X0, layout.width * GAUGE_X1_SHARE
    mid, p = (x0 + x1) / 2, trace.p_spam
    frame = VGroup(
        span(panel, x0, y, x1, y + GAUGE_H, HIGHLIGHT, AXIS, 1.0),
        polyline(panel, [mid, mid], [y - MID_REACH, y + GAUGE_H + MID_REACH], INK,
                 MID_LW).set_z_index(MID_Z),
        panel.text(mid, y - HALF_LIFT, "0.5", HALF_SIZE, INK_2, ha="center"),
        panel.text(x0, y + END_DROP, "0  ham", END_SIZE, INK_2, va="center"),
        panel.text(x1, y + END_DROP, "spam  1", END_SIZE, INK_2, ha="right", va="center"))
    fill = span(panel, x0, y, x0 + (x1 - x0) * p, y + GAUGE_H, INK_2).set_z_index(FILL_Z)
    value = panel.text(x1 + VALUE_DX, y + VALUE_DROP, f"p(spam) = {p:.3f}", VALUE_SIZE, INK,
                       va="center")
    verdict = panel.text(x0, y + VERDICT_DROP,
                         f"The model says: {'spam' if p > 0.5 else 'ham'}", VERDICT_SIZE, INK,
                         weight="bold", va="center")
    return Gauge(frame, fill, value, verdict)
