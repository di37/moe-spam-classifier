"""One expert's feed-forward module and the resource savings, as ``model_diagram.zoom`` draws them.

The module's panel zooms out of the first expert's box; then its three layers are built
bottom up, each with its arrow and its size, and the note on the hidden layer is written once
the GELU is in. The savings are a heading and points written one after another.
"""

import textwrap

from manim import RIGHT, Create, FadeIn, LaggedStart, VGroup, Write

from moe_spam.viz.manim_kit.change import NUDGE
from moe_spam.viz.manim_kit.shapes import arrow, box, line, note, panel_box
from moe_spam.viz.manim_kit.stage import window
from moe_spam.viz.model_diagram.stack import BOX_H
from moe_spam.viz.model_diagram.zoom import (
    EXPERT_XS,
    EXPERT_Y,
    FFN_PANEL,
    FFN_X,
    FFN_YS,
    SAVINGS,
    SAVINGS_CHARS,
)
from moe_spam.viz.model_diagram_manim.moe_layer import EXPERT_H, PANEL_TINT
from moe_spam.viz.style import GRID, INK, INK_2, blend

# as draw_ffn_module and draw_savings draw them
CONNECTOR_INSET, CONNECTOR_LW, TITLE_DROP, TITLE_SIZE = 2.0, 1.1, 1.7, 12
FIRST_GAP, LAYER_W, SIDE_X, SIDE_SIZE = 0.3, 16.0, 9.5, 10
HIDDEN_X, HIDDEN_Y, HIDDEN_TO = 1.5, 57.0, 8.0
LAYERS = ("Linear layer", "GELU activation", "Linear layer")
HEADING_DROP, HEADING_SIZE, FIRST_DROP, DOT_X, BULLET_X = 1.0, 13, 4.5, 0.5, 2.5
DOT_SIZE, BULLET_SIZE, BULLET_SPACING, LINE_PITCH, BULLET_GAP = 12, 11, 1.3, 2.3, 1.4
TEXT_Z = 3  # matplotlib's text zorder
LAYER_LAG = 0.3  # a layer's arrow, box and size come in one after another


class FfnModule:
    """The module's shapes, and the moves that build it.

    Attributes:
        connector: The dotted line from the first expert to the module.
        frame: The dotted panel and its title.
        layers: One group per layer, bottom up: its arrow, box and size (if any).
        hidden: The note on the hidden layer, with its leader.
    """

    def __init__(self, panel, notes):
        """Draws the module with ``notes`` (``ffn_notes``) in ``panel``, the full frame."""
        self.panel = panel
        x0, y0, x1, y1 = FFN_PANEL
        self.connector = line(panel, [(EXPERT_XS[0], EXPERT_Y + EXPERT_H / 2),
                                      (x0 + CONNECTOR_INSET, y0)], INK_2, CONNECTOR_LW,
                              dotted=True)
        self.frame = VGroup(
            panel_box(panel, x0, y0, x1, y1, fill=blend(GRID, PANEL_TINT), edge=INK_2,
                      dotted=True),
            panel.text((x0 + x1) / 2, y1 - TITLE_DROP, "FeedForward module (one expert)",
                       TITLE_SIZE, INK, weight="bold", ha="center", va="center")
            .set_z_index(TEXT_Z))
        sides = (notes["first"], None, notes["second"])
        self.layers = [self._layer(k, side) for k, side in enumerate(sides)]
        self.hidden = note(panel, x0 - HIDDEN_X, HIDDEN_Y, notes["hidden"],
                           (FFN_X - HIDDEN_TO, FFN_YS[1]), ha="right")

    def shown(self):
        """Every shape of the module."""
        return [self.connector, self.frame, *self.layers, self.hidden]

    def build(self, layer_windows, hidden_window):
        """The moves that build the layers bottom up, then write the hidden layer's note.

        Args:
            layer_windows: ``(start, end)`` of each layer, as shares of the beat.
            hidden_window: ``(start, end)`` of the note.
        """
        moves = [window(LaggedStart(Create(layer[0]), Write(layer[1]),
                                    *(FadeIn(part, shift=RIGHT * NUDGE) for part in layer[2:]),
                                    lag_ratio=LAYER_LAG), start, end)
                 for layer, (start, end) in zip(self.layers, layer_windows, strict=True)]
        words, *leader = self.hidden
        moves.append(window(FadeIn(words), *hidden_window))
        moves += [window(Create(part), *hidden_window) for part in leader]
        return moves

    def _layer(self, k, side):
        y = FFN_YS[k]
        below = FFN_YS[k - 1] + BOX_H / 2 if k else FFN_PANEL[1] + FIRST_GAP
        parts = [arrow(self.panel, (FFN_X, below), (FFN_X, y - BOX_H / 2)),
                 box(self.panel, FFN_X, y, LAYER_W, BOX_H, LAYERS[k])]
        if side:
            parts.append(self.panel.text(FFN_X + SIDE_X, y, side, SIDE_SIZE, INK_2, va="center")
                         .set_z_index(TEXT_Z))
        return VGroup(*parts)


class Savings:
    """The resource savings: a heading and its points.

    Attributes:
        heading: "Resource savings:".
        bullets: One group per point: its dot and its words, wrapped as matplotlib wraps them.
    """

    def __init__(self, panel, heading, bullets):
        """Draws ``heading`` and ``bullets`` (``savings``) in ``panel``, the full frame."""
        x0, _, _, y1 = SAVINGS
        self.heading = panel.text(x0, y1 - HEADING_DROP, heading, HEADING_SIZE, INK,
                                  weight="bold", va="center").set_z_index(TEXT_Z)
        self.bullets, y = [], y1 - FIRST_DROP
        for bullet in bullets:
            lines = textwrap.wrap(bullet, SAVINGS_CHARS)
            self.bullets.append(VGroup(
                panel.text(x0 + DOT_X, y, "•", DOT_SIZE, INK, va="top"),
                panel.text(x0 + BULLET_X, y, "\n".join(lines), BULLET_SIZE, INK, va="top",
                           linespacing=BULLET_SPACING)).set_z_index(TEXT_Z))
            y -= LINE_PITCH * len(lines) + BULLET_GAP

    def shown(self):
        """Every shape of the savings."""
        return [self.heading, *self.bullets]

    def write(self, heading_window, bullet_windows):
        """The moves that write the heading, then each point in its window."""
        return [window(FadeIn(self.heading), *heading_window),
                *(window(FadeIn(bullet, shift=RIGHT * NUDGE), *span)
                  for bullet, span in zip(self.bullets, bullet_windows, strict=True))]
