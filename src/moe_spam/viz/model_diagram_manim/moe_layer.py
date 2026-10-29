"""The MoE layer beside the stack, as ``model_diagram.zoom.draw_moe_layer`` draws it.

It is a few pieces: the dotted panel with its title, arrows and the experts' badges (always
the same), the router and the ⊕ (lit while a token goes through), and each expert (its arrows
and box, which show whether the token goes to it). Moving from one token to the next
transforms only the pieces whose look changes.
"""

from manim import VGroup

from moe_spam.viz.manim_kit.shapes import arrow, badge, box, line, panel_box, plus
from moe_spam.viz.model_diagram.stack import BOX_H, CX, Y
from moe_spam.viz.model_diagram.zoom import ADD, EXPERT_W, EXPERT_XS, EXPERT_Y, MOE_PANEL, ROUTER
from moe_spam.viz.model_diagram_manim.looks import Looks
from moe_spam.viz.style import EXPERT_COLORS, GRID, INK, INK_2, MUTED, blend

# as draw_moe_layer and draw_moe_connector draw them
PANEL_TINT, EXPERT_TINT, PLUS_R = 0.5, 0.25, 1.3
TITLE_INSET, TITLE_DROP, TITLE_SIZE = 1.5, 1.8, 13
ROUTER_W, EXPERT_H, BADGE_INSET, FEED_SIZE = 12.0, 3.2, 0.9, 10.5
ON_LW, OFF_LW, PANEL_GAP, OUT_GAP = 1.8, 1.0, 0.4, 0.2
CONNECTOR_START, CONNECTOR_DROP, CONNECTOR_LW = 7.0, 2.0, 1.1
WORD_X, WORD_LIFT, WORD_SIZE = 7.5, 1.6, 11
TEXT_Z = 3  # matplotlib's text zorder
EXPERT_PIECES = tuple(f"expert{e}" for e in range(len(EXPERT_COLORS)))


def connector(panel):
    """The dotted line from the stack's MoE box to the MoE layer."""
    return line(panel, [(CX + CONNECTOR_START, Y["moe"]),
                        (MOE_PANEL[0], MOE_PANEL[3] - CONNECTOR_DROP)], INK_2, CONNECTOR_LW,
                dotted=True)


def word_label(panel, word):
    """The token going into the router, on the left of its arrow."""
    return panel.text(ROUTER[0] - WORD_X, MOE_PANEL[1] + WORD_LIFT, f"“{word}”", WORD_SIZE, INK,
                      weight="bold", ha="right", va="center").set_z_index(TEXT_Z)


class MoeLayer(Looks):
    """The MoE layer's pieces on screen; their keys follow the expert a token goes to.

    Attributes:
        panel: The full-frame panel (160 × 90) it is drawn in.
    """

    def __init__(self, panel):
        """Creates the layer, not on screen yet."""
        super().__init__(self._piece)
        self.panel = panel

    @staticmethod
    def route_keys(expert):
        """``{piece: key}`` with ``expert`` (or None) taking the token."""
        keys = {"frame": None, "router": expert is not None, "plus": expert is not None}
        for e, name in enumerate(EXPERT_PIECES):
            keys[name] = (e == expert, expert is not None and e != expert)
        return keys

    def place_all(self, expert=None):
        """The layer as one group, every piece in its look with ``expert`` taking the token."""
        return VGroup(*(self.place(name, key) for name, key in self.route_keys(expert).items()))

    def route(self, expert):
        """The transforms to the look with ``expert`` (or None) taking the token."""
        return self.restyle(self.route_keys(expert))

    def center(self, e):
        """The centre of expert ``e``'s box (a Manim point)."""
        return self.panel.point(EXPERT_XS[e], EXPERT_Y)

    def _piece(self, name, key):
        if name in EXPERT_PIECES:
            return self._expert(EXPERT_PIECES.index(name), *key)
        return {"frame": self._frame, "router": self._router, "plus": self._plus}[name](key)

    def _frame(self, key):
        x0, y0, x1, y1 = MOE_PANEL
        rx, ry = ROUTER
        group = VGroup(
            panel_box(self.panel, x0, y0, x1, y1, fill=blend(GRID, PANEL_TINT), edge=INK_2,
                      dotted=True),
            self.panel.text(x1 - TITLE_INSET, y1 - TITLE_DROP, "MoE layer", TITLE_SIZE, INK,
                            weight="bold", ha="right", va="center").set_z_index(TEXT_Z),
            arrow(self.panel, (rx, y0 + PANEL_GAP), (rx, ry - BOX_H / 2)),
            arrow(self.panel, (ADD[0], ADD[1] + PLUS_R), (ADD[0], y1 - OUT_GAP)))
        for e, (x, color) in enumerate(zip(EXPERT_XS, EXPERT_COLORS, strict=True)):
            group.add(badge(self.panel, x + EXPERT_W / 2 - BADGE_INSET, EXPERT_Y - EXPERT_H / 2,
                            str(e + 1), color))
        return group

    def _router(self, lit):
        return box(self.panel, *ROUTER, ROUTER_W, BOX_H, "Router", lit=lit)

    def _plus(self, lit):
        return plus(self.panel, *ADD, PLUS_R, lit)

    def _expert(self, e, on, dashed):
        """Expert ``e``'s way in, its box and its way out."""
        x, color = EXPERT_XS[e], EXPERT_COLORS[e]
        rx, ry = ROUTER
        ink, lw = (INK, ON_LW) if on else (MUTED, OFF_LW)
        return VGroup(
            arrow(self.panel, (rx, ry + BOX_H / 2), (x, EXPERT_Y - EXPERT_H / 2), ink, lw,
                  dashed=dashed),
            box(self.panel, x, EXPERT_Y, EXPERT_W, EXPERT_H, "Feed forward",
                fill=color if on else blend(color, EXPERT_TINT), fontsize=FEED_SIZE),
            arrow(self.panel, (x, EXPERT_Y + EXPERT_H / 2), (ADD[0], ADD[1] - PLUS_R), ink, lw))
