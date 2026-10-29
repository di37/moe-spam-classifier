"""Moves the model diagram needs beyond Manim's own: a text turning into the next, and a zoom.

``retext`` turns one ``Glyphs`` on screen into another: glyphs that are the same in both stay
put, glyphs of the unchanged start of a line that only shifted glide to their new place, and
the rest cross-fade. The new text is on screen as itself from the start of the move, so a text
can change many times in one beat (Manim tidies a scene up only once the beat is over, which
rules out ``ReplacementTransform`` and ``TransformMatchingShapes`` for that).

``ZoomOut`` brings shapes in by growing them out of a smaller box, as a zoom into that box.
"""

import numpy as np
from manim import AnimationGroup, FadeIn, Transform, VGroup

from moe_spam.viz.manim_kit.stage import FadeAway, window


class Reveal(FadeIn):
    """``FadeIn`` of shapes that are on screen inside another group: it adds nothing itself."""

    def __init__(self, mobject, **kwargs):
        super().__init__(mobject, **kwargs)
        self.introducer = False


class MoveFrom(Transform):
    """Moves shapes that are on screen from where ``source`` is (same shapes) to their place."""

    def __init__(self, mobject, source, **kwargs):
        self.source = source
        super().__init__(mobject, **kwargs)

    def create_target(self):
        """The shapes where they are now."""
        return self.mobject

    def create_starting_mobject(self):
        """The same shapes where ``source`` is."""
        return self.source.copy()


class ZoomOut(Transform):
    """Brings shapes in by growing them out of a small box into their place, fading in.

    Args:
        mobject: The shapes, as they end.
        center: The centre of the box they come out of (a Manim point).
        width: How wide they start.
    """

    def __init__(self, mobject, center, width, **kwargs):
        self.center = np.asarray(center, dtype=float)
        self.start_width = width
        super().__init__(mobject, introducer=True, **kwargs)

    def create_target(self):
        """The shapes where they end."""
        return self.mobject

    def create_starting_mobject(self):
        """The shapes shrunk onto the box, and transparent."""
        start = super().create_starting_mobject()
        start.scale(self.start_width / start.width).move_to(self.center)
        return start.set_opacity(0)


def at_once(t):
    """A rate function that is done from the first frame of its window."""
    return 1.0


def retext(old, new, start, end):
    """The moves that turn text ``old``, on screen, into ``new`` over ``(start, end)``.

    Args:
        old: The ``Glyphs`` on screen.
        new: The ``Glyphs`` it becomes (not on screen yet).
        start: When the change starts, as a share of the beat.
        end: When it ends.

    Returns:
        The animations, in windows of the beat.
    """
    same, moved, gone, came = match_glyphs(old, new)
    parts = []
    if came:
        parts.append(Reveal(VGroup(*came)))
    if moved:
        parts.append(MoveFrom(VGroup(*(b for _, b in moved)), VGroup(*(a for a, _ in moved))))
    if same or moved:  # the new text's glyphs cover them from the first frame
        parts.append(FadeAway(VGroup(*(a for a, _ in same + moved)), rate_func=at_once))
    if gone:
        parts.append(FadeAway(VGroup(*gone)))
    return [window(AnimationGroup(*parts), start, end, adding=[new])]


def match_glyphs(old, new):
    """Pairs the glyphs of two texts, line by line and in order.

    Returns:
        ``(same, moved, gone, came)``: pairs that are the same shape in the same place; pairs
        of the same shape in another place, at the start of a line before any change; the old
        glyphs that are not kept; the new glyphs that are not kept.
    """
    same, moved, gone, came = [], [], [], []
    for row in range(max(len(old.lines), len(new.lines))):
        a_line = old.lines[row].submobjects if row < len(old.lines) else []
        b_line = new.lines[row].submobjects if row < len(new.lines) else []
        unchanged = True
        for k in range(max(len(a_line), len(b_line))):
            a = a_line[k] if k < len(a_line) else None
            b = b_line[k] if k < len(b_line) else None
            if a is not None and b is not None and _same_shape(a, b, shifted=False):
                same.append((a, b))
            elif a is not None and b is not None and unchanged and _same_shape(a, b, True):
                moved.append((a, b))
            else:
                unchanged = False
                gone.extend(g for g in (a,) if g is not None)
                came.extend(g for g in (b,) if g is not None)
    return same, moved, gone, came


def _same_shape(a, b, shifted):
    """Whether two glyphs have the same outline and colour (anywhere, if ``shifted``)."""
    if a.points.shape != b.points.shape or a.get_fill_color() != b.get_fill_color():
        return False
    if not len(a.points):
        return True
    if shifted:
        return np.allclose(a.points - a.points[0], b.points - b.points[0], atol=1e-6)
    return np.allclose(a.points, b.points, atol=1e-6)
