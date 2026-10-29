"""Named groups of shapes with one look per state, and the moves between their looks.

A drawing (the stack, the MoE layer) is a few named pieces. Each piece has one look per key
(lit or not, the chosen expert...), built once by the drawing's ``draw(name, key)`` and never
put on screen itself: the screen gets a copy, which is later transformed into other looks.

Looks of one piece have the same shapes in the same places; they differ in paint (colours,
line widths) and in details such as bold letters or a dashed line. A change of look blends
the paint and swaps the outlines half way, so letters never pass through in-between shapes.
"""

from manim import Transform, Write


def midway(start, end, alpha):
    """A path function that keeps the start's points for the first half, then the end's."""
    return start if alpha < 1 / 2 else end


class Looks:
    """The pieces of one drawing on screen, and the looks they take.

    Attributes:
        pieces: ``{name: group on screen}``, in the order they were placed.
        keys: ``{name: key}`` of the look each piece has (or is moving to).
    """

    def __init__(self, draw):
        """Creates an empty drawing whose looks ``draw(name, key)`` builds."""
        self._draw = draw
        self.pieces = {}
        self.keys = {}
        self._looks = {}

    def look(self, name, key):
        """``name`` as it looks with ``key`` (built once; never put on screen itself)."""
        if (name, key) not in self._looks:
            self._looks[name, key] = self._draw(name, key)
        return self._looks[name, key]

    def place(self, name, key):
        """Returns the group that shows ``name`` with ``key`` (the caller puts it on screen)."""
        self.pieces[name] = self.look(name, key).copy()
        self.keys[name] = key
        return self.pieces[name]

    def appear(self, name, key):
        """Returns the animation that writes ``name`` in, in its look ``key``."""
        return Write(self.place(name, key))

    def change(self, name, key):
        """Returns the transform of piece ``name`` to its look ``key``, or None if it has it."""
        if self.keys[name] == key:
            return None
        self.keys[name] = key
        # Transform moves the piece to a copy of the look, so the look stays as built
        return Transform(self.pieces[name], self.look(name, key), path_func=midway)

    def restyle(self, keys):
        """Returns the transforms of the pieces on screen whose key ``keys`` changes."""
        moves = (self.change(name, key) for name, key in keys.items() if name in self.pieces)
        return [move for move in moves if move is not None]
