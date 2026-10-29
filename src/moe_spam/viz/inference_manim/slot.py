"""A place on screen whose content is swapped from frame to frame: a word, a bar, a number.

The stream changes what some shapes say or how long they are on every frame. Rather than morph
one shape into the next (which would show values that never were), a ``Slot`` stays on screen
and its content is replaced by a freshly built shape whenever what it shows changes.
"""

from manim import VGroup


class Slot(VGroup):
    """A group on screen holding one shape, rebuilt when its key changes.

    Attributes:
        key: What the content shows (for example a token, or a bar's length), or None.
    """

    def __init__(self):
        super().__init__()
        self.key = None

    def hold(self, key, make, *args):
        """Shows ``make(*args)`` unless the content already shows ``key``; returns the slot."""
        if key != self.key:
            self.remove(*self.submobjects)
            self.add(make(*args))
            self.key = key
        return self

    def empty(self):
        """Takes the content away; returns the slot."""
        self.remove(*self.submobjects)
        self.key = None
        return self
