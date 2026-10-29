"""One frame: a styled figure that is saved and closed when its ``with`` block ends.

Every frame carries the footer and the data credit in a thin strip along its bottom edge. Layouts
are written in figure fractions of the whole frame; the canvas maps them into the space above the
strip as they are drawn, so text is placed where its layout measured it and never overlaps the
footer.
"""

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt

from moe_spam.viz.style import (
    DPI,
    FIGURE_PX,
    FOOTER,
    FOOTER_SIZE,
    INK,
    INK_2,
    MUTED,
    SOURCE_NOTE,
    STYLE,
)

FOOTER_BAND = 0.03  # share of the frame's height kept for the footer
FOOTER_MARGIN = 0.015  # left and right edge of the footer texts, and of the title and its note
TITLE_Y = 0.955  # the baseline of the title and its note (a layout height)
CAPTION_X, CAPTION_Y = 0.015, 0.905  # where a scene's caption hangs from (layout)
TITLE_SIZE, NOTE_SIZE, CAPTION_SIZE, HEADING_SIZE = 16, 13, 12, 15
JPEG_QUALITY = 92


class Canvas:
    """A figure of the project's size and style, used as a context manager.

    Everything drawn inside the ``with`` block uses the shared style, and the frame is saved
    as a JPEG when the block ends (unless it raised, or no path was given).

    Attributes:
        path: Where the frame is saved, or None to only measure layouts.
        figure: The matplotlib figure, while the block runs.
    """

    def __init__(self, path=None):
        """Creates a canvas that will be saved to ``path``."""
        self.path = None if path is None else Path(path)
        self.figure = None
        self._style = None

    def __enter__(self):
        """Opens the styled figure."""
        self._style = plt.rc_context(STYLE)
        self._style.__enter__()
        self.figure = plt.figure(figsize=(FIGURE_PX[0] / DPI, FIGURE_PX[1] / DPI), dpi=DPI)
        credits = ((FOOTER_MARGIN, FOOTER, "left"), (1 - FOOTER_MARGIN, SOURCE_NOTE, "right"))
        for x, text, align in credits:
            self.figure.text(x, FOOTER_BAND / 2, text, fontsize=FOOTER_SIZE, color=MUTED, ha=align,
                             va="center")
        return self

    def __exit__(self, exc_type, exc, traceback):
        """Saves the frame (if all went well), then closes the figure and the style."""
        try:
            if exc_type is None and self.path is not None:
                self.figure.savefig(self.path, pil_kwargs={"quality": JPEG_QUALITY})
        finally:
            plt.close(self.figure)
            self._style.__exit__(exc_type, exc, traceback)

    def axes(self, rect):
        """Returns new axes at ``rect`` = ``[left, bottom, width, height]`` (layout fractions)."""
        left, bottom, width, height = rect
        return self.figure.add_axes([left, above_footer(bottom), width,
                                     height * (1 - FOOTER_BAND)])

    def text(self, x, y, text, **style):
        """Writes ``text`` at layout coordinates ``(x, y)``."""
        return self.figure.text(x, above_footer(y), text, **style)

    def title(self, title, right=None, **style):
        """Writes the frame's title at the top left and, if given, a note at the top right.

        Args:
            title: The title.
            right: The note, or None.
            **style: Extra text properties for the note, e.g. ``math_fontfamily``.
        """
        self.text(FOOTER_MARGIN, TITLE_Y, title, fontsize=TITLE_SIZE, color=INK, weight="bold")
        if right is not None:
            self.text(1 - FOOTER_MARGIN, TITLE_Y, right, ha="right", fontsize=NOTE_SIZE,
                      color=INK_2, **style)

    def heading(self, x, y, text):
        """Writes a section heading at ``(x, y)``."""
        self.text(x, y, text, fontsize=HEADING_SIZE, color=INK, weight="bold")

    def caption(self, x, y, text, chars, **style):
        """Writes ``text`` wrapped at ``chars`` characters per line, hanging from ``(x, y)``.

        Extra ``style`` (text properties, e.g. ``math_fontfamily``) is passed on.
        """
        self.text(x, y, "\n".join(textwrap.wrap(text, chars)), fontsize=CAPTION_SIZE,
                  color=INK_2, va="top", **style)


def above_footer(y):
    """Maps a layout height (0 = bottom of the frame, 1 = top) into the space above the footer."""
    return FOOTER_BAND + y * (1 - FOOTER_BAND)
