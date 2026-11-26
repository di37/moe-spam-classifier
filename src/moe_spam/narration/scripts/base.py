"""What every narration script provides: its video, that video's beats, and its lines."""

from abc import ABC, abstractmethod


class NarrationScript(ABC):
    """What one video says, line by line, built from the same inputs as the video itself.

    The voice explains; the exact numbers stay on screen, in the captions. A spoken number
    takes long to say and would crowd scenes only a few seconds long.

    Attributes:
        video: The narrated video's name: it is read from ``media/<video>.mp4``.
        render_command: The ``moe-spam`` command that renders that video.
    """

    video = ""
    render_command = ""

    @abstractmethod
    def beats(self):
        """Returns the video's beats, in the order it plays them."""

    @abstractmethod
    def lines(self):
        """Returns the ``Line``s, in the order they are said."""


def verdict(trace):
    """Returns what the classifier decided for a traced message: ``"spam"`` or ``"ham"``."""
    return "spam" if trace.p_spam > 0.5 else "ham"
