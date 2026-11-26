"""The lines a video says: their text, how a voice should say it, and how long that takes."""

import re
from dataclasses import dataclass

CHARS_PER_SECOND = 14.0  # a calm narrating pace; only for planning, before anything is recorded
SPOKEN = ((re.compile(r"\[CLS\]"), "C-L-S"),
          (re.compile(r"\bMoE\b"), "M-O-E"),
          (re.compile(r"\s*×"), " times"),
          (re.compile(r"\s\+\s"), " plus "))


def spoken(text):
    """Returns ``text`` as a voice should read it: ``[CLS]``, ``MoE``, ``×`` and ``+`` in words."""
    for pattern, words in SPOKEN:
        text = pattern.sub(words, text)
    return text


@dataclass(frozen=True)
class Line:
    """One thing a video says.

    Attributes:
        beat: The step of the beat it starts on: the next beat with that step after the
            previous line's.
        text: What is said, as a transcript would write it.
    """

    beat: str
    text: str

    @property
    def speech(self):
        """The text as the voice is given it (and as the text-to-speech service bills it)."""
        return spoken(self.text)

    @property
    def estimate(self):
        """Seconds it should take to say, at ``CHARS_PER_SECOND``."""
        return len(self.speech) / CHARS_PER_SECOND
