"""When each line is said: the first frame of its beat, and the room until the next line."""

from dataclasses import dataclass

from moe_spam.narration.lines import Line
from moe_spam.viz.encoder import FPS
from moe_spam.viz.video import VIDEO_ENCODER

LEAD = 0.15     # seconds into its beat before a line starts, once the picture has moved on
GAP = 0.25      # seconds of silence kept before the next line
END_PAD = 0.3   # seconds of silence kept at the very end of the video


@dataclass(frozen=True)
class Cue:
    """A line, placed in time.

    Attributes:
        line: The ``Line``.
        start: Seconds into the video at which it starts.
        end: Seconds into the video by which it must have finished.
    """

    line: Line
    start: float
    end: float

    @property
    def room(self):
        """Seconds the line may take."""
        return self.end - self.start


class Timeline:
    """A video's beats in seconds, counted in frames exactly as the video was rendered.

    Attributes:
        beats: The beats, in the order the video plays them.
        fps: Frames per second.
        tail: Seconds the encoder holds the last frame after the beats.
    """

    def __init__(self, beats, fps=FPS, tail=VIDEO_ENCODER.hold_last):
        """Creates the timeline; see the attributes."""
        self.beats = tuple(beats)
        self.fps = fps
        self.tail = tail

    @property
    def frames(self):
        """Every frame of the video: each beat's animated and held frames, then the tail."""
        return (sum(sum(beat.frames(self.fps)) for beat in self.beats)
                + round(self.tail * self.fps))

    @property
    def seconds(self):
        """The video's length."""
        return self.frames / self.fps

    @property
    def starts(self):
        """Seconds at which each beat starts."""
        starts, frame = [], 0
        for beat in self.beats:
            starts.append(frame / self.fps)
            frame += sum(beat.frames(self.fps))
        return tuple(starts)

    def cues(self, lines):
        """Places each line on its beat; it may last until just before the next line.

        Args:
            lines: The ``Line``s, in order. Each starts on the next beat with its step after
                the previous line's beat, so a step a video repeats can be spoken over twice.

        Returns:
            One ``Cue`` per line.

        Raises:
            ValueError: If a line's beat does not come after the previous line's.
        """
        steps, starts = [beat.step for beat in self.beats], self.starts
        placed, position = [], 0
        for line in lines:
            try:
                k = steps.index(line.beat, position)
            except ValueError:
                raise ValueError(f"no beat {line.beat!r} comes after beat {position} for the "
                                 f"line {line.text!r}") from None
            placed.append((line, starts[k] + LEAD))
            position = k + 1
        ends = [start - GAP for _, start in placed[1:]] + [self.seconds - END_PAD]
        return tuple(Cue(line, start, end)
                     for (line, start), end in zip(placed, ends, strict=True))
