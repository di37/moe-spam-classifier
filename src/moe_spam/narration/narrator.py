"""Voicing one rendered video: plan the lines, record what is missing, mix, and mux."""

import tempfile
from pathlib import Path

import imageio_ffmpeg

from moe_spam.errors import MoeSpamError
from moe_spam.narration.speech import ClipCache, SpeechClient, Voice
from moe_spam.narration.timeline import Timeline
from moe_spam.narration.track import build_track, decode, mux, write_wav
from moe_spam.paths import PATHS
from moe_spam.viz.encoder import FPS
from moe_spam.viz.video import VIDEO_ENCODER

HALF_CREDIT_MODELS = ("flash", "turbo")  # through the API these cost 0.5 credits a character


class Narrator:
    """Puts a narration script's lines into its video.

    Attributes:
        voice: How the lines are spoken.
        paths: Where the videos and the clips are.
        fps: Frames per second the videos were rendered at.
        tail: Seconds the encoder held each video's last frame.
        cache: The recorded clips.
    """

    def __init__(self, voice=None, paths=PATHS, fps=FPS, tail=VIDEO_ENCODER.hold_last,
                 client_factory=SpeechClient.from_environment):
        """Creates the narrator; ``client_factory`` is called only if a line must be recorded."""
        self.voice = voice or Voice()
        self.paths = paths
        self.fps = fps
        self.tail = tail
        self.cache = ClipCache(paths.audio, client_factory)

    def timeline(self, script):
        """Returns the ``Timeline`` of the script's video."""
        return Timeline(script.beats(), self.fps, self.tail)

    def report(self, script):
        """Returns the plan as text: each line's start, room, estimated length, and the cost.

        Nothing is recorded; lines already recorded cost nothing and are marked so.
        """
        cues = self.timeline(script).cues(script.lines())
        rows = [f"{script.video}: {len(cues)} lines (seconds: start, estimated length / room)"]
        for cue in cues:
            line = cue.line
            fit = ("fits" if line.estimate <= cue.room
                   else f"too long by about {line.estimate - cue.room:.1f} s")
            state = "recorded" if self.cache.has(self.voice, line.speech) else "new"
            rows.append(f"  {cue.start:5.1f}  {line.estimate:4.1f} / {cue.room:4.1f}  "
                        f"{fit:<24} {state:<9} {line.text}")
        new = [cue.line.speech for cue in cues if not self.cache.has(self.voice, cue.line.speech)]
        characters = sum(len(text) for text in new)
        rows.append(f"  {len(new)} line{'' if len(new) == 1 else 's'} to record, {characters} "
                    f"characters: about {self.credits(characters):g} credits with "
                    f"{self.voice.model_id}")
        return "\n".join(rows)

    def credits(self, characters):
        """Returns what recording ``characters`` costs in the service's credits, via the API."""
        rate = 0.5 if any(name in self.voice.model_id for name in HALF_CREDIT_MODELS) else 1
        return characters * rate

    def narrate(self, script):
        """Records the script's missing lines and writes the narrated copy of its video.

        Returns:
            The narrated video's path.

        Raises:
            MoeSpamError: If the video is not rendered, was rendered with other timing, or a
                line does not fit its room (then nothing is written).
        """
        video = self.paths.video(script.video).with_suffix(".mp4")
        timeline = self.timeline(script)
        self._check_video(video, timeline, script.render_command)
        cues = timeline.cues(script.lines())
        spent_before = self.cache.spent
        sounds = tuple(decode(self.cache.clip(self.voice, cue.line.speech)) for cue in cues)
        track = build_track(cues, sounds, timeline.seconds)
        out = self.paths.narrated_video(script.video)
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "narration.wav"
            write_wav(track, wav)
            mux(video, wav, out)
        print(f"wrote {out}: {len(cues)} lines, {self.cache.spent - spent_before} characters "
              f"recorded now")
        return out

    def _check_video(self, video, timeline, render_command):
        """Raises unless ``video`` exists with exactly the frames its beats make."""
        if not video.is_file():
            raise MoeSpamError(f"{video} not found: render it first with "
                               f"`moe-spam {render_command}`")
        frames, _ = imageio_ffmpeg.count_frames_and_secs(str(video))
        if frames != timeline.frames:
            raise MoeSpamError(f"{video} has {frames} frames, but its beats make "
                               f"{timeline.frames} at {self.fps} fps: render it again with "
                               f"`moe-spam {render_command}`")
