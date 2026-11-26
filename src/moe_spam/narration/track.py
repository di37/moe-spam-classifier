"""The narration track: clips decoded, laid on the video's timeline, and muxed into a copy."""

import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from moe_spam.errors import MoeSpamError

RATE = 44_100   # samples per second; the track is mono
FADE = 0.01     # seconds of fade at each end of a clip, so none starts or stops with a click
AUDIO_BITRATE = "192k"


def _ffmpeg(*args):
    """Runs ffmpeg quietly and returns what it wrote to standard output.

    Raises:
        MoeSpamError: With ffmpeg's own message, if it fails.
    """
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
               *map(str, args)]
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        raise MoeSpamError(result.stderr.decode(errors="replace").strip() or "ffmpeg failed")
    return result.stdout


def decode(path, rate=RATE):
    """Returns an audio file's sound as mono float32 samples at ``rate``.

    Raises:
        MoeSpamError: If the file cannot be read as audio.
    """
    try:
        raw = _ffmpeg("-i", path, "-f", "f32le", "-ac", "1", "-ar", rate, "-")
    except MoeSpamError as error:
        raise MoeSpamError(f"could not read the audio in {path}: {error}") from error
    return np.frombuffer(raw, dtype="<f4").copy()


def faded(samples, rate=RATE):
    """Returns a copy of ``samples`` that fades in and out over ``FADE`` seconds."""
    n = min(round(FADE * rate), len(samples) // 2)
    ramp = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
    middle = np.ones(len(samples) - 2 * n, dtype=np.float32)
    return samples * np.concatenate([ramp, middle, ramp[::-1]])


def build_track(cues, sounds, seconds, rate=RATE):
    """Lays each sound at its cue's start, on silence as long as the video.

    Args:
        cues: The ``Cue``s, in order.
        sounds: One array of samples per cue.
        seconds: The video's length.
        rate: Samples per second.

    Returns:
        The track's samples.

    Raises:
        MoeSpamError: Naming every line that would run past its cue's end, before any mixing.
    """
    lengths = [len(sound) / rate for sound in sounds]
    overruns = [f"{cue.line.text!r} (beat {cue.line.beat!r}) is too long by "
                f"{length - cue.room:.2f} s: {length:.2f} s of speech, {cue.room:.2f} s of room"
                for cue, length in zip(cues, lengths, strict=True) if length > cue.room]
    if overruns:
        raise MoeSpamError("some lines do not fit their scenes; shorten them:\n  "
                           + "\n  ".join(overruns))
    track = np.zeros(round(seconds * rate), dtype=np.float32)
    for cue, sound in zip(cues, sounds, strict=True):
        start = round(cue.start * rate)
        track[start:start + len(sound)] += faded(sound, rate)
    return np.clip(track, -1.0, 1.0)


def write_wav(samples, path, rate=RATE):
    """Writes ``samples`` (from -1 to 1) to a 16-bit mono WAV file."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).round().astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.tobytes())


def mux(video, track, out):
    """Writes ``out``: the video's picture, copied untouched, with ``track`` as its sound."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.stem + ".part" + out.suffix)  # never a half-written video
    _ffmpeg("-y", "-i", video, "-i", track, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
            "-c:a", "aac", "-b:a", AUDIO_BITRATE, "-movflags", "+faststart", partial)
    partial.replace(out)
