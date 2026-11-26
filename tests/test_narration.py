"""Narration: lines placed on a video's beats, spoken by an AI voice, mixed into the video."""

import io
import json
import math
import subprocess
import urllib.error
import wave

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import Image

from moe_spam.cli.main import main
from moe_spam.errors import MoeSpamError
from moe_spam.narration.lines import CHARS_PER_SECOND, Line, spoken
from moe_spam.narration.narrator import Narrator
from moe_spam.narration.scripts.base import NarrationScript
from moe_spam.narration.speech import KEY_VARIABLE, ClipCache, SpeechClient, Voice
from moe_spam.narration.timeline import END_PAD, GAP, LEAD, Timeline
from moe_spam.narration.track import RATE, build_track, decode, mux, write_wav
from moe_spam.paths import ProjectPaths
from moe_spam.viz.encoder import VideoEncoder
from moe_spam.viz.video import Beat
from test_cli import MOE

BEATS = (Beat("a", 1.0, 0.5), Beat("b", 2.0, 0.0))  # at 10 fps: starts 0 and 1.5 s
FPS, TAIL = 10, 2.0  # the beats above last 3.5 s; with the tail, 5.5 s and 55 frames
SERVICE = "eleven"  # what readers of the messages should not see: the service's name


def tone(seconds, rate=RATE, freq=440.0):
    t = np.arange(round(seconds * rate)) / rate
    return (0.5 * np.sin(2 * math.pi * freq * t)).astype(np.float32)


def wav_bytes(seconds):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((tone(seconds) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def probe(path):
    """What ffmpeg says about a media file's streams."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    return subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True,
                          text=True).stderr


def silent_video(folder, frames, fps=FPS, tail=TAIL):
    """Encodes ``frames`` small frames plus the encoder's held tail, as the videos are made."""
    images = folder / "frames"
    images.mkdir(parents=True)
    for k in range(frames):
        Image.new("RGB", (32, 32), (k * 7 % 255, 40, 90)).save(images / f"{k}.png")
    base = folder / "media" / "tiny"
    VideoEncoder(fps=fps, hold_last=tail).encode(images, base)
    return base.with_suffix(".mp4")


class FakeClient:
    """Stands in for the text-to-speech service: answers every text with a tone ``seconds`` long."""

    def __init__(self, seconds=0.5):
        self.seconds = seconds
        self.texts = []

    def speak(self, voice, text):
        self.texts.append(text)
        return wav_bytes(self.seconds)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


TINY_LINES = (Line("a", "Hi [CLS]."), Line("b", "Bye."))


class TinyScript(NarrationScript):
    video = "tiny"
    render_command = "tiny-manim"

    def __init__(self, lines=TINY_LINES):
        self._lines = lines

    def beats(self):
        return BEATS

    def lines(self):
        return self._lines


def tiny_paths(tmp_path):
    return ProjectPaths(media=tmp_path / "media", audio=tmp_path / "audio")


def no_client():
    raise AssertionError("the API was asked for, but every clip should be cached")


# --- the lines -----------------------------------------------------------------------------

def test_spoken_spells_out_what_a_voice_would_misread():
    assert spoken("Its [CLS] goes to expert 2.") == "Its C-L-S goes to expert 2."
    assert spoken("MoE saves compute.") == "M-O-E saves compute."
    assert spoken("It is 2.1× slower.") == "It is 2.1 times slower."
    assert spoken("Tiny BERT + MoE") == "Tiny BERT plus M-O-E"
    assert Line("a", "[CLS] and MoE").speech == "C-L-S and M-O-E"


def test_a_line_estimates_how_long_it_takes_to_say():
    line = Line("a", "x" * 28)
    assert line.estimate == pytest.approx(28 / CHARS_PER_SECOND)


# --- the timeline ----------------------------------------------------------------------------

def test_timeline_starts_each_beat_after_the_frames_before_it():
    timeline = Timeline(BEATS, fps=FPS, tail=TAIL)
    assert timeline.starts == pytest.approx((0.0, 1.5))
    assert timeline.frames == 15 + 20 + 20
    assert timeline.seconds == pytest.approx(5.5)


def test_timeline_counts_frames_as_the_videos_do():
    beats = (Beat("a", 0.01, 0.04), Beat("b", 0.26, 0.0))
    # at least one animated frame per beat; held and animated frames are rounded
    assert Timeline(beats, fps=FPS, tail=0.0).frames == 1 + 0 + 3


def test_cues_give_each_line_the_room_until_the_next_line():
    first, second = Timeline(BEATS, fps=FPS, tail=TAIL).cues(TinyScript().lines())
    assert (first.start, first.end) == pytest.approx((LEAD, 1.5 + LEAD - GAP))
    assert (second.start, second.end) == pytest.approx((1.5 + LEAD, 5.5 - END_PAD))
    assert first.room == pytest.approx(first.end - first.start)


def test_cues_take_repeated_beats_in_order():
    timeline = Timeline(BEATS + BEATS, fps=FPS, tail=0.0)  # starts 0, 1.5, 3.5 and 5 s
    cues = timeline.cues((Line("a", "first"), Line("a", "second")))
    assert [cue.start for cue in cues] == pytest.approx([LEAD, 3.5 + LEAD])


def test_cues_refuse_a_line_whose_beat_never_comes():
    timeline = Timeline(BEATS, fps=FPS)
    with pytest.raises(ValueError, match="'c'"):
        timeline.cues((Line("c", "lost"),))
    with pytest.raises(ValueError, match="'a'"):  # a beat that has passed does not come back
        timeline.cues((Line("b", "x"), Line("a", "y")))


# --- speech ------------------------------------------------------------------------------------

def test_voice_request_carries_the_text_model_settings_and_seed():
    body = Voice(speed=1.1).request("Hello.")
    assert body["text"] == "Hello."
    assert body["model_id"] == "eleven_multilingual_v2"
    assert body["voice_settings"]["speed"] == 1.1
    assert isinstance(body["seed"], int)


@pytest.mark.parametrize("settings, match", [
    ({"speed": 1.5}, "speed"), ({"speed": 0.5}, "speed"),
    ({"stability": 1.2}, "stability"), ({"similarity": -0.1}, "similarity"),
])
def test_voice_refuses_settings_the_api_would_refuse(settings, match):
    with pytest.raises(ValueError, match=match):
        Voice(**settings)


def test_voice_key_changes_with_anything_that_changes_the_audio():
    assert Voice().key("Hi.") == Voice().key("Hi.")
    keys = {Voice().key("Hi."), Voice().key("Hello."), Voice(speed=1.1).key("Hi."),
            Voice(voice_id="other").key("Hi."), Voice(model_id="eleven_v3").key("Hi.")}
    assert len(keys) == 5


def test_speak_posts_the_request_and_returns_the_audio():
    sent = []

    def opener(request, timeout):
        sent.append(request)
        return FakeResponse(b"ID3audio")

    assert SpeechClient("secret", opener=opener).speak(Voice(voice_id="v1"), "Hi.") == b"ID3audio"
    request = sent[0]
    assert request.full_url == ("https://api.elevenlabs.io/v1/text-to-speech/v1"
                                "?output_format=mp3_44100_128")
    assert request.get_method() == "POST"
    assert request.get_header("Xi-api-key") == "secret"
    assert json.loads(request.data) == Voice(voice_id="v1").request("Hi.")


@pytest.mark.parametrize("status, body, match", [
    (401, {"detail": {"status": "invalid_api_key", "message": "Invalid API key"}}, KEY_VARIABLE),
    (422, {"detail": {"message": "text is too long"}}, "422.*text is too long"),
    (500, {"detail": "server trouble"}, "500.*server trouble"),
    (502, None, "502"),
])
def test_speak_explains_what_the_api_refused(status, body, match):
    payload = b"<html>" if body is None else json.dumps(body).encode()

    def opener(request, timeout):
        raise urllib.error.HTTPError(request.full_url, status, "error", {}, io.BytesIO(payload))

    with pytest.raises(MoeSpamError, match=match) as caught:
        SpeechClient("secret", opener=opener).speak(Voice(), "Hi.")
    assert SERVICE not in str(caught.value).lower()


def test_speak_reports_a_network_failure():
    def opener(request, timeout):
        raise urllib.error.URLError("no route to host")

    with pytest.raises(MoeSpamError, match="could not reach the text-to-speech service") as caught:
        SpeechClient("secret", opener=opener).speak(Voice(), "Hi.")
    assert SERVICE not in str(caught.value).lower()


def test_client_reads_its_key_from_the_environment():
    assert SpeechClient.from_environment({KEY_VARIABLE: "k"}).api_key == "k"
    with pytest.raises(MoeSpamError, match=KEY_VARIABLE) as caught:
        SpeechClient.from_environment({KEY_VARIABLE: " "})
    assert SERVICE not in str(caught.value).lower()


def test_cache_speaks_a_line_once_and_reuses_its_clip(tmp_path):
    client = FakeClient()
    cache = ClipCache(tmp_path, lambda: client)
    first = cache.clip(Voice(), "Hi.")
    assert cache.clip(Voice(), "Hi.") == first
    assert first.is_file() and first.suffix == ".mp3"
    assert client.texts == ["Hi."]
    assert cache.spent == 3  # characters sent to the API
    assert cache.has(Voice(), "Hi.") and not cache.has(Voice(), "Bye.")


def test_cache_needs_no_client_when_every_clip_is_there(tmp_path):
    ClipCache(tmp_path, FakeClient).clip(Voice(), "Hi.")
    cache = ClipCache(tmp_path, no_client)
    assert cache.clip(Voice(), "Hi.").is_file()
    assert cache.spent == 0


# --- the track ---------------------------------------------------------------------------------

def test_build_track_puts_each_clip_at_its_cue():
    cues = Timeline(BEATS, fps=FPS, tail=TAIL).cues(TinyScript().lines())
    sounds = (tone(0.5), tone(1.0))
    track = build_track(cues, sounds, seconds=5.5)
    assert len(track) == round(5.5 * RATE)
    first, second = (round(cue.start * RATE) for cue in cues)
    assert np.all(track[:first] == 0)
    assert np.abs(track[second + 100:second + 1000]).max() > 0.1
    assert np.all(track[second + len(sounds[1]):] == 0)
    assert np.abs(sounds[0]).max() == pytest.approx(0.5, abs=1e-3)  # the clips are not changed


def test_build_track_refuses_clips_that_run_into_the_next_line():
    cues = Timeline(BEATS, fps=FPS, tail=TAIL).cues(TinyScript().lines())
    with pytest.raises(MoeSpamError, match=r"Hi \[CLS\]\..*too long by 0\.75 s"):
        build_track(cues, (tone(2.0), tone(0.5)), seconds=5.5)


def test_decode_reads_back_what_write_wav_wrote(tmp_path):
    path = tmp_path / "tone.wav"
    write_wav(tone(0.25), path)
    samples = decode(path)
    assert len(samples) == round(0.25 * RATE)
    assert np.allclose(samples, tone(0.25), atol=1e-3)


def test_decode_reports_a_file_it_cannot_read(tmp_path):
    path = tmp_path / "broken.mp3"
    path.write_bytes(b"not audio")
    with pytest.raises(MoeSpamError, match="broken.mp3"):
        decode(path)


def test_mux_adds_the_track_to_a_copy_of_the_video(tmp_path):
    video = silent_video(tmp_path, frames=10)
    before = video.read_bytes()
    wav = tmp_path / "voice.wav"
    write_wav(tone(3.0), wav)
    out = tmp_path / "out.mp4"
    mux(video, wav, out)
    info = probe(out)
    assert "Video: h264" in info and "Audio: aac" in info
    assert video.read_bytes() == before


# --- the narrator ------------------------------------------------------------------------------

def test_narrator_voices_a_video_into_a_narrated_copy(tmp_path, capsys):
    silent_video(tmp_path, frames=35)  # 35 frames of beats + 20 held: the timeline's 55
    client = FakeClient(seconds=0.5)
    narrator = Narrator(Voice(), paths=tiny_paths(tmp_path), fps=FPS, tail=TAIL,
                        client_factory=lambda: client)
    capsys.readouterr()
    out = narrator.narrate(TinyScript())
    assert out == tmp_path / "media" / "tiny_narrated.mp4"
    assert "Audio: aac" in probe(out)
    assert client.texts == ["Hi C-L-S.", "Bye."]  # what is billed is the spoken text
    assert "2 lines, 13 characters recorded now" in capsys.readouterr().out
    narrator.narrate(TinyScript())  # the same narrator again: nothing new to record
    assert "2 lines, 0 characters recorded now" in capsys.readouterr().out
    again = Narrator(Voice(), paths=tiny_paths(tmp_path), fps=FPS, tail=TAIL,
                     client_factory=no_client)
    assert again.narrate(TinyScript()) == out  # every clip is reused


def test_narrator_asks_for_the_video_to_be_rendered_first(tmp_path):
    narrator = Narrator(Voice(), paths=tiny_paths(tmp_path), fps=FPS, tail=TAIL,
                        client_factory=no_client)
    with pytest.raises(MoeSpamError, match="moe-spam tiny-manim"):
        narrator.narrate(TinyScript())


def test_narrator_refuses_a_video_made_with_other_timing(tmp_path):
    silent_video(tmp_path, frames=20)
    narrator = Narrator(Voice(), paths=tiny_paths(tmp_path), fps=FPS, tail=TAIL,
                        client_factory=no_client)
    with pytest.raises(MoeSpamError, match="40 frames.*55"):
        narrator.narrate(TinyScript())


def test_narrator_checks_the_fit_before_mixing(tmp_path):
    silent_video(tmp_path, frames=35)
    narrator = Narrator(Voice(), paths=tiny_paths(tmp_path), fps=FPS, tail=TAIL,
                        client_factory=lambda: FakeClient(seconds=2.0))
    with pytest.raises(MoeSpamError, match="too long"):
        narrator.narrate(TinyScript())
    assert not (tmp_path / "media" / "tiny_narrated.mp4").exists()


def test_report_lists_every_line_with_its_room_and_what_it_costs(tmp_path):
    narrator = Narrator(Voice(), paths=tiny_paths(tmp_path), fps=FPS, tail=TAIL,
                        client_factory=FakeClient)
    long_line = Line("a", "This line is far too long for one second and a quarter.")
    report = narrator.report(TinyScript((long_line, Line("b", "Bye."))))
    assert "tiny" in report and long_line.text in report and "Bye." in report
    assert "too long" in report
    assert f"2 lines to record, {len(long_line.speech) + 4} characters" in report
    narrator.cache.clip(Voice(), "Bye.")
    assert "1 line to record" in narrator.report(TinyScript((long_line, Line("b", "Bye."))))


# --- the command -------------------------------------------------------------------------------

def test_narrate_dry_run_prints_the_plan_without_a_key(tiny_project, capsys, monkeypatch):
    monkeypatch.delenv(KEY_VARIABLE, raising=False)
    main(["train", "--steps", "2", "--no-video"])
    capsys.readouterr()
    assert main(["narrate", "how-it-works", MOE, "--dry-run", "--speed", "1.1"]) == 0
    out = capsys.readouterr().out
    assert "how_it_works_manim" in out and "characters" in out


@pytest.mark.parametrize("value", ["1.5", "0.6"])
def test_narrate_refuses_a_speed_the_api_would_refuse(capsys, value):
    with pytest.raises(SystemExit) as stop:
        main(["narrate", "why-moe", "--speed", value, "--dry-run"])
    assert stop.value.code == 2
    assert "must be from 0.7 to 1.2" in capsys.readouterr().err


def test_narrate_asks_for_the_rendered_video(tiny_project, capsys):
    main(["train", "--steps", "2", "--no-video"])
    capsys.readouterr()
    assert main(["narrate", "model-diagram", MOE]) == 1
    assert "moe-spam model-diagram-manim" in capsys.readouterr().err
