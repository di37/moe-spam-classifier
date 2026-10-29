"""Manim animations on the project's timeline, written as the frames the encoder takes.

A ``ManimVideo`` says what happens in each beat as Manim animations. The stage plays a beat
for exactly the frames ``Beat.frames`` gives it, its last frame at the animations' end, and
then holds that frame, as ``Video.render`` does with matplotlib frames: a Manim video lasts
exactly as long as its matplotlib twin, and is encoded the same way.

Manim draws each frame with Cairo at the video's size. Its own media folders go to a
temporary folder, so nothing but the frames is written.

The stage plays a beat the way ``Scene.play`` does inside (``compile_animation_data``,
``begin_animations``, ``update_to_time``, then ``finish`` and ``clean_up_from_scene``), with the
project's frame times instead of Manim's. Those are Manim's own methods, not its documented
API: this is tested on Manim 0.22.1, and the version is pinned below 0.23.
"""

import random
import tempfile
from abc import ABC, abstractmethod

import numpy as np
from manim import Add, FadeOut, Group, Scene, Succession, Wait, tempconfig
from manim.animation.animation import prepare_animation
from PIL import Image

from moe_spam.paths import PATHS
from moe_spam.viz.canvas import JPEG_QUALITY
from moe_spam.viz.manim_kit.layout import FRAME_HEIGHT, FRAME_WIDTH
from moe_spam.viz.style import FIGURE_PX, SURFACE
from moe_spam.viz.video import FPS, FrameWriter, encode_frames

SEED = 0  # Manim seeds Python's and numpy's random generators when it makes a scene


class FadeAway(FadeOut):
    """``FadeOut`` that takes its shapes off screen wherever they are on it.

    Manim's ``FadeOut`` of a group removes only the group itself, so shapes that went on screen
    on their own, or inside another group, would come back once it ends.
    """

    def clean_up_from_scene(self, scene):
        """Takes every shape of the faded group off screen, then undoes the fade on them."""
        scene.remove(*self.mobject.get_family())
        self.interpolate(0)


def window(animation, start, end, adding=()):
    """Runs ``animation`` from ``start`` to ``end`` of its beat (fractions), still around it.

    Nothing goes on screen before the window starts: then an animation that brings its shapes
    in (``FadeIn``, ``Write``, ``Create``...) adds them, and so does ``adding``, for shapes that
    another animation moves in. Shapes already on screen keep their place in the drawing order.
    """
    parts = [Wait(run_time=start)] if start > 0 else []
    if adding:
        parts.append(Add(*adding))
    parts.append(prepare_animation(animation).set_run_time(end - start))
    if end < 1:
        parts.append(Wait(run_time=1 - end))
    # The scene adds an animation's group up front; an empty one puts nothing on screen early
    # (the stage takes these empty groups away again after the beat).
    return Succession(*parts, group=Group())


class ManimVideo(ABC):
    """A video drawn by Manim, beat by beat.

    Attributes:
        name: The video's name: its frames go to ``frames/<name>/``, the video to
            ``media/<name>.mp4`` and ``.gif``.
        paths: Where the frames and the video go.
        fps: Frames per second.
        size: The frame size in pixels; the picture is the same at any size.
    """

    name = "manim_video"

    def __init__(self, paths=PATHS, fps=FPS, size=FIGURE_PX):
        """Creates the video; see the attributes."""
        self.paths = paths
        self.fps = fps
        self.size = tuple(size)

    @abstractmethod
    def timeline(self, scene):
        """Yields ``(beat, animations)`` in order; ``scene`` holds what is on screen.

        Each beat's animations are made once the beat before has finished, so they can start
        from what is on screen. A beat without animations shows the screen as it is.
        """

    def check(self):
        """Raises if the video cannot be drawn; runs before any old frame is deleted."""
        return None

    def run(self, frame=None, beat_done=None):
        """Plays the timeline.

        Args:
            frame: Called with the scene at each animated frame, or None.
            beat_done: Called with ``(beat, scene)`` after each beat's last frame, or None.
        """
        # Manim seeds Python's and numpy's generators; the rest of the program keeps its own.
        states = random.getstate(), np.random.get_state()
        try:
            with tempfile.TemporaryDirectory() as media, tempconfig(self._config(media)):
                scene = Scene()
                for beat, animations in self.timeline(scene):
                    self._play(scene, beat, animations, frame)
                    if beat_done is not None:
                        beat_done(beat, scene)
        finally:
            random.setstate(states[0])
            np.random.set_state(states[1])

    def render(self, frame_dir=None):
        """Draws every frame; returns how many there are.

        Args:
            frame_dir: Where the frames go; ``frames/<name>/`` by default.
        """
        self.check()
        writer = FrameWriter(frame_dir or self.paths.frame_dir(self.name))
        writer.clear()
        number = 0

        def save(scene):
            nonlocal number
            capture(scene).save(writer.path(number), quality=JPEG_QUALITY)
            number += 1

        def hold(beat, scene):
            nonlocal number
            number = writer.hold(number - 1, beat.frames(self.fps)[1])

        self.run(save, hold)
        return number

    def encode(self, frame_dir=None, out_base=None):
        """Turns the rendered frames into a video and a GIF, as every other video is."""
        encode_frames(self.fps, frame_dir or self.paths.frame_dir(self.name),
                      out_base or self.paths.video(self.name))

    def _play(self, scene, beat, animations, frame):
        """Plays one beat's animations over its frames, ending on their final state."""
        frames, _ = beat.frames(self.fps)
        run_time = frames / self.fps
        if animations:
            scene.compile_animation_data(*animations, run_time=run_time)
            scene.begin_animations()
        for i in range(frames):
            if animations:
                scene.update_to_time(run_time * (i + 1) / frames)
            if frame is not None:
                frame(scene)
        if animations:
            for animation in scene.animations:
                animation.finish()
                animation.clean_up_from_scene(scene)
            scene.remove(*(m for m in scene.mobjects if not m.submobjects and not m.has_points()))

    def _config(self, media):
        width, height = self.size
        return {"media_dir": media, "write_to_movie": False, "save_last_frame": False,
                "disable_caching": True, "log_to_file": False, "pixel_width": width,
                "pixel_height": height, "frame_width": FRAME_WIDTH, "frame_height": FRAME_HEIGHT,
                "frame_rate": self.fps, "background_color": SURFACE, "progress_bar": "none",
                "verbosity": "WARNING", "seed": SEED}


def capture(scene):
    """The scene as it is now, drawn whole (so overlaps keep their order), as an RGB image."""
    renderer = scene.renderer
    renderer.update_frame(scene)
    return Image.fromarray(renderer.get_frame()).convert("RGB")
