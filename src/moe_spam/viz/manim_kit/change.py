"""A change of scene, as every Manim video makes it.

The last scene's drawing and texts fade out over the first half of the change, then the next
scene's fade in over the second half, so the two are never on screen together. A change takes
``FADE`` of a beat. A scene's texts are its title (the note at the top right) and its caption,
where the matplotlib videos write them.
"""

from manim import FadeIn, VGroup

from moe_spam.viz.canvas import CAPTION_X, CAPTION_Y
from moe_spam.viz.manim_kit.layout import caption, note
from moe_spam.viz.manim_kit.stage import FadeAway, window

FADE = 0.12  # the share of a beat that the change from the last scene takes
NUDGE = 0.1  # how far (units) a shape slides as it fades in


def scene_texts(title, words, chars):
    """``(note, caption)``: a scene's title, top right, and ``words`` wrapped at ``chars``."""
    return note(title), caption(CAPTION_X, CAPTION_Y, words, chars)


def fade_out(shapes, fade=FADE):
    """The moves that take ``shapes`` off screen over the first half of a change (none if none)."""
    shapes = list(shapes)
    return [window(FadeAway(VGroup(*shapes)), 0, fade / 2)] if shapes else []


def retitle(old, title, words, chars, fade=FADE):
    """The last scene's texts ``old`` fade out, then the next scene's fade in.

    Returns:
        ``(note, caption, moves)``: the next scene's texts (as ``scene_texts``) and the moves.
    """
    texts = scene_texts(title, words, chars)
    return (*texts, [*fade_out(old, fade), window(FadeIn(VGroup(*texts)), fade / 2, fade)])
