"""A change of scene in the Manim videos: the old texts and drawing out, then the new in."""

import textwrap

import pytest

manim = pytest.importorskip("manim")

from moe_spam.viz.canvas import CAPTION_X, CAPTION_Y, FOOTER_MARGIN, TITLE_Y  # noqa: E402
from moe_spam.viz.manim_kit.change import FADE, fade_out, retitle, scene_texts  # noqa: E402
from moe_spam.viz.manim_kit.layout import layout_point  # noqa: E402
from moe_spam.viz.manim_kit.stage import ManimVideo  # noqa: E402
from moe_spam.viz.video import Beat  # noqa: E402

WORDS = "The router sends every token to one expert, and only that expert works on it."


def test_a_scene_has_its_title_top_right_and_its_caption_where_the_frames_hang_it():
    words, caption = scene_texts("3. Experts and a router", WORDS, 40)
    assert words.source == "3. Experts and a router"
    assert words.anchor == pytest.approx(layout_point(1 - FOOTER_MARGIN, TITLE_Y))
    assert caption.source == "\n".join(textwrap.wrap(WORDS, 40))
    assert caption.anchor == pytest.approx(layout_point(CAPTION_X, CAPTION_Y))


def test_nothing_to_take_away_needs_no_move():
    assert fade_out([]) == [] and fade_out(iter(())) == []


class Change(ManimVideo):
    """One beat that changes from an old scene's texts and drawing to the next scene's."""

    name = "change"

    def timeline(self, scene):
        old = scene_texts("old", "the last scene", 40)
        drawing = manim.Square(fill_opacity=1)
        scene.add(*old, drawing)
        self.new_note, self.new_caption, moves = retitle(old, "new", "the next scene", 40)
        self.old = [*old, drawing]
        yield Beat("change", 1.0, 0.0), [*moves, *fade_out([drawing])]


def opacity(mob):
    return max(m.get_fill_opacity() for m in mob.family_members_with_points())


def test_the_old_scene_is_gone_before_the_next_one_comes_in():
    video, seen = Change(fps=10, size=(32, 18)), []

    def frame(scene):
        on = scene.get_mobject_family_members()
        seen.append((any(m in on and opacity(m) > 0 for m in video.old),
                     any(m in on and opacity(m) > 0 for m in (video.new_note, video.new_caption))))

    video.run(frame=frame)
    for old, new in seen:
        assert not (old and new)  # never on screen together
    changed = next(i for i, (old, new) in enumerate(seen) if new)
    assert changed <= round(FADE * len(seen)) and seen[-1] == (False, True)
