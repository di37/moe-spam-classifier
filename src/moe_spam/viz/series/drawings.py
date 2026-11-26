"""What the introduction and conclusion draw, scene by scene, on the full-frame panel.

Each function returns an ``Act``: the shapes a scene leaves on screen and the moves that
bring them in, timed as shares of the scene's beat, after the change from the last scene.
"""

import textwrap

from manim import RIGHT, UP, Create, FadeIn, GrowFromCenter, LaggedStart, VGroup

from moe_spam.viz.how_it_works.script import ROUTING, plain
from moe_spam.viz.manim_kit.change import NUDGE
from moe_spam.viz.manim_kit.marks import rect
from moe_spam.viz.manim_kit.shapes import TEXT_Z, arrow, badge, box, line, panel_box
from moe_spam.viz.manim_kit.stage import window
from moe_spam.viz.series.script import REPOSITORY, TITLE
from moe_spam.viz.style import AXIS, EXPERT_COLORS, HIGHLIGHT, INK, INK_2
from moe_spam.viz.why_moe_manim.bars import INTRO, Act, grow

MESSAGE_CHARS, MESSAGE_LINES = 40, 3  # a message card's text, wrapped and cut
MESSAGE_LABELS = ("Spam, from the test set", "Not spam, from the test set")
ROUTING_GLOSSES = ("the router's probabilities over the experts",
                   "the one expert that runs on the token (top-1)",
                   "its output, scaled by its probability")
CENTRE = 80.0  # the frame's middle, across


def write(panel, x, y, string, size, color=INK, **style):
    """``string`` at data ``(x, y)``, drawn above the boxes and panels it may sit on."""
    return panel.text(x, y, string, size, color, **style).set_z_index(TEXT_Z)


def expert_badges(panel, n_experts, y, size=5.0, pitch=8.0):
    """One badge per expert, numbered and in its colour, in a row centred on the frame."""
    return [badge(panel, CENTRE + (e - (n_experts - 1) / 2) * pitch, y, str(e + 1),
                  EXPERT_COLORS[e], size) for e in range(n_experts)]


def grow_in(shapes, start, end):
    """Shapes grow from their centres one after another, between ``start`` and ``end``."""
    return window(LaggedStart(*(GrowFromCenter(s) for s in shapes), lag_ratio=0.3), start, end)


def title_card(panel, n_experts, fade):
    """The series' title, what it builds, and one badge per expert."""
    start = fade / 2
    title = write(panel, CENTRE, 52, TITLE, 34, INK, weight="bold", ha="center", va="center")
    subtitle = write(panel, CENTRE, 42, "A tiny BERT whose feed-forward layers are mixtures of "
                                      "experts,\nbuilt and trained from scratch in PyTorch",
                          15, INK_2, ha="center", va="center", linespacing=1.4)
    badges = expert_badges(panel, n_experts, 30)
    return Act([title, subtitle, *badges],
               [window(FadeIn(title, shift=UP * NUDGE), start, 0.4),
                window(FadeIn(subtitle, shift=UP * NUDGE), 0.25, 0.55),
                grow_in(badges, 0.45, 0.85)])


def message_text(text):
    """A message as its card shows it: wrapped, cut to a few lines, never read as math."""
    lines = textwrap.wrap(text, MESSAGE_CHARS)
    if len(lines) > MESSAGE_LINES:
        lines = [*lines[:MESSAGE_LINES - 1], lines[MESSAGE_LINES - 1][:MESSAGE_CHARS - 1] + "…"]
    return plain("\n".join(lines))


def message_flow(panel, messages, fade):
    """Two test messages go into the model, and its verdict on each comes out."""
    start, model_y = fade / 2, 43
    model = box(panel, 88, model_y, 22, 14, "Tiny BERT\n+ MoE", fill=INK_2, fontsize=14)
    cards, arrows_in, arrows_out, verdicts = [], [], [], []
    for (text, p), label, y in zip(messages, MESSAGE_LABELS, (56, 30), strict=True):
        cards.append(VGroup(panel_box(panel, 6, y - 7, 64, y + 7, edge=AXIS),
                            write(panel, 8, y + 8.8, label, 10, INK_2, va="center"),
                            write(panel, 9, y + 4.6, message_text(text), 11, INK, va="top",
                                       linespacing=1.3)))
        side = model_y + (y - model_y) * 0.3
        arrows_in.append(arrow(panel, (65, y), (76.5, side)))
        arrows_out.append(arrow(panel, (99.5, side), (115.5, y)))
        called = "spam" if p > 0.5 else "not spam"
        verdicts.append(box(panel, 133, y, 34, 8, f"{called}  (p = {p:.3f})", lit=True,
                            fontsize=12))
    return Act([*cards, model, *arrows_in, *arrows_out, *verdicts],
               [window(FadeIn(VGroup(*cards), shift=UP * NUDGE), start, 0.3),
                window(Create(VGroup(*arrows_in)), 0.3, 0.45),
                window(FadeIn(model), 0.35, 0.5),
                window(Create(VGroup(*arrows_out)), 0.5, 0.62),
                window(FadeIn(VGroup(*verdicts), shift=RIGHT * NUDGE), 0.6, 0.8)])


def explainer(panel, n_experts, fade):
    """Beside the block: what a mixture of experts does, line by line as the tokens go."""
    heading = write(panel, 88, 60, "Mixture of experts", 16, INK, weight="bold", va="center")
    points = [write(panel, 88, 52 - 7 * k, f"•  {words}", 14, INK, va="center")
              for k, words in enumerate(("the router scores every expert",
                                         "only the top one runs on each token",
                                         f"{n_experts}× the weights, 1× the work"))]
    times = ((fade / 2, 0.25), (0.25, 0.4), (0.45, 0.6), (0.7, 0.85))
    return Act([heading, *points],
               [window(FadeIn(shape, shift=RIGHT * NUDGE), *span)
                for shape, span in zip([heading, *points], times, strict=True)])


def stat_cards(panel, stats, fade):
    """Three numbers from the trained model, each on its card."""
    cards = [VGroup(panel_box(panel, x - 21, 25, x + 21, 55, edge=AXIS),
                    write(panel, x, 44, value, 36, INK, weight="bold", ha="center", va="center"),
                    write(panel, x, 33, label, 13, INK_2, ha="center", va="center"))
             for x, (value, label) in zip((32, CENTRE, 128), stats, strict=True)]
    return Act(cards, [window(LaggedStart(*(FadeIn(c, shift=UP * NUDGE) for c in cards),
                                          lag_ratio=0.4), fade / 2, 0.6)])


def part_y(k, top=64.0, pitch=7.6):
    """Where the ``k``-th part's row is (from 0)."""
    return top - pitch * k


def roadmap(panel, parts, fade):
    """The series' parts, one row each, coming in one after another."""
    rows = [VGroup(badge(panel, 34, part_y(k), str(k + 1), INK_2, size=4.2),
                   write(panel, 39, part_y(k), part, 15, INK, va="center"))
            for k, part in enumerate(parts)]
    return Act(rows, [window(LaggedStart(*(FadeIn(r, shift=RIGHT * NUDGE) for r in rows),
                                         lag_ratio=0.5), fade / 2, 0.9)])


def start_here(panel, fade):
    """The first part's row is lit up, with "Start here" beside it."""
    y = part_y(0)
    lit = panel_box(panel, 29, y - 3.4, 112, y + 3.4, fill=HIGHLIGHT, edge=INK, lw=1.6)
    words = write(panel, 116, y, "Start here", 15, INK, weight="bold", va="center")
    return Act([lit, words], [window(FadeIn(lit), fade / 2, 0.35),
                              window(FadeIn(words, shift=RIGHT * NUDGE), 0.25, 0.5)])


def equations(panel, fade):
    """Top-1 routing's three equations, each with what it means under it."""
    pairs = [VGroup(write(panel, CENTRE, 60 - 16 * k, equation, 26, INK, ha="center",
                               va="center"),
                    write(panel, CENTRE, 53.5 - 16 * k, gloss, 13, INK_2, ha="center",
                               va="center"))
             for k, (equation, gloss) in enumerate(zip(ROUTING, ROUTING_GLOSSES, strict=True))]
    return Act(pairs, [window(LaggedStart(*(FadeIn(p, shift=UP * NUDGE) for p in pairs),
                                          lag_ratio=0.6), fade / 2, 0.75)])


def bar_chart(panel, heading, rows, fade, fmt="{:,}", colors=None, top=None, reference=None):
    """Horizontal bars that grow to their values, under a heading.

    Args:
        panel: The full-frame panel.
        heading: The chart's title.
        rows: ``(name, value)`` per bar, top first.
        fade: The share of the beat the change from the last scene takes.
        fmt: How a value is written beside its bar.
        colors: One colour per bar; ``INK_2`` for all if None.
        top: The value of a full-length bar; the largest value if None.
        reference: ``(value, label)`` of a dotted line across the bars, or None.
    """
    label_x, bar_x, length, first_y, pitch, half = 30.0, 74.0, 60.0, 54.0, 9.0, 2.2
    top = top or max(value for _, value in rows)
    colors = colors or [INK_2] * len(rows)
    title = write(panel, label_x, 65, heading, 16, INK, weight="bold", va="center")
    labels, bars, values = [], [], []
    for k, ((name, value), color) in enumerate(zip(rows, colors, strict=True)):
        y, width = first_y - pitch * k, length * value / top
        labels.append(write(panel, label_x, y, name, 14, INK, va="center"))
        bars.append(rect(panel, bar_x, y - half, width, 2 * half, color))
        values.append(write(panel, bar_x + width + 1.5, y, fmt.format(value), 14, INK,
                                 va="center"))
    start = fade / 2
    moves = [window(FadeIn(title, shift=UP * NUDGE), start, start + INTRO),
             *grow(labels, bars, values, start, 0.6)]
    shapes = [title, *labels, *bars, *values]
    if reference is not None:
        value, words = reference
        x, bottom = bar_x + length * value / top, first_y - pitch * (len(rows) - 0.4)
        mark = VGroup(line(panel, [(x, bottom), (x, first_y + pitch * 0.5)], INK_2, 1.3,
                           dotted=True),
                      write(panel, x, first_y + pitch * 0.75, words, 11, INK_2, ha="center",
                                 va="center"))
        shapes.append(mark)
        moves.append(window(FadeIn(mark), 0.65, 0.8))
    return Act(shapes, moves)


def thanks_card(panel, n_experts, fade):
    """Thank you, and where the code is."""
    start = fade / 2
    thanks = write(panel, CENTRE, 50, "Thank you for watching", 36, INK, weight="bold",
                        ha="center", va="center")
    repository = write(panel, CENTRE, 39, REPOSITORY, 18, INK, ha="center", va="center")
    note = write(panel, CENTRE, 32, "The code, the exercises and every number of this series",
                      13, INK_2, ha="center", va="center")
    badges = expert_badges(panel, n_experts, 21)
    return Act([thanks, repository, note, *badges],
               [window(FadeIn(thanks, shift=UP * NUDGE), start, 0.35),
                window(FadeIn(VGroup(repository, note), shift=UP * NUDGE), 0.3, 0.55),
                grow_in(badges, 0.5, 0.8)])
