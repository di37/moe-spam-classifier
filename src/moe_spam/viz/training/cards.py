"""The training lesson's chapters around the dashboard: title, data, prediction and takeaway.

They use the project's look: ink text on the surface colour, expert colours only for experts.
"""

import textwrap

import numpy as np

from moe_spam.training.history import TokenRow
from moe_spam.viz.canvas import CAPTION_X, CAPTION_Y
from moe_spam.viz.panels import draw_tokens
from moe_spam.viz.style import AXIS, EXPERT_COLORS, GRID, INK, INK_2, MONO, MUTED
from moe_spam.viz.training.frames import CAPTION_CHARS, TITLE, balancing_label
from moe_spam.viz.training.story import ROUTED_LAYER, p_text
from moe_spam.viz.video import ease

CARD_LEFT = 0.08
TITLE_Y, SUBTITLE_Y, OBJECTIVE_Y, ROADMAP_Y = 0.66, 0.59, 0.53, 0.22
TAKEAWAY_LABEL_Y, HEADLINE_Y, FACTS_Y, FACT_PITCH, LIMITATION_Y = 0.72, 0.64, 0.53, 0.065, 0.33
EXAMPLES_X, EXAMPLE_TEXT_X = 0.55, 0.6
EXAMPLES_HEADING_Y, EXAMPLES_Y, EXAMPLE_PITCH = 0.7, 0.62, 0.2
VERDICT_X, VERDICT_Y, TRUTH_Y = 0.62, 0.36, 0.3
ROUTER_REVEAL, VERDICT_REVEAL = (0.2, 0.4), (0.6, 0.25)  # (start, length) within the chapter
OBJECTIVE_CHARS = 95
EXAMPLE_CHARS = 58
LIMITATION_CHARS = 110
DATA_RECT = [0.06, 0.3, 0.38, 0.36]
TOKENS_RECT = [0.04, 0.3, 0.5, 0.48]
ROUTER_RECT = [0.62, 0.5, 0.33, 0.27]


def draw_title(canvas, story, roadmap, t):
    """The opening card: the run, what to watch, and the chapters to come."""
    fade = ease(t)
    canvas.text(CARD_LEFT, TITLE_Y, TITLE, fontsize=30, weight="bold", color=INK, alpha=fade)
    label = balancing_label(story.facts.aux_weight)
    canvas.text(CARD_LEFT, SUBTITLE_Y, label[0].upper() + label[1:], fontsize=20, color=INK_2,
                alpha=fade)
    objective = "\n".join(textwrap.wrap(story.objective(), OBJECTIVE_CHARS))
    canvas.text(CARD_LEFT, OBJECTIVE_Y, objective,
                fontsize=16, color=INK_2, va="top", linespacing=1.5, alpha=fade)
    canvas.text(CARD_LEFT, ROADMAP_Y, "  →  ".join(roadmap), fontsize=14, color=MUTED, alpha=fade)


def draw_data(canvas, story, examples, chapter, t):
    """The split, as two bars of spam and ham, and the dashboard's two example messages."""
    f = story.facts
    canvas.title(TITLE, chapter)
    canvas.caption(CAPTION_X, CAPTION_Y, story.data_caption(), CAPTION_CHARS)
    ax = canvas.axes(DATA_RECT)
    grow = ease(t * 1.5)
    rows = (("held out for testing", f.n_spam, f.n_ham), ("to learn from", f.train_spam,
                                                          f.n_train - f.train_spam))
    for y, (name, spam, ham) in enumerate(rows):
        ax.barh(y, spam * grow, color=INK, height=0.5)
        ax.barh(y, ham * grow, left=spam * grow, color=AXIS, height=0.5)
        ax.text(0, y + 0.42, f"{name}: {spam + ham:,} messages", fontsize=13, color=INK)
        ax.text((spam + ham) * grow, y, f"  {spam:,} spam · {ham:,} ham", fontsize=12,
                color=INK_2, va="center")
    ax.set_xlim(0, 1.45 * max(spam + ham for _, spam, ham in rows))
    ax.set_ylim(-0.6, 1.9)
    ax.axis("off")
    canvas.heading(EXAMPLES_X, EXAMPLES_HEADING_Y, "Two of the test messages the dashboard follows")
    for i, row in enumerate(examples):
        y = EXAMPLES_Y - i * EXAMPLE_PITCH
        words = " ".join(row.words[1:])  # without the [CLS] the model adds
        canvas.text(EXAMPLES_X, y, row.label, fontsize=13, weight="bold", color=INK,
                    alpha=ease(t * 2))
        canvas.text(EXAMPLE_TEXT_X, y, "\n".join(textwrap.wrap(words, EXAMPLE_CHARS)), family=MONO,
                    fontsize=13, color=INK_2, va="top", linespacing=1.4, alpha=ease(t * 2 - i))


def draw_prediction(canvas, story, chapter, t):
    """One unseen message through the final model: its tokens, layer 2's router, the verdict."""
    trace = story.trace
    canvas.title(TITLE, chapter)
    canvas.caption(CAPTION_X, CAPTION_Y, story.prediction_caption(), CAPTION_CHARS)
    label = "spam" if story.is_spam else "ham"
    row = TokenRow(label, tuple(trace.words), tuple(trace.experts[0]), trace.p_spam)
    ax = canvas.axes(TOKENS_RECT)
    draw_tokens(ax, [row])
    ax.set_title("Layer 1: the expert that processes each token", fontsize=12)
    start, length = ROUTER_REVEAL
    _draw_router(canvas.axes(ROUTER_RECT), trace.cls_probs[ROUTED_LAYER], story.cls_expert,
                 ease((t - start) / length))
    start, length = VERDICT_REVEAL
    if t > start:
        called, verdict = story.verdict
        shown = ease((t - start) / length)
        canvas.text(VERDICT_X, VERDICT_Y, f"p(spam) = {p_text(trace.p_spam)}  →  {called}",
                    fontsize=22, weight="bold", color=INK, alpha=shown)
        canvas.text(VERDICT_X, TRUTH_Y, f"true label: {label}  ·  the model is {verdict}",
                    fontsize=16, color=INK_2, alpha=shown)


def _draw_router(ax, probs, chosen, grow):
    """Layer 2's router probabilities for [CLS], one bar per expert, the chosen one outlined."""
    experts = np.arange(len(probs))
    ax.barh(experts, np.asarray(probs) * grow, color=EXPERT_COLORS[:len(probs)], height=0.6,
            edgecolor=[INK if e == chosen else "none" for e in experts], linewidth=1.6)
    for e, p in zip(experts, probs, strict=True):
        ax.text(p * grow + 0.02, e, f"{p:.0%}", va="center", fontsize=12, color=INK_2)
    ax.set_yticks(experts, [f"expert {e + 1}" for e in experts])
    ax.set_xlim(0, 1.15)
    ax.set_ylim(len(probs) - 0.4, -0.6)
    ax.set_xticks([])
    ax.grid(axis="x", color=GRID)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("Layer 2 router: where [CLS] is sent", fontsize=12)


def draw_takeaway(canvas, story, t):
    """The closing card: what the run showed, in its own numbers, and its limitation."""
    fade = ease(t)
    headline, lines, limitation = story.takeaway()
    canvas.text(CARD_LEFT, TAKEAWAY_LABEL_Y,
                f"TAKEAWAY  ·  {balancing_label(story.facts.aux_weight)}", fontsize=14,
                weight="bold", color=MUTED, alpha=fade)
    canvas.text(CARD_LEFT, HEADLINE_Y, headline, fontsize=30, weight="bold", color=INK, alpha=fade)
    for i, line in enumerate(lines):
        canvas.text(CARD_LEFT, FACTS_Y - i * FACT_PITCH, line, fontsize=18, color=INK, alpha=fade)
    canvas.text(CARD_LEFT, LIMITATION_Y, "\n".join(textwrap.wrap(limitation, LIMITATION_CHARS)),
                fontsize=15, color=INK_2, va="top", linespacing=1.4, alpha=fade)
