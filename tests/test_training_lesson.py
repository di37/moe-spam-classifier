import os
import textwrap

import numpy as np
import pytest
from PIL import Image

from moe_spam.analysis.trace import MessageTrace
from moe_spam.training.history import FrameState, History, TokenRow
from moe_spam.viz.canvas import Canvas
from moe_spam.viz.style import FIGURE_PX, FOOTER, SOURCE_NOTE
from moe_spam.viz.training.frames import CAPTION_CHARS, TrainingFrames
from moe_spam.viz.training.lesson import CHAPTERS, TRAINING_SECONDS, TrainingLesson, spread
from moe_spam.viz.training.story import (
    LessonFacts,
    TrainingStory,
    phase_bounds,
    routing,
    share_trend,
)

GROUPS = ("[CLS]", "words", "numbers")
N_TEST, N_SPAM = 60, 12
STEPS = (0, 25, 50, 75, 100, 125, 150, 175, 200)


def state(rng):
    examples = (
        TokenRow("ham", ("[CLS]", "see", "you", "at", "lunch", "?"), (0, 1, 1, 2, 1, 0), 0.01),
        TokenRow("spam", ("[CLS]", "win", "a", "£", "900", "prize", "!", "call", "09061701461"),
                 (2, 0, 1, 2, 2, 0, 1, 0, 2), 0.993),
    )
    return FrameState(cls_probs=rng.dirichlet(np.full(3, 30.0), size=N_TEST),
                      is_spam=np.arange(N_TEST) < N_SPAM, wrong=rng.random(N_TEST) < 0.05,
                      examples=examples, group_shares=rng.dirichlet(np.ones(3), size=len(GROUPS)))


def make_history(busiest_end=0.36):
    """Errors fall step by step; layer 2's busiest expert grows from a third to ``busiest_end``."""
    history, rng = History(), np.random.default_rng(0)
    for i, step in enumerate(STEPS):
        top = 1 / 3 + (busiest_end - 1 / 3) * i / (len(STEPS) - 1)
        layer2 = np.array([top, (1 - top) / 2, (1 - top) / 2])
        history.log(step, {"train BCE": 0.7 / (i + 1), "test BCE": 0.7 / (i + 1)},
                    {"spam missed": 12 - i, "ham flagged": max(0, 6 - 2 * i)},
                    [np.full(3, 1 / 3), layer2], {"aux loss": 1.0})
        history.keep(step, state(rng))
    return history


def make_trace(p_spam=0.97, cls_expert=1):
    words = ("[CLS]", "win", "a", "free", "prize", "now")
    probs = np.full(3, 0.1)
    probs[cls_expert] = 0.8
    return MessageTrace(text="win a free prize now", words=words, tokens=words,
                        embeddings=np.zeros((len(words), 8)),
                        cls_attention=(np.full(len(words), 1 / len(words)),) * 2,
                        experts=((0, 1, 2, 0, 1, 2), (cls_expert, 0, 0, 1, 1, 2)),
                        cls_probs=(np.array([0.5, 0.3, 0.2]), probs), p_spam=p_spam)


def facts(history, aux_weight=0.01):
    return LessonFacts.of(history, total_steps=STEPS[-1], aux_weight=aux_weight, seed=0,
                          n_train=240, train_spam=60, n_test=N_TEST, n_spam=N_SPAM)


def lesson(aux_weight=0.01, fps=30, busiest_end=0.36, **trace):
    history = make_history(busiest_end)
    frames = TrainingFrames(history, total_steps=STEPS[-1], n_spam=N_SPAM, n_ham=N_TEST - N_SPAM,
                            group_labels=GROUPS, aux_weight=aux_weight)
    story = TrainingStory(facts(history, aux_weight), make_trace(**trace), is_spam=True)
    return TrainingLesson(frames, story, name="training_test", fps=fps)


def chapter_frames(video):
    counts = {}
    for _, beats in video.segments():
        for beat in beats:
            counts[beat.step] = counts.get(beat.step, 0) + sum(beat.frames(video.fps))
    return counts


def test_the_lesson_plays_every_chapter_in_order_for_about_a_minute():
    video = lesson()
    order = [beat.step for _, beats in video.segments() for beat in beats]
    assert [c for i, c in enumerate(order) if i == 0 or c != order[i - 1]] == list(CHAPTERS)
    assert 55 <= sum(chapter_frames(video).values()) / video.fps <= 90


def test_every_kept_step_is_drawn_once_and_held_never_interpolated():
    video = lesson()
    training = [(context, beats) for context, beats in video.segments()
                if beats[0].step == "training"]
    assert [context for context, _ in training] == list(range(len(STEPS)))
    assert all(beats[0].frames(video.fps)[0] == 1 for _, beats in training)  # one drawing each
    assert chapter_frames(video)["training"] == TRAINING_SECONDS * video.fps


def test_spread_shares_frames_evenly_and_never_drops_a_step():
    assert sum(spread(10, 4)) == 10 and sorted(spread(10, 4)) == [2, 2, 3, 3]
    assert sum(spread(720, 161)) == 720 and min(spread(720, 161)) >= 4
    assert spread(3, 5) == (1, 1, 1, 1, 1)


def test_phases_cover_every_kept_step_and_chain_end_to_start():
    bounds = phase_bounds(161)
    assert bounds[0][0] == 0 and bounds[-1][1] == 160 and len(bounds) == 4
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:], strict=False))
    assert phase_bounds(2) == ((0, 1),)


def test_training_captions_quote_the_history_at_both_ends_of_their_phase():
    history = make_history()
    story = TrainingStory(facts(history), make_trace(), is_spam=True)
    first, last = phase_bounds(len(STEPS))[1]
    caption = story.training_caption(first)
    errors = [12 - i + max(0, 6 - 2 * i) for i in range(len(STEPS))]
    assert f"Steps {STEPS[first]:,}–{STEPS[last]:,}" in caption
    assert f"{errors[first]} → {errors[last]}" in caption and "fall" in caption
    busiest = [snap.busiest(1) for snap in story.facts.snapshots]
    assert f"{busiest[first]:.0%} → {busiest[last]:.0%}" in caption
    assert "adds a cost that grows when tokens pile onto one expert" in caption


def test_without_balancing_the_captions_say_nothing_pushes_back():
    story = TrainingStory(facts(make_history(0.8), aux_weight=0), make_trace(), is_spam=True)
    assert "Nothing in the loss asks for an even split" in story.training_caption(0)
    headline, lines, _ = story.takeaway()
    assert headline == "Without load balancing, the router leans on one expert."
    assert "80%" in lines[0]


def test_the_takeaway_follows_the_numbers_not_the_setting():
    balanced = TrainingStory(facts(make_history(0.36)), make_trace(), is_spam=True)
    assert balanced.takeaway()[0] == "With load balancing, all 3 experts share the work."
    shared = TrainingStory(facts(make_history(0.4), aux_weight=0), make_trace(), is_spam=True)
    assert shared.takeaway()[0] == "Without load balancing, the experts still shared the work."


def test_the_prediction_caption_is_the_models_own_trace():
    caption = TrainingStory(facts(make_history()), make_trace(p_spam=0.97, cls_expert=1),
                            is_spam=True).prediction_caption()
    assert "expert 2 with probability 80%" in caption and "p(spam) = 0.970" in caption
    assert "calls it spam: right" in caption
    assert "picked for readability among those the model gets right" in caption
    wrong = TrainingStory(facts(make_history()), make_trace(p_spam=0.2), is_spam=True)
    assert "calls it ham: wrong" in wrong.prediction_caption()
    assert "among those the model gets right" not in wrong.prediction_caption()
    assert "An unseen test message the model gets wrong" in wrong.prediction_caption()


def test_the_verdict_follows_the_models_own_rule_and_the_printed_digits_agree():
    story = TrainingStory(facts(make_history()), make_trace(p_spam=0.4996), is_spam=True)
    assert story.verdict == ("ham", "wrong")  # logits > 0, i.e. p(spam) > 0.5, means spam
    assert "p(spam) = 0.4996" in story.prediction_caption()  # never a "0.500" called ham
    assert TrainingStory(facts(make_history()), make_trace(p_spam=0.5), True).verdict[0] == "ham"


@pytest.mark.parametrize("shares, kind", [
    ((0.36, 0.32, 0.32), "even"), ((0.40, 0.30, 0.30), "even"), ((0.43, 0.43, 0.14), "uneven"),
    ((0.40, 0.40, 0.20), "uneven"), ((0.50, 0.50, 0.00), "unused"),
    ((0.80, 0.18, 0.02), "dominant"),
    ((0.55, 0.25, 0.20), "uneven"),
])
def test_routing_is_judged_on_every_share_not_only_the_busiest(shares, kind):
    assert routing(np.array(shares)) == kind


@pytest.mark.parametrize("shares, aux, headline", [
    ((0.40, 0.40, 0.20), 0.01, "Even with load balancing, the experts are not evenly used."),
    ((0.55, 0.25, 0.20), 0.01, "Even with load balancing, the experts are not evenly used."),
    ((0.50, 0.50, 0.00), 0.0, "Without load balancing, one expert is left almost unused."),
    ((0.55, 0.25, 0.20), 0.0, "Without load balancing, the experts are unevenly used."),
])
def test_the_final_caption_and_the_takeaway_agree(shares, aux, headline):
    history = make_history()
    history.loads[-1] = (np.full(3, 1 / 3), np.array(shares))
    story = TrainingStory(facts(history, aux_weight=aux), make_trace(), is_spam=True)
    assert story.takeaway()[0] == headline
    assert "near an even split" not in story.final_caption()


def test_a_trend_is_judged_at_the_precision_it_is_printed():
    assert share_trend(0.3412, 0.3449) == "stays"
    assert share_trend(0.34, 0.37) == "grows" and share_trend(0.37, 0.34) == "shrinks"


def test_captions_fit_two_lines_even_with_the_real_datasets_counts():
    history = make_history()
    big = LessonFacts.of(history, total_steps=800, aux_weight=0.01, seed=0, n_train=4_110,
                         train_spam=496, n_test=1_027, n_spam=124)
    story = TrainingStory(big, make_trace(), is_spam=True)
    captions = [story.data_caption(), story.start_caption(), story.final_caption(),
                story.prediction_caption(), *(story.training_caption(i) for i in range(len(STEPS)))]
    for caption in captions:
        assert len(textwrap.wrap(caption, CAPTION_CHARS)) <= 2, caption


def test_final_and_start_captions_use_the_first_and_last_logged_numbers():
    story = TrainingStory(facts(make_history()), make_trace(), is_spam=True)
    start = story.start_caption()
    assert "18 of 60 test messages are wrong (12 spam missed, 6 ham flagged)" in start
    last = len(STEPS) - 1
    assert f"{12 - last} of 60 test messages wrong" in story.final_caption()
    assert f"{1 - (12 - last) / N_TEST:.1%} accuracy" in story.final_caption()


def test_each_chapter_draws_a_full_size_frame_with_its_text_inside(tmp_path):
    video = lesson(fps=2)
    n = video.render(tmp_path / "frames")
    files = sorted(os.listdir(tmp_path / "frames"))
    assert len(files) == n == sum(chapter_frames(video).values())
    with Image.open(tmp_path / "frames" / files[-1]) as img:
        assert img.size == FIGURE_PX


@pytest.mark.parametrize("chapter", ["title", "data", "start", "final", "prediction", "takeaway"])
def test_no_chapter_text_runs_off_the_frame(chapter):
    video = lesson()
    context, beat = next((c, b) for c, beats in video.segments() for b in beats
                         if b.step == chapter)
    with Canvas() as canvas:
        video.draw(canvas, context, beat, 1.0)
        figure = canvas.figure
        figure.draw_without_rendering()
        renderer = figure.canvas.get_renderer()
        frame = figure.bbox
        drawn = [*figure.texts, *(t for ax in figure.axes for t in (*ax.texts, ax.title))]
        for text in drawn:
            if text.get_visible() and text.get_text().strip():
                box = text.get_window_extent(renderer)
                assert frame.x0 - 1 <= box.x0 and box.x1 <= frame.x1 + 1, text.get_text()


def test_the_token_legend_clears_a_three_line_spam_message():
    """The real examples run to two and three lines of tokens; the legend must stay below them."""
    words = ("[CLS]", "you", "have", "an", "important", "customer", "service", "announcement", ".",
             "call", "freephone", "0800", "542", "0825", "now", "!")
    long_spam = TokenRow("spam", words, tuple(i % 3 for i in range(len(words))), 0.99)
    ham = ("[CLS]", "there", "is", "a", "first", "time", "for", "everything", ":", ")")
    two_line_ham = TokenRow("ham", ham, tuple(i % 3 for i in range(len(ham))), 0.01)
    history = History()
    history.log(0, {"train BCE": 0.7, "test BCE": 0.7}, {"spam missed": 1, "ham flagged": 1},
                [np.full(3, 1 / 3)] * 2, {"aux loss": 1.0})
    rng = np.random.default_rng(0)
    base = state(rng)
    history.keep(0, FrameState(base.cls_probs, base.is_spam, base.wrong,
                               (two_line_ham, long_spam), base.group_shares))
    frames = TrainingFrames(history, total_steps=10, n_spam=N_SPAM, n_ham=N_TEST - N_SPAM,
                            group_labels=GROUPS, aux_weight=0.01)
    with Canvas() as canvas:
        frames.draw(canvas, 0, caption="a caption", chapter="3. Training")
        canvas.figure.draw_without_rendering()
        renderer = canvas.figure.canvas.get_renderer()
        tokens_ax = next(ax for ax in canvas.figure.axes if ax.get_legend() is not None
                         and ax.get_title(loc="left").startswith("Layer 1: the expert"))
        legend = tokens_ax.get_legend().get_window_extent(renderer)
        lowest = min(t.get_window_extent(renderer).y0 for t in tokens_ax.texts)
    assert legend.y1 < lowest


HEADLINE_LOADS = [((0.36, 0.32, 0.32), 0.01), ((0.55, 0.25, 0.20), 0.01), ((0.80, 0.18, 0.02), 0.0),
                  ((0.50, 0.50, 0.00), 0.0), ((0.40, 0.30, 0.30), 0.0), ((0.55, 0.25, 0.20), 0.0)]


@pytest.mark.parametrize("shares, aux", HEADLINE_LOADS)
def test_every_takeaway_headline_fits_the_card_with_room_to_spare(shares, aux):
    history = make_history()
    history.loads[-1] = (np.full(3, 1 / 3), np.array(shares))
    frames = TrainingFrames(history, total_steps=STEPS[-1], n_spam=N_SPAM, n_ham=N_TEST - N_SPAM,
                            group_labels=GROUPS, aux_weight=aux)
    story = TrainingStory(facts(history, aux_weight=aux), make_trace(), is_spam=True)
    video = TrainingLesson(frames, story, name="training_test")
    context, beat = next((c, b) for c, beats in video.segments() for b in beats
                         if b.step == "takeaway")
    with Canvas() as canvas:
        video.draw(canvas, context, beat, 1.0)
        canvas.figure.draw_without_rendering()
        renderer = canvas.figure.canvas.get_renderer()
        card = [t for t in canvas.figure.texts if t.get_text() not in (FOOTER, SOURCE_NOTE)]
        widest = max(text.get_window_extent(renderer).x1 for text in card)
        assert widest <= 0.97 * canvas.figure.bbox.width
