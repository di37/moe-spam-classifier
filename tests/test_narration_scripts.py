"""What each Manim video says: lines that land on its beats, fit them, and use its numbers."""

import pytest

from moe_spam.analysis.examples import Pick
from moe_spam.analysis.trace import MessageTracer
from moe_spam.data.vocab import Vocab
from moe_spam.narration.scripts import SCRIPTS
from moe_spam.narration.scripts.architecture import ArchitectureNarration
from moe_spam.narration.scripts.how_it_works import HowItWorksNarration
from moe_spam.narration.scripts.inference import InferenceNarration
from moe_spam.narration.scripts.model_diagram import ModelDiagramNarration
from moe_spam.narration.scripts.series import ConclusionNarration, IntroNarration
from moe_spam.narration.scripts.why_moe import WhyMoeNarration
from moe_spam.narration.timeline import Timeline
from moe_spam.viz.architecture.script import BEATS as ARCHITECTURE_BEATS
from moe_spam.viz.how_it_works.script import BEATS as HOW_IT_WORKS_BEATS
from moe_spam.viz.inference.script import BEATS as INFERENCE_BEATS
from moe_spam.viz.model_diagram.script import BEATS as MODEL_DIAGRAM_BEATS
from moe_spam.viz.why_moe.script import BEATS as WHY_MOE_BEATS
from test_architecture import TEXTS, tiny_model
from test_how_it_works import story as how_story
from test_inference import tiny_trace
from test_lessons import why_story
from test_model_diagram import story as diagram_story

MISREAD = set("[]$×→+_\\{}")  # what a voice would read out wrongly, or not at all


def architecture_picks():
    vocab = Vocab.build(TEXTS, min_count=1)
    tracer = MessageTracer(tiny_model(vocab), vocab)
    return {"spam": Pick(TEXTS[2], tracer.trace(TEXTS[2]), 63, 124),
            "ham": Pick(TEXTS[1], tracer.trace(TEXTS[1]), 903, 903)}


@pytest.fixture
def scripts(measured):
    """Every narration, built from the same test inputs as its video's tests."""
    from test_series import conclusion_story, intro_story  # it imports MISREAD from here

    return {"intro": IntroNarration(intro_story()),
            "architecture": ArchitectureNarration(architecture_picks()),
            "how-it-works": HowItWorksNarration(*how_story()),
            "inference": InferenceNarration(tiny_trace(), measured, 32),
            "model-diagram": ModelDiagramNarration(*diagram_story()),
            "why-moe": WhyMoeNarration(why_story()),
            "conclusion": ConclusionNarration(conclusion_story())}


def text_of(script):
    return " ".join(line.text for line in script.lines())


def test_every_manim_video_has_a_narration_under_its_command_name(scripts):
    assert set(SCRIPTS) == set(scripts)
    for name, script in scripts.items():
        assert isinstance(script, SCRIPTS[name])
        assert script.video == name.replace("-", "_") + "_manim"
        assert script.render_command == f"{name}-manim"


def test_each_narration_follows_its_videos_own_beats(scripts):
    assert scripts["architecture"].beats() == ARCHITECTURE_BEATS["spam"] + ARCHITECTURE_BEATS["ham"]
    assert scripts["how-it-works"].beats() == HOW_IT_WORKS_BEATS
    assert scripts["inference"].beats() == INFERENCE_BEATS
    assert scripts["model-diagram"].beats() == MODEL_DIAGRAM_BEATS
    assert scripts["why-moe"].beats() == WHY_MOE_BEATS


def test_every_line_lands_on_a_beat_and_fits_the_time_until_the_next(scripts):
    for name, script in scripts.items():
        cues = Timeline(script.beats()).cues(script.lines())
        assert len(cues) >= len({beat.step for beat in script.beats()}) // 2, name
        for cue in cues:
            assert cue.line.estimate <= cue.room, (name, cue.line.text)


def test_lines_are_spoken_without_symbols(scripts):
    for name, script in scripts.items():
        for line in script.lines():
            assert not MISREAD & set(line.speech), (name, line.speech)


def test_architecture_says_where_each_messages_cls_goes():
    picks = architecture_picks()
    text = text_of(ArchitectureNarration(picks))
    spam, ham = (pick.trace.experts[-1][0] + 1 for pick in picks.values())
    assert f"expert {spam}, like 63 of 124 spam messages" in text
    assert f"expert {ham}, like all 903 ham messages" in text
    assert f"{picks['spam'].trace.d_model} numbers" in text


def test_how_it_works_follows_the_traced_token():
    trace, step, balance, n_messages = how_story()
    text = text_of(HowItWorksNarration(trace, step, balance, n_messages))
    first, second = (experts[0] + 1 for experts in trace.experts)
    assert f"expert {first}, then expert {second}" in text
    assert f"expert {step.expert + 1}" in text
    assert f"{len(step.probs)} means one expert" in text


def test_inference_compares_the_measured_times(measured):
    text = text_of(InferenceNarration(tiny_trace(), measured, 32))
    assert "5.5× faster" in text  # large layers, many tokens: 11 ms against 60
    assert "2.6× slower" in text  # large layers, one message: 12,000 µs against 4,700
    assert "2.1× slower than the dense one" in text  # whole models: 3.0 ms against 1.4


def test_inference_says_as_fast_as_when_the_times_match(measured):
    even = {**measured, "models": {"dense": {"one_message_ms": 1.4, "ms_per_1k_messages": 85.0},
                                   "moe": {"one_message_ms": 1.41, "ms_per_1k_messages": 85.0}}}
    assert "as fast as the dense one" in text_of(InferenceNarration(tiny_trace(), even, 32))


def test_model_diagram_uses_the_models_own_counts():
    facts, trace, probs = diagram_story()
    text = text_of(ModelDiagramNarration(facts, trace, probs))
    share = round(100 * facts.active_params / facts.total_params)
    assert f"about {round(facts.total_params / 1000)} thousand parameters" in text
    assert f"only {share} percent" in text
    assert f"{len(trace.words)} tokens" in text
    assert ("spam" if trace.p_spam > 0.5 else "ham") in text.split("verdict")[-1]


def test_why_moe_names_the_runs_best_model_and_the_number_of_experts():
    text = text_of(WhyMoeNarration(why_story(n_experts=4)))
    assert "4 experts" in text and "4 times wider" in text
    assert "the dense Tiny BERT makes the fewest mistakes" in text
