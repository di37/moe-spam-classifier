"""The series' introduction and conclusion: their beats, titles, captions and numbers.

Both are drawn with Manim only. Their beats are timed so that each scene's narration fits it,
and every number they show comes from the trained model and the saved runs.
"""

from dataclasses import dataclass

from moe_spam.viz.video import Beat, numbered_titles

TITLE = "Mixture of Experts, from scratch"
INTRO_TITLE = f"{TITLE}: introduction"
CONCLUSION_TITLE = f"{TITLE}: what we learned"
REPOSITORY = "github.com/di37/moe-spam-classifier"
CAPTION_CHARS = 170
PARTS = ("How the model reads a message", "How MoE routing works",
         "Training with load balancing", "Training without load balancing",
         "Does MoE make inference faster?", "Why a mixture of experts?",
         "The model as an architecture diagram")  # in the playlist's order

INTRO_BEATS = (Beat("series", 2.0, 5.5), Beat("task", 2.0, 3.5), Beat("ffn", 4.0, 0.5),
               Beat("experts", 4.5, 2.0), Beat("numbers", 2.0, 3.5), Beat("parts", 5.0, 6.0),
               Beat("begin", 1.0, 2.0))
INTRO_NAMES = {"series": "The series", "task": "The task", "ffn": "One FFN for every token",
               "experts": "Experts and a router", "numbers": "Real numbers",
               "parts": "Seven parts", "begin": "Where to start"}
CONCLUSION_BEATS = (Beat("route", 2.0, 5.5), Beat("balance", 2.0, 6.0),
                    Beat("compute", 2.0, 7.5), Beat("accuracy", 2.0, 6.5),
                    Beat("thanks", 2.0, 5.0))
CONCLUSION_NAMES = {"route": "One expert per token", "balance": "Load balancing",
                    "compute": "Capacity, not compute", "accuracy": "At this size",
                    "thanks": "Thank you"}
INTRO_TITLES = numbered_titles(INTRO_BEATS, INTRO_NAMES)
CONCLUSION_TITLES = numbered_titles(CONCLUSION_BEATS, CONCLUSION_NAMES)
FRACTIONS = {2: "half", 3: "a third", 4: "a quarter"}


@dataclass(frozen=True)
class IntroStory:
    """What the introduction shows, measured on the trained model and its run.

    Attributes:
        why: The why-MoE video's ``WhyMoeStory``: its tokens and their trained routing.
        messages: ``(text, p(spam))`` of a test spam and a test ham message.
        total_params: Every parameter of the model.
        active_params: The parameters one token goes through.
        accuracy: The trained model's test accuracy.
        n_test: Messages in the test set.
    """

    why: object
    messages: tuple
    total_params: int
    active_params: int
    accuracy: float
    n_test: int

    @property
    def n_experts(self):
        """Experts per MoE layer."""
        return self.why.n_experts


@dataclass(frozen=True)
class ConclusionStory:
    """What the conclusion shows, from the saved runs.

    Attributes:
        n_experts: Experts per MoE layer.
        busiest_with: Layer 2's busiest expert's share of tokens, with load balancing.
        busiest_without: The same, without it.
        costs: ``{"dense" | "wide" | "moe": LayerCost}`` of one feed-forward layer.
        results: ``(model name, test mistakes)`` of each compared model.
        moe: The MoE model's name among ``results``.
        n_test: Messages in the test set.
    """

    n_experts: int
    busiest_with: float
    busiest_without: float
    costs: dict
    results: tuple
    moe: str
    n_test: int

    @property
    def best(self):
        """The name of the model with the fewest test mistakes."""
        return min(self.results, key=lambda result: result[1])[0]

    @property
    def work_share(self):
        """The MoE layer's work as a share of the wide layer's, in words: ``"a third"``."""
        k = round(self.costs["wide"].macs_per_token / self.costs["moe"].macs_per_token)
        return FRACTIONS.get(k, f"1/{k}")


def stats(story):
    """The introduction's three numbers: ``(value, what it counts)``."""
    share = story.active_params / story.total_params
    return ((f"{story.total_params:,}", "parameters in the model"),
            (f"{share:.0%}", "of them used by each token"),
            (f"{story.accuracy:.1%}", f"of the {story.n_test:,} test messages right"))


def intro_captions(story):
    """Returns the caption of every scene of the introduction."""
    return {
        "series": "A tiny BERT with mixture-of-experts layers, built from scratch in PyTorch "
                  "and trained to tell spam texts from normal ones.",
        "task": f"Two real messages from the {story.n_test:,} held out for testing, which the "
                f"model never saw in training, and what the trained model decides for each.",
        "ffn": "In a Transformer block, every token goes through the same feed-forward network "
               "(FFN): the same weights, and the same work.",
        "experts": f"Here the FFN is cut into {story.n_experts} experts. The trained router "
                   f"sends each token of a real test message to one of them, and only that "
                   f"expert runs.",
        "numbers": f"Counted on the trained model, and measured on its {story.n_test:,} "
                   f"held-out test messages.",
        "parts": "Seven short parts, each its own video in this playlist.",
        "begin": f"Start with Part 1: {PARTS[0].lower()}.",
    }


def conclusion_captions(story):
    """Returns the caption of every scene of the conclusion."""
    verdict = ("Here the experts even make the fewest mistakes." if story.best == story.moe
               else f"On a task this small the {story.best} makes the fewest; MoE pays off in "
                    f"far larger models.")
    return {
        "route": "Top-1 routing: the router's softmax scores every expert, only the likeliest "
                 "runs, and its output is scaled by its probability, which is how the router "
                 "learns.",
        "balance": f"Layer 2's busiest expert at the end of training: "
                   f"{story.busiest_without:.0%} of the tokens without the load-balancing "
                   f"loss, {story.busiest_with:.0%} with it. An even split is "
                   f"{1 / story.n_experts:.0%}.",
        "compute": f"Multiply-adds per token. The MoE layer holds as many weights as the "
                   f"{story.n_experts}× wider FFN, but does about the work of one dense FFN.",
        "accuracy": f"Test mistakes, of {story.n_test:,} messages. {verdict}",
        "thanks": f"Thank you for watching. The code, the exercises and every number in this "
                  f"series: {REPOSITORY}",
    }
