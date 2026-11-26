"""The training lesson's words, every number taken from the run it describes.

The training chapter is split into a few phases of kept steps. A phase's caption quotes the
history at both of its ends and names the change from one end to the other (what happens in
between can wander). Words that judge the routing come from one classifier of all the measured
shares (``routing``), so the final caption and the takeaway never disagree, and never from the
run's settings alone. Trends are judged at the precision they are printed with.
"""

from dataclasses import dataclass

import numpy as np

from moe_spam.training.scores import HAM_FLAGGED, SPAM_MISSED

PHASES = 4  # captions in the training chapter
NEAR_EVEN = 0.1  # every share within this of an even split counts as "near an even split"
DOMINANT = 0.6  # one expert taking at least this share means the router leans on it
UNUSED = 0.05  # an expert taking less than this share is "almost unused"
SHARE_DIGITS = 2  # shares are printed as whole percentages
ROUTED_LAYER = 1  # the layer whose router the triangle shows (0-based: layer 2)
SPAM_ABOVE = 0.5  # the model calls a message spam when p(spam) is above this (logit above 0)


@dataclass(frozen=True)
class Snapshot:
    """What the run measured at one kept step.

    Attributes:
        step: The training step.
        spam_missed: Test spam the model called ham.
        ham_flagged: Test ham the model called spam.
        loads: Each layer's share of tokens per expert.
    """

    step: int
    spam_missed: int
    ham_flagged: int
    loads: tuple

    @property
    def errors(self):
        """Test messages the model got wrong."""
        return self.spam_missed + self.ham_flagged

    def busiest(self, layer):
        """The largest share of a layer's tokens that one expert takes."""
        return float(np.max(self.loads[layer]))


@dataclass(frozen=True)
class LessonFacts:
    """Everything the lesson's words need from one training run."""

    snapshots: tuple
    total_steps: int
    aux_weight: float
    seed: int
    n_train: int
    train_spam: int
    n_test: int
    n_spam: int

    @classmethod
    def of(cls, history, **counts):
        """Reads the kept steps of ``history``; ``counts`` are the other fields."""
        snapshots = []
        for step, n_logged, _ in history.kept:
            i = n_logged - 1
            snapshots.append(Snapshot(step, history.errors[SPAM_MISSED][i],
                                      history.errors[HAM_FLAGGED][i], history.loads[i]))
        return cls(snapshots=tuple(snapshots), **counts)

    @property
    def n_ham(self):
        """Ham in the test set."""
        return self.n_test - self.n_spam

    @property
    def n_experts(self):
        """Experts per layer."""
        return len(self.snapshots[0].loads[ROUTED_LAYER])

    @property
    def balanced(self):
        """Whether the run used the load-balancing loss."""
        return self.aux_weight > 0

    def accuracy(self, snapshot):
        """The share of test messages ``snapshot`` got right."""
        return 1 - snapshot.errors / self.n_test


def phase_bounds(count, phases=PHASES):
    """Splits ``count`` kept steps into phases ``(first, last)`` that chain end to start."""
    n = max(1, min(phases, count - 1))
    edges = np.round(np.linspace(0, count - 1, n + 1)).astype(int).tolist()
    return tuple(zip(edges[:-1], edges[1:], strict=True))


def routing(shares):
    """Judges one layer's shares of tokens per expert, all of them at once.

    Returns:
        ``"dominant"`` (one expert takes most), ``"unused"`` (one is almost idle), ``"even"``
        (every share near an even split) or ``"uneven"``.
    """
    shares = np.asarray(shares, dtype=float)
    if shares.max() >= DOMINANT:
        return "dominant"
    if shares.min() < UNUSED:
        return "unused"
    return "even" if np.abs(shares - 1 / len(shares)).max() <= NEAR_EVEN else "uneven"


ROUTING_WORDS = {"dominant": "one expert takes most of them",
                 "unused": "one expert is almost unused",
                 "even": "near an even split", "uneven": "an uneven split"}


def share_trend(before, after):
    """``"grows"``, ``"shrinks"`` or ``"stays"``, judged on the shares as printed."""
    before, after = round(before, SHARE_DIGITS), round(after, SHARE_DIGITS)
    return "shrinks" if after < before else "grows" if after > before else "stays"


def error_trend(before, after):
    """``"fall"``, ``"rise"`` or ``"stay"``."""
    return "fall" if after < before else "rise" if after > before else "stay"


def p_text(p):
    """p(spam) to 3 decimals, or more when 3 would hide which side of the threshold it is on."""
    digits = 3
    while round(p, digits) == SPAM_ABOVE and p != SPAM_ABOVE and digits < 8:
        digits += 1
    return f"{p:.{digits}f}"


class TrainingStory:
    """The words of one training lesson.

    Attributes:
        facts: The run's ``LessonFacts``.
        trace: The prediction chapter's message, through the final model (a ``MessageTrace``).
        is_spam: That message's true label.
    """

    def __init__(self, facts, trace, is_spam):
        """Creates the story of ``facts``, predicting ``trace``."""
        self.facts = facts
        self.trace = trace
        self.is_spam = is_spam
        self.phases = phase_bounds(len(facts.snapshots))

    @property
    def final(self):
        """The last kept step: the trained model."""
        return self.facts.snapshots[-1]

    @property
    def final_routing(self):
        """The routing classifier's word for layer 2's final shares."""
        return routing(self.final.loads[ROUTED_LAYER])

    def objective(self):
        """The title card's sentence: what the viewer will see (no outcome promised)."""
        loss = ("with a load-balancing loss that rewards evenly used experts" if self.facts.balanced
                else "with nothing in the loss that rewards evenly used experts")
        return (f"A tiny BERT whose feed-forward layers are mixtures of {self.facts.n_experts} "
                f"experts learns to tell spam from ham. Watch its routers learn where to send "
                f"each token, {loss}.")

    def data_caption(self):
        """What the data chapter says."""
        f = self.facts
        return (f"The SMS Spam Collection, deduplicated and split once: {f.n_train:,} messages to "
                f"learn from ({f.train_spam:,} spam) and {f.n_test:,} held out for testing "
                f"({f.n_spam:,} spam, {f.n_ham:,} ham). A [CLS] token goes in front of every "
                f"message, and its final vector decides spam or ham.")

    def start_caption(self):
        """The untrained model, and how to read the dashboard."""
        first = self.facts.snapshots[0]
        return (f"Step {first.step:,}, before any training: {first.errors:,} of "
                f"{self.facts.n_test:,} test messages are wrong ({first.spam_missed:,} spam "
                f"missed, {first.ham_flagged:,} ham flagged). Left: each dot is a test message's "
                f"[CLS] token, placed by layer 2's router probabilities; the nearer a corner, the "
                f"surer the router is of that expert.")

    def phase(self, index):
        """The number of the phase kept step ``index`` belongs to; the last step closes the last."""
        return next((p for p, (a, b) in enumerate(self.phases) if a <= index < b),
                    len(self.phases) - 1)

    def training_caption(self, index):
        """The caption shown with kept step ``index``: its phase, quoted at both ends."""
        first, last = self.phases[self.phase(index)]
        start, end = self.facts.snapshots[first], self.facts.snapshots[last]
        why = ("The load-balancing loss adds a cost that grows when tokens pile onto one expert."
               if self.facts.balanced else "Nothing in the loss asks for an even split.")
        before, after = start.busiest(ROUTED_LAYER), end.busiest(ROUTED_LAYER)
        return (f"Steps {start.step:,}–{end.step:,}: test errors "
                f"{error_trend(start.errors, end.errors)} ({start.errors:,} → {end.errors:,}), "
                f"and layer 2's busiest expert {share_trend(before, after)} ({before:.0%} → "
                f"{after:.0%} of the tokens). {why}")

    def final_caption(self):
        """The trained model's test results and routing."""
        end, f = self.final, self.facts
        shares = end.loads[ROUTED_LAYER]
        listed = ", ".join(f"{s:.0%}" for s in shares[:-1])
        return (f"After {end.step:,} steps: {end.errors:,} of {f.n_test:,} test messages wrong "
                f"({end.spam_missed:,} spam missed, {end.ham_flagged:,} ham flagged), "
                f"{f.accuracy(end):.1%} accuracy. Layer 2's experts end with {listed} and "
                f"{shares[-1]:.0%} of the tokens: {ROUTING_WORDS[self.final_routing]}.")

    @property
    def cls_expert(self):
        """The expert layer 2's router sends the message's [CLS] to (0-based)."""
        return self.trace.experts[ROUTED_LAYER][0]

    @property
    def verdict(self):
        """``(what the model calls the message, "right" or "wrong")``, by the model's own rule."""
        called = "spam" if self.trace.p_spam > SPAM_ABOVE else "ham"
        return called, "right" if (called == "spam") == self.is_spam else "wrong"

    def prediction_caption(self):
        """What the final model does with one unseen message."""
        k = self.cls_expert
        called, verdict = self.verdict
        accuracy = self.facts.accuracy(self.final)
        picked = ("An unseen test message, picked for readability among those the model gets "
                  "right" if verdict == "right" else
                  "An unseen test message the model gets wrong, picked for readability")
        return (f"{picked}; overall it gets {accuracy:.1%} of the test set right. Each token is "
                f"coloured by its layer-1 expert. Layer 2's router sends [CLS] to expert {k + 1} "
                f"with probability {self.trace.cls_probs[ROUTED_LAYER][k]:.0%}. The model says "
                f"p(spam) = {p_text(self.trace.p_spam)}, so it calls it {called}: {verdict}.")

    def takeaway(self):
        """``(headline, fact lines, limitation)`` for the last card, judged on the numbers."""
        end, f = self.final, self.facts
        kind = self.final_routing
        if f.balanced:
            headline = (f"With load balancing, all {f.n_experts} experts share the work."
                        if kind == "even"
                        else "Even with load balancing, the experts are not evenly used.")
        else:
            headline = {"dominant": "Without load balancing, the router leans on one expert.",
                        "unused": "Without load balancing, one expert is left almost unused.",
                        "even": "Without load balancing, the experts still shared the work.",
                        "uneven": "Without load balancing, the experts are unevenly used."}[kind]
        lines = (f"Layer 2's busiest expert ends with {end.busiest(ROUTED_LAYER):.0%} of the "
                 f"tokens (an even split is {1 / f.n_experts:.0%}).",
                 f"Final test: {end.errors:,} of {f.n_test:,} messages wrong "
                 f"({f.accuracy(end):.1%} accuracy).")
        limitation = (f"Limitation: this is one training run (seed {f.seed}); the load-balancing "
                      f"video compares several seeds of each.")
        return headline, lines, limitation
