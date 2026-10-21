# Exercises: predict, then check

Five short exercises to do alongside the videos of the
[learning path](README.md#learning-path-moe-in-7-steps). In each one, write down your
prediction first, then check it with a sum, a line of Python or a one-minute training run.
The answers are folded under each exercise; their numbers come from this repository's saved
runs in `results/`.

The Python lines and training runs need the project installed and the data downloaded (steps
1 and 2 of [Running a training](README.md#running-a-training)). Run them from the repository
root.

| Exercise | Do it after | You check it with |
| --- | --- | --- |
| [1. Count the work](#1-count-the-work) | [Why MoE](media/why_moe.mp4) | one line of Python |
| [2. One token through the router](#2-one-token-through-the-router) | [How it works](media/how_it_works.mp4) | two lines of Python |
| [3. Which expert takes over?](#3-which-expert-takes-over) | [Load balancing](media/balancing.mp4) | a training run (1 min) |
| [4. What does the loss change?](#4-what-does-the-loss-change) | exercise 3 | a training run (1 min) |
| [5. Work is not time](#5-work-is-not-time) | [Inference](media/inference.mp4) | the video's timings |

For six more, in quiz form, watch the [exercises video](media/exercises.mp4).

## 1. Count the work

Each expert is `Linear(64, 256) → GELU → Linear(256, 64)`: 33,088 weights, and
64 × 256 + 256 × 64 = 32,768 multiply-adds per token. The router is `Linear(64, 3)` with no
bias: 192 weights, and as many multiply-adds per token.

**Predict:** give the layer a 4th expert. How many weights does it hold now, and how many
multiply-adds does one token cost?

**Check:**

```bash
python -c "from moe_spam.model.moe import MoELayer; layer = MoELayer(d_model=64, n_experts=4, d_ff=256); print(sum(p.numel() for p in layer.parameters()))"
```

<details>
<summary>Answer</summary>

132,608 weights: 4 experts of 33,088, plus a router of 64 × 4 = 256. One token still costs
only 33,024 multiply-adds: the router's 256 plus one expert's 32,768. A new expert adds
weights (capacity), not work per token. That is the trade *Why MoE* shows.

</details>

## 2. One token through the router

A token's router logits, its scores for experts 1, 2 and 3, are 0.2, 0.8 and 0.9.

**Predict:**

1. Which expert runs, and by what number is its output multiplied?
2. Add 5 to every logit. What changes?
3. Suppose the layer returned $`\mathrm{FFN}_i(x)`$ without multiplying it by $`p_i`$. Could
   the classification loss still train the router?

**Check:**

```bash
python -c "import torch; z = torch.tensor([0.2, 0.8, 0.9]); print(torch.softmax(z, 0), torch.softmax(z + 5, 0))"
python -c "import torch; p = torch.softmax(torch.randn(3, requires_grad=True), 0); i = p.argmax(); print(i.requires_grad, p[i].requires_grad)"
```

<details>
<summary>Answer</summary>

1. The probabilities are 0.21, 0.38 and 0.42. Expert 3 runs, and its output is multiplied by
   0.42. Experts 1 and 2 do nothing for this token.
2. Nothing. Softmax depends only on the differences between the logits, so the
   probabilities, the choice and the scale all stay the same.
3. No. The choice is an argmax: a whole number, with no gradient (the first `False`).
   $`p_i`$ changes smoothly with the router's weights (the `True`), so multiplying by it is
   the only way the classification loss reaches the router. Without it, the router would
   learn from the load-balancing loss alone. Scene 6 of *How it works* shows this slope for
   a real message.

</details>

## 3. Which expert takes over?

Without the load-balancing loss, one expert ends up with about 80% of layer 2's tokens. The
experts' numbers mean nothing in themselves (any of them could have been called "1"), so the
question is which one wins, and why.

**Predict:** in a new run without the loss, which expert takes over layer 2?

- (a) the one that already gets the most tokens at step 0: the rich get richer;
- (b) the one that ham messages' `[CLS]` tokens settle on;
- (c) no pattern: it differs from run to run.

**Run** (about a minute; seed 5 is not among the saved runs):

```bash
moe-spam train --seed 5 --aux-weight 0 --no-video
```

Every 125 steps it prints each expert's share of the tokens, as `layer 1 | layer 2`. The
first line is step 0 and the last is the end of training. To see which expert ham's `[CLS]`
goes to in layer 2 at the end (one share per expert):

```bash
python -c "import json; m = json.load(open('results/training_moe_noaux_seed5.json'))['final_metrics']; print(m['layer 2 [CLS] top-1 expert, ham messages'])"
```

<details>
<summary>Answer</summary>

(b). In the 5 saved runs without the loss, the expert that takes over layer 2 is always the
one that more than 99% of ham `[CLS]` tokens go to. The expert ahead at step 0 wins in only 3
of them, so a head start does not decide it:

| Seed | Layer 2 at step 0 (experts 1 / 2 / 3) | Layer 2 at the end | Ham `[CLS]` goes to |
| --- | --- | --- | --- |
| 0 | 32 / **35** / 33% | 18 / **80** / 2% | expert 2 |
| 1 | 32 / **36** / 32% | 15 / **81** / 4% | expert 2 |
| 2 | **37** / 36 / 27% | 21 / **74** / 4% | expert 2 |
| 3 | **37** / 28 / 34% | 13 / **82** / 5% | expert 2 |
| 4 | 26 / 21 / **53**% | 2 / 15 / **83**% | expert 3 |

Seed 5, run on the machine that made this repository, goes the same way. At step 0, expert 3
is ahead (26 / 36 / 38%). At the end, expert 2 has 79% (2 / 79 / 19%), and that is where
99.8% of ham `[CLS]` tokens go. Another machine or library version may give slightly
different numbers.

Why: the classifier reads only `[CLS]`, and 88% of the messages are ham. So the
classification loss mostly trains the layer-2 router to send ham's `[CLS]` to one expert. In
the last layer the other tokens' outputs are never used, so nothing in the task stops them
from being dragged along with it; only the load-balancing loss does. "Things worth noticing"
in the [README](README.md#things-worth-noticing) has more on this.

</details>

## 4. What does the loss change?

Now run the same seed with the load-balancing loss switched back on (weight 0.01, the
default):

```bash
moe-spam train --seed 5 --no-video
```

**Predict:**

1. What share of layer 2's tokens will the busiest expert get: about 33%, 50% or 80%?
2. Will ham's `[CLS]` tokens still all go to one expert?

**Check:** the last line of the run for (1). For (2), the same Python line as in exercise 3,
with `training_moe_seed5.json` in place of `training_moe_noaux_seed5.json`.

<details>
<summary>Answer</summary>

1. About 33%. Over the 5 saved seeds with the loss, layer 2's busiest expert ends with
   36–39%.
2. Yes. In every saved seed, 99.9–100% of ham `[CLS]` tokens still go to a single expert.

Seed 5, on the machine that made this repository, ends at 37 / 30 / 33% in layer 2. All ham
`[CLS]` tokens still go to expert 2, the one that took 79% without the loss, and yet it is not
even the busiest expert any more.

So the loss does not stop the router from specialising. The loss is computed over all
tokens, and `[CLS]` is only one token per message, so ham's `[CLS]` can keep an expert to
itself while the other tokens spread evenly. What the loss stops is everything else being
dragged along. And it does not buy accuracy here: 13–20 test mistakes with the loss, 12–22
without, over the same seeds.

</details>

## 5. Work is not time

A 24-token message goes through one MoE layer with 3 experts. Each token costs 32,960
multiply-adds: 192 for the router and 32,768 for its expert.

**Predict:**

1. How many multiply-adds does the layer do for the whole message? Does it matter how the
   tokens split between the experts?
2. A dense layer 3 times wider holds as many weights as the MoE layer, but costs 98,304
   multiply-adds per token. For this one message, which of the two answers faster?

**Check:** scenes 4 and 5 of the [inference video](media/inference.mp4), or their tables in
the [README](README.md#4-how-a-mixture-of-experts-speeds-up-inference).

<details>
<summary>Answer</summary>

1. 24 × 32,960 = 791,040, however the tokens split: every token runs exactly one expert.
2. By work, the MoE layer: a third of the wide layer's 2,359,296. By the clock, the wide
   dense layer: 109 µs against 1,228 µs for the MoE layer, on the machine that made the
   video. A message's tokens spread over almost every expert, so every expert's weights must
   be read anyway, and each expert adds its own overhead (here, a Python loop over the
   experts). MoE's saving turns into speed only with many tokens at once and large experts:
   in scene 4, the large MoE layer is 5.5× faster than a dense layer with the same weights.

</details>
