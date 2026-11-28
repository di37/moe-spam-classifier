# Part 2: How MoE routing works

Video: `media/02_how_it_works_manim_narrated.mp4` (0:45)

## Title

```text
How MoE Routing Works: Softmax, Top-1 and Load Balancing (Part 2/7)
```

## Description

```text
The three equations inside a mixture-of-experts layer, animated with the real numbers of one token going through a trained router.

What you'll see:
• The model box by box, then one spam message's [CLS] token through both layers: expert 3, then expert 1
• p = softmax(W_router · x): the router scores every expert and turns the scores into probabilities
• i = argmax p: only the likeliest expert runs on the token; the others do no work for it
• y = p_i · FFN_i(x): why the output is multiplied by the router's probability. The choice itself has no gradient; the probability does, so the router can learn
• The load-balancing loss, aux = 3 · Σ f_i · P_i: 1 when the load is even, 3 when one expert takes everything

Chapters
0:00 The model, and one message through it
0:13 Softmax and argmax: the router picks one expert
0:24 The scaled output, its gradient, and load balancing

Mixture of Experts, from scratch
1. How the model reads a message [link]
2. How MoE routing works (this video)
3. Training with load balancing [link]
4. Training without load balancing [link]
5. Does MoE make inference faster? [link]
6. The model as an architecture diagram [link]
7. Why a mixture of experts? [link]

Code: https://github.com/di37/moe-spam-classifier
Data: SMS Spam Collection, by T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami, "Contributions to the Study of SMS Spam Filtering: New Collection and Results", ACM DocEng 2011. UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
Papers: Shazeer et al. 2017, https://arxiv.org/abs/1701.06538 · Fedus et al. 2021 (Switch Transformer), https://arxiv.org/abs/2101.03961
Animated with Manim. Narration: AI voice.

#MixtureOfExperts #MachineLearning #DeepLearning
```

## Tags

```text
mixture of experts, MoE, MoE routing, router, gating network, softmax, argmax, top-1 routing, switch transformer, load balancing loss, auxiliary loss, expert collapse, sparse models, transformer, LLM architecture, gradient, backpropagation, deep learning, machine learning, PyTorch, Manim
```

## Thumbnail

`thumbnails/02_how_it_works.jpg` (1280×720, drawn by `moe-spam thumbnails`): "Softmax → 1 expert", the router's math, with one token's real numbers, under its pill "PART 2 OF 7".
