# Part 7: Why a mixture of experts?

Video: `media/07_why_moe_manim_narrated.mp4` (0:37)

## Title

```text
Why Mixture of Experts? Capacity Without the Compute (Part 7/7)
```

## Description

```text
Why replace a Transformer's feed-forward network with experts? More capacity for the same compute per token, and an honest look at when that pays off.

What you'll see:
• One feed-forward network (64 → 256 → 64): 33,088 weights, 32,768 multiply-adds per token
• 3× wider for more capacity: 99,136 weights, but 98,304 multiply-adds per token
• Cut into 3 experts with a router: 99,456 weights, yet only 32,960 multiply-adds per token
• After training, each expert handles different kinds of tokens
• The honest part: on this small task the dense model makes the fewest mistakes (15, against 16 for bag-of-words and 17 for MoE). MoE pays off in far larger models

Chapters
0:00 One FFN, then a wider one
0:10 Experts, a router, and the trade-off
0:22 What the experts learn, and the verdict

Mixture of Experts, from scratch
1. How the model reads a message [link]
2. How MoE routing works [link]
3. Training with load balancing [link]
4. Training without load balancing [link]
5. Does MoE make inference faster? [link]
6. The model as an architecture diagram [link]
7. Why a mixture of experts? (this video)

Code: https://github.com/di37/moe-spam-classifier
Data: SMS Spam Collection, by T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami, "Contributions to the Study of SMS Spam Filtering: New Collection and Results", ACM DocEng 2011. UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
Papers: Shazeer et al. 2017, https://arxiv.org/abs/1701.06538 · Fedus et al. 2021 (Switch Transformer), https://arxiv.org/abs/2101.03961 · Jiang et al. 2024 (Mixtral), https://arxiv.org/abs/2401.04088
Animated with Manim. Narration: AI voice.

#MixtureOfExperts #MachineLearning #DeepLearning
```

## Tags

```text
mixture of experts, MoE, why mixture of experts, mixture of experts explained, sparse models, conditional computation, model capacity, compute per token, feed-forward network, transformer, switch transformer, Mixtral, LLM architecture, deep learning, machine learning, PyTorch, Manim
```

## Thumbnail

`thumbnails/06_why_moe.jpg` (1280×720, drawn by `moe-spam thumbnails`): "More capacity, same compute", why split a feed-forward layer into experts, under its pill "PART 6 OF 7".
