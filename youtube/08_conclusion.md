# Conclusion

Video: `media/conclusion_manim_narrated.mp4` (0:42)

## Title

```text
Mixture of Experts from Scratch: What We Learned (Conclusion)
```

## Description

```text
What a tiny mixture-of-experts model showed, in numbers from its own runs, and a thank-you for watching the whole series.

What you'll see:
• Top-1 routing: the router's softmax scores every expert, only the likeliest runs, and its output is scaled by its probability
• Load balancing: without it, layer 2's busiest expert took 80% of the tokens; with it, 36% (an even split is 33%)
• Capacity, not compute: the MoE layer holds the weights of a 3× wider FFN, but does 32,960 multiply-adds per token against its 98,304
• At this size, no accuracy gain: 15 test mistakes for the dense model, 16 for bag-of-words, 17 for MoE. MoE pays off in far larger models

Chapters
0:00 One expert per token, and load balancing
0:15 Capacity, not compute
0:25 At this size, and thank you

Code: https://github.com/di37/moe-spam-classifier
Data: SMS Spam Collection (Almeida, Gómez Hidalgo and Yamakami, ACM DocEng 2011): https://archive.ics.uci.edu/dataset/228/sms+spam+collection
Papers: Shazeer et al. 2017, https://arxiv.org/abs/1701.06538 · Fedus et al. 2021 (Switch Transformer), https://arxiv.org/abs/2101.03961
Animated with Manim. Narration: AI voice.

#MixtureOfExperts #MachineLearning #DeepLearning
```

## Tags

```text
mixture of experts, MoE, what we learned, conclusion, summary, load balancing, expert collapse, top-1 routing, switch transformer, sparse models, compute vs capacity, transformer, BERT, deep learning, machine learning, PyTorch, Manim
```

## Thumbnail

`thumbnails/08_conclusion.jpg` (1280×720, drawn by `moe-spam thumbnails`): "What we learned", routing, balancing and compute, in real numbers, under its pill "CONCLUSION".

Put it last in the playlist, after Part 7.
