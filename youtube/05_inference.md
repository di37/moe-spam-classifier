# Part 5: Does MoE make inference faster?

Video: `media/05_inference_manim_narrated.mp4` (0:36)

## Title

```text
Does Mixture of Experts Make Inference Faster? Measured (Part 5/7)
```

## Description

```text
A mixture-of-experts layer does a third of the work of a dense layer with the same weights. Does that make it faster? We count the work, then time it.

What you'll see:
• For each token: 32,768 multiply-adds for a dense layer, 98,304 for one 3× wider, and 32,960 for the MoE layer (one expert plus its router)
• MoE saves compute, not memory: it holds as many weights as the wide layer
• Many tokens at once, with large experts (1,024 → 4,096, 8 experts): MoE is 5.5× faster than a dense layer with the same weights
• One message at a time: 2.6× slower, because a message's tokens reach nearly every expert
• The whole trained classifier: 2.1× slower than the dense one at this tiny size
Timed on an Apple M4 Max CPU; timings vary from run to run.

Chapters
0:00 Three layers, the same tokens
0:12 The work counted, then many tokens at once
0:22 One message at a time, and the whole model

Mixture of Experts, from scratch
1. How the model reads a message [link]
2. How MoE routing works [link]
3. Training with load balancing [link]
4. Training without load balancing [link]
5. Does MoE make inference faster? (this video)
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
mixture of experts, MoE, MoE inference, inference speed, latency, throughput, sparse models, conditional computation, compute vs memory, FLOPs, multiply-adds, benchmark, switch transformer, LLM inference, transformer, deep learning, machine learning, PyTorch, Manim
```

## Thumbnail

`thumbnails/05_inference.jpg` (1280×720, drawn by `moe-spam thumbnails`): "Faster? Measured.", MoE inference: the work counted, then timed, under its pill "PART 5 OF 7".
