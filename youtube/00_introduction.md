# Introduction

Video: `media/intro_manim_narrated.mp4` (0:45)

## Title

```text
Mixture of Experts from Scratch: Introduction
```

## Description

```text
A tiny BERT whose feed-forward layers are mixtures of experts, built from scratch in PyTorch and trained to tell spam texts from normal ones. Here is what the series covers, and where to start.

What you'll see:
• Two real test messages, and what the trained model decides for each
• A feed-forward layer split into 3 experts, with a router that sends every token to just one
• The model's own numbers: 444,417 parameters, 70% of them used by each token, and 98.3% of the 1,027 test messages right
• The seven parts of the series, in order

Chapters
0:00 The series and the task
0:13 Experts and a router
0:24 Real numbers, and the seven parts

The series
1. How a Mixture-of-Experts Model Reads a Message
2. How MoE Routing Works: Softmax, Top-1 and Load Balancing
3. Watch a Mixture of Experts Train, With Load Balancing
4. Expert Collapse: MoE Training Without Load Balancing
5. Does Mixture of Experts Make Inference Faster? Measured
6. Why Mixture of Experts? Capacity Without the Compute
7. Tiny BERT + Mixture of Experts as an Architecture Diagram

Code: https://github.com/di37/moe-spam-classifier
Data: SMS Spam Collection (Almeida, Gómez Hidalgo and Yamakami, ACM DocEng 2011): https://archive.ics.uci.edu/dataset/228/sms+spam+collection
Animated with Manim. Narration: AI voice.

#MixtureOfExperts #MachineLearning #DeepLearning
```

## Tags

```text
mixture of experts, MoE, mixture of experts explained, mixture of experts from scratch, introduction, series, transformer, BERT, tiny BERT, router, experts, sparse models, LLM architecture, spam classifier, deep learning, machine learning, PyTorch, Manim
```

## Thumbnail

`thumbnails/00_introduction.jpg` (1280×720, drawn by `moe-spam thumbnails`): "MoE from scratch", a tiny BERT with 3 experts, really trained, under its pill "INTRODUCTION".

Put it first in the playlist, before Part 1.
