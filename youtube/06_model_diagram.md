# Part 6: The model as an architecture diagram

Video: `media/06_model_diagram_manim_narrated.mp4` (0:46)

## Title

```text
Tiny BERT + Mixture of Experts as an Architecture Diagram (Part 6/7)
```

## Description

```text
The whole model drawn the way LLM architectures are usually drawn, then animated with the trained model's own numbers.

What you'll see:
• Bottom to top: tokens (a vocabulary of 3,241), embeddings (64 numbers each), 2 encoder blocks, and a classifier
• A test spam's [CLS] token climbs through both blocks, while a log records what each step does to it: the classifier says spam, with p(spam) = 0.998
• Inside the MoE layer: the router sends each of the message's 24 tokens to one of 3 experts
• Inside one expert: Linear 64 → 256, GELU, Linear 256 → 64, 33,088 parameters
• What MoE saves: 444,417 parameters in all, but each token goes through only 312,065 of them (70%)

Chapters
0:00 The model, and one message through it
0:21 Inside the MoE layer and one expert
0:36 What MoE saves

Mixture of Experts, from scratch
1. How the model reads a message [link]
2. How MoE routing works [link]
3. Training with load balancing [link]
4. Training without load balancing [link]
5. Does MoE make inference faster? [link]
6. The model as an architecture diagram (this video)
7. Why a mixture of experts? [link]

Code: https://github.com/di37/moe-spam-classifier
Data: SMS Spam Collection, by T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami, "Contributions to the Study of SMS Spam Filtering: New Collection and Results", ACM DocEng 2011. UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
Papers: Devlin et al. 2019 (BERT), https://arxiv.org/abs/1810.04805 · Fedus et al. 2021 (Switch Transformer), https://arxiv.org/abs/2101.03961
Diagram style after Sebastian Raschka's LLM architecture diagrams. Animated with Manim. Narration: AI voice.

#MixtureOfExperts #MachineLearning #DeepLearning
```

## Tags

```text
mixture of experts, MoE, LLM architecture, architecture diagram, transformer architecture, BERT, tiny BERT, encoder, MoE layer, feed-forward network, GELU, parameters, active parameters, sparse models, switch transformer, deep learning, machine learning, PyTorch, Manim
```

## Thumbnail

`thumbnails/07_model_diagram.jpg` (1280×720, drawn by `moe-spam thumbnails`): "444K params, 70% used", the whole model as an architecture diagram, under its pill "PART 7 OF 7".
