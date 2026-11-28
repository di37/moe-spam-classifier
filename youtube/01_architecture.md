# Part 1: How the model reads a message

Video: `media/01_architecture_manim_narrated.mp4` (0:53)

## Title

```text
How a Mixture-of-Experts Model Reads a Message (Part 1/7)
```

## Description

```text
Follow one real spam text and one normal message through a tiny BERT whose feed-forward layers are mixtures of experts, step by step, with the trained model's own numbers.

What you'll see:
• The text becomes tokens, with a [CLS] token in front, and each token becomes 64 numbers
• Self-attention mixes information between the tokens
• In each layer, a router sends every token to just one of 3 experts
• In layer 2, the spam's [CLS] goes to expert 1, like 63 of the 124 spam messages in the test set; the normal message's goes to expert 2, like all 903 normal ones
• The classifier reads only the final [CLS] to decide: spam or not

Chapters
0:00 A spam message: tokens, embeddings and layer 1
0:18 Layer 2 and the verdict
0:32 A normal message through the same steps

Mixture of Experts, from scratch
1. How the model reads a message (this video)
2. How MoE routing works [link]
3. Training with load balancing [link]
4. Training without load balancing [link]
5. Does MoE make inference faster? [link]
6. The model as an architecture diagram [link]
7. Why a mixture of experts? [link]

Code: https://github.com/di37/moe-spam-classifier
Data: SMS Spam Collection, by T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami, "Contributions to the Study of SMS Spam Filtering: New Collection and Results", ACM DocEng 2011. UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
Papers: Shazeer et al. 2017, https://arxiv.org/abs/1701.06538 · Fedus et al. 2021 (Switch Transformer), https://arxiv.org/abs/2101.03961 · Devlin et al. 2019 (BERT), https://arxiv.org/abs/1810.04805
Animated with Manim. Narration: AI voice.

#MixtureOfExperts #MachineLearning #DeepLearning
```

## Tags

```text
mixture of experts, MoE, mixture of experts explained, how mixture of experts works, MoE router, top-1 routing, switch transformer, transformer, BERT, self-attention, CLS token, tokenization, embeddings, LLM architecture, sparse models, spam classifier, SMS spam, deep learning, machine learning, PyTorch, Manim
```

## Thumbnail

`thumbnails/01_architecture.jpg` (1280×720, drawn by `moe-spam thumbnails`): "How MoE reads a message", every token goes to just one of 3 experts, under its pill "PART 1 OF 7".
