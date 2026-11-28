# Part 3: Training with load balancing

Video: `media/03_training_moe_narrated.mp4` (1:05)

## Title

```text
Watch a Mixture of Experts Train, With Load Balancing (Part 3/7)
```

## Description

```text
800 training steps of a tiny BERT with 3 experts per layer, with the Switch Transformer's load-balancing loss switched on. Every frame runs the model on the same held-out test messages, so two frames differ only because the weights changed.

What you'll see:
• Each dot is a test message, placed by where layer 2's router sends its [CLS] token
• Test errors fall from 423 before training to 15, then settle at 17
• Layer 2's busiest expert peaks at 54% of the tokens around step 250, and the load-balancing loss pushes it back to 36%, near the even 33%
• The trained model: 17 of 1,027 test messages wrong (98.3% accuracy), with all 3 experts sharing the work
• An unseen spam message: its [CLS] goes to expert 1, and the model calls it spam

Part 4 is the same model, data and seed without the load-balancing loss.

Chapters
0:00 The data and the untrained model
0:17 Training: 800 steps
0:41 The trained model, a prediction, and the takeaway

Mixture of Experts, from scratch
1. How the model reads a message [link]
2. How MoE routing works [link]
3. Training with load balancing (this video)
4. Training without load balancing [link]
5. Does MoE make inference faster? [link]
6. The model as an architecture diagram [link]
7. Why a mixture of experts? [link]

Code: https://github.com/di37/moe-spam-classifier
Data: SMS Spam Collection, by T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami, "Contributions to the Study of SMS Spam Filtering: New Collection and Results", ACM DocEng 2011. UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
Papers: Fedus et al. 2021 (Switch Transformer), https://arxiv.org/abs/2101.03961 · Shazeer et al. 2017, https://arxiv.org/abs/1701.06538
Drawn with matplotlib. Narration: AI voice.

#MixtureOfExperts #MachineLearning #DeepLearning
```

## Tags

```text
mixture of experts, MoE, MoE training, load balancing, load balancing loss, auxiliary loss, switch transformer, router, expert utilization, training visualization, neural network training, transformer, BERT, spam classifier, SMS spam, deep learning, machine learning, PyTorch
```

## Thumbnail

`thumbnails/03_training_moe.jpg` (1280×720, drawn by `moe-spam thumbnails`): "Balanced experts", 800 real training steps, with load balancing, under its pill "PART 3 OF 7".
