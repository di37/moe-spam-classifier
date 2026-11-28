# Part 4: Training without load balancing

Video: `media/04_training_moe_noaux_narrated.mp4` (1:05)

## Title

```text
Expert Collapse: MoE Training Without Load Balancing (Part 4/7)
```

## Description

```text
The same model, data and seed as Part 3, with the load-balancing loss switched off. Watch layer 2's router pile its tokens onto one expert.

What you'll see:
• Layer 2's busiest expert grows from 35% of the tokens before training to 80%
• Nothing in the loss asks the router to spread its tokens out
• Test errors still fall: 18 of 1,027 messages wrong at the end (98.2% accuracy), about the same as with load balancing
• So balancing keeps every expert in use; on this task it does not buy accuracy
• Not luck: over 5 seeds, the busiest expert gets 74–83% of layer 2's tokens without the loss, and 36–39% with it

Chapters
0:00 The data and the untrained model
0:17 Training: 800 steps
0:41 The trained model, a prediction, and the takeaway

Mixture of Experts, from scratch
1. How the model reads a message [link]
2. How MoE routing works [link]
3. Training with load balancing [link]
4. Training without load balancing (this video)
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
mixture of experts, MoE, expert collapse, load balancing, without load balancing, router collapse, auxiliary loss, switch transformer, MoE training, expert utilization, training visualization, transformer, BERT, spam classifier, deep learning, machine learning, PyTorch
```

## Thumbnail

`thumbnails/04_training_moe_noaux.jpg` (1280×720, drawn by `moe-spam thumbnails`): "Expert collapse: 80%", the same training, without load balancing, under its pill "PART 4 OF 7".
