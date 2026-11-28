"""The playlist's nine thumbnails, in the order and with the part numbers YouTube shows.

Each shot names the beat whose frame it shows and the part of that frame that fills the
picture: where the video draws what its title is about.
"""

from moe_spam.viz.thumbnails.card import Shot, Thumbnail

LAST = -1  # the training videos repeat a phase's step on every frame: their last one

THUMBNAILS = (
    Thumbnail("00_introduction", "intro", "INTRODUCTION", "MoE from scratch",
              "a tiny BERT with 3 experts, really trained",
              Shot("experts", (0.0, 0.25, 0.52))),
    Thumbnail("01_architecture", "architecture", "PART 1 OF 7", "How MoE reads a message",
              "every token goes to just one of 3 experts",
              Shot("route1", (0.32, 0.5, 0.995))),
    Thumbnail("02_how_it_works", "how-it-works", "PART 2 OF 7", "Softmax → 1 expert",
              "the router's math, with one token's real numbers",
              Shot("argmax", (0.43, 0.19, 1.0))),
    Thumbnail("03_training_moe", "training-moe", "PART 3 OF 7", "Balanced experts",
              "800 real training steps, with load balancing",
              Shot("phase3", (0.0, 0.145, 0.75), fraction=1.0, occurrence=LAST)),
    Thumbnail("04_training_moe_noaux", "training-moe-noaux", "PART 4 OF 7", "Expert collapse: 80%",
              "the same training, without load balancing",
              Shot("phase3", (0.0, 0.145, 0.75), fraction=1.0, occurrence=LAST)),
    Thumbnail("05_inference", "inference", "PART 5 OF 7", "Faster? Measured.",
              "MoE inference: the work counted, then timed",
              Shot("stream", (0.0, 0.34, 1.0), fraction=0.98)),
    Thumbnail("06_why_moe", "why-moe", "PART 6 OF 7", "More capacity, same compute",
              "why split a feed-forward layer into experts",
              Shot("moe", (0.02, 0.12, 1.0))),
    Thumbnail("07_model_diagram", "model-diagram", "PART 7 OF 7", "444K params, 70% used",
              "the whole model as an architecture diagram",
              Shot("ffn", (0.0, 0.135, 0.75))),
    Thumbnail("08_conclusion", "conclusion", "CONCLUSION", "What we learned",
              "routing, balancing and compute, in real numbers",
              Shot("balance", (0.12, 0.17, 0.88))),
)
