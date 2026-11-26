"""What each Manim video says, by the name its ``moe-spam`` commands use."""

from moe_spam.narration.scripts.architecture import ArchitectureNarration
from moe_spam.narration.scripts.how_it_works import HowItWorksNarration
from moe_spam.narration.scripts.inference import InferenceNarration
from moe_spam.narration.scripts.model_diagram import ModelDiagramNarration
from moe_spam.narration.scripts.series import ConclusionNarration, IntroNarration
from moe_spam.narration.scripts.why_moe import WhyMoeNarration

SCRIPTS = {"intro": IntroNarration,
           "architecture": ArchitectureNarration,
           "how-it-works": HowItWorksNarration,
           "inference": InferenceNarration,
           "model-diagram": ModelDiagramNarration,
           "why-moe": WhyMoeNarration,
           "conclusion": ConclusionNarration}
