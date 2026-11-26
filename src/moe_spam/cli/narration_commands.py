"""``moe-spam narrate``: voice the Manim and training videos with AI text-to-speech."""

import argparse

from moe_spam.cli.common import Command
from moe_spam.cli.lesson_commands import WhyMoeManimCommand
from moe_spam.cli.series_commands import ConclusionManimCommand, IntroManimCommand
from moe_spam.cli.video_commands import (
    ArchitectureManimCommand,
    HowItWorksManimCommand,
    InferenceManimCommand,
    ModelDiagramManimCommand,
)
from moe_spam.narration.narrator import Narrator
from moe_spam.narration.scripts import SCRIPTS
from moe_spam.narration.scripts.training import TrainingNarration, saved_lesson
from moe_spam.narration.speech import DEFAULT_MODEL, DEFAULT_VOICE, SPEEDS, Voice
from moe_spam.paths import PATHS
from moe_spam.training.config import MOE_RUN, NOAUX_RUN

ALL = "all"
# The command that renders each Manim video gathers its inputs; its narration uses the same.
RENDERERS = {"intro": IntroManimCommand, "architecture": ArchitectureManimCommand,
             "how-it-works": HowItWorksManimCommand, "inference": InferenceManimCommand,
             "model-diagram": ModelDiagramManimCommand, "why-moe": WhyMoeManimCommand,
             "conclusion": ConclusionManimCommand}
# Each training video is told from its own run's record.
TRAINING = {"training-moe": MOE_RUN, "training-moe-noaux": NOAUX_RUN}
VIDEOS = (*SCRIPTS, *TRAINING)


def speed(text):
    """``argparse`` type for the speaking speed: a number within ``SPEEDS``."""
    value = float(text)
    low, high = SPEEDS
    if not low <= value <= high:
        raise argparse.ArgumentTypeError(f"must be from {low} to {high}, got {text}")
    return value


class NarrateCommand(Command):
    """``moe-spam narrate``: record a video's lines and mux them into a copy of it."""

    name = "narrate"
    help = "voice the Manim and training videos with AI text-to-speech (needs an API key)"

    def add_arguments(self, parser):
        """Adds the video to narrate, the checkpoint, the voice and ``--dry-run``."""
        checkpoint = PATHS.checkpoint(MOE_RUN)
        parser.add_argument("video", choices=(*VIDEOS, ALL), help="the video to narrate")
        parser.add_argument("checkpoint", nargs="?", default=str(checkpoint),
                            help=f"trained model the Manim videos were drawn from (default: "
                                 f"{checkpoint}); a training video uses its own run's")
        parser.add_argument("--dry-run", action="store_true",
                            help="print each line's timing and what recording costs; record "
                                 "nothing")
        parser.add_argument("--voice", default=DEFAULT_VOICE,
                            help=f"text-to-speech voice ID (default: {DEFAULT_VOICE})")
        parser.add_argument("--model", default=DEFAULT_MODEL,
                            help="text-to-speech model ID (default: the service's multilingual "
                                 "model)")
        parser.add_argument("--speed", type=speed, default=1.0,
                            help=f"speaking speed, {SPEEDS[0]} to {SPEEDS[1]} (default: 1)")

    def run(self, args, parser):
        """Builds each chosen video's narration, then prints its plan or records and muxes it.

        Returns:
            The narrated videos' paths (none for a dry run).
        """
        narrator = Narrator(Voice(voice_id=args.voice, model_id=args.model, speed=args.speed))
        names = VIDEOS if args.video == ALL else (args.video,)
        narrated = []
        for name in names:
            script = self.script(name, args.checkpoint)
            if args.dry_run:
                print(narrator.report(script))
            else:
                narrated.append(narrator.narrate(script))
        return narrated

    @staticmethod
    def script(name, checkpoint):
        """Returns the video's narration, built from the same inputs as the video.

        A Manim video's inputs are gathered as its render command gathers them (the inference
        video's timings are always the saved ones, the ones it shows); a training video's
        come from its run's record.
        """
        if name in TRAINING:
            return TrainingNarration(*saved_lesson(TRAINING[name]))
        args = argparse.Namespace(checkpoint=checkpoint, reuse=True)
        return SCRIPTS[name](*RENDERERS[name]().inputs(args))
