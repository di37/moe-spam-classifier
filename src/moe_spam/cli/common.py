"""Argument types and options shared by the ``moe-spam`` commands."""

import argparse
import importlib
import math
from abc import ABC, abstractmethod

from moe_spam.analysis.examples import ExampleFinder
from moe_spam.errors import MoeSpamError
from moe_spam.viz.architecture.layout import PanelGrid, fits_on_screen
from moe_spam.viz.encoder import FPS


class Command(ABC):
    """One ``moe-spam`` subcommand: it declares its options and runs itself.

    Attributes:
        name: The subcommand, as typed.
        help: One line on what it does.
    """

    name = ""
    help = ""

    @abstractmethod
    def add_arguments(self, parser):
        """Adds the command's options to its ``argparse`` sub-parser."""

    @abstractmethod
    def run(self, args, parser):
        """Runs the command.

        Args:
            args: The parsed command line.
            parser: The command's sub-parser, to report usage errors with.

        Returns:
            Whatever is useful to a caller in Python (``train`` returns the final metrics);
            the command line ignores it.
        """


def positive_int(text):
    """``argparse`` type for counts: an int of at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def float_at_least(low, inclusive):
    """Returns an ``argparse`` type for finite floats above ``low`` (or at it, if inclusive)."""
    def parse(text):
        value = float(text)
        if not math.isfinite(value) or value < low or (value == low and not inclusive):
            raise argparse.ArgumentTypeError(
                f"must be a number {'at least' if inclusive else 'more than'} {low}, got {text}")
        return value
    parse.__name__ = "number"  # argparse names the type in its error: "invalid number value"
    return parse


def add_fps_option(parser, default=FPS):
    """Adds ``--fps``, from 1 to 60."""
    parser.add_argument("--fps", type=int, default=default, choices=range(1, 61), metavar="FPS",
                        help=f"frames per second, 1 to 60 (default: {default})")


def add_video_options(parser, checkpoint):
    """Adds the options every video command has.

    Args:
        parser: The command's sub-parser.
        checkpoint: The default checkpoint the video is drawn from.
    """
    parser.add_argument("checkpoint", nargs="?", default=str(checkpoint),
                        help=f"trained model to draw (default: {checkpoint})")
    add_fps_option(parser)
    parser.add_argument("--no-video", action="store_true", help="only draw the frames")


def ranked_examples(checkpoint, data):
    """Returns the example messages the videos show, chosen to fit on screen.

    Args:
        checkpoint: The trained model and its vocabulary.
        data: The prepared ``SpamData``; the examples come from its test messages.

    Returns:
        ``{"spam": Pick, "ham": Pick}``.
    """
    size = PanelGrid.size()
    return ExampleFinder(checkpoint.vocab).ranked(
        checkpoint.model, list(data.test_messages), fits=lambda trace: fits_on_screen(trace, size))


def finish(video, args):
    """Renders ``video`` and, unless ``--no-video``, encodes it."""
    print(f"drew {video.render()} frames")
    if not args.no_video:
        video.encode()


def manim_video(module, name):
    """Returns the Manim video class ``name`` from ``module``, once Manim is known to be there.

    Raises:
        MoeSpamError: If Manim is not installed.
    """
    try:
        import manim  # noqa: F401  (checked first, so a missing Manim is named as such)
    except ImportError as error:
        raise MoeSpamError('the Manim videos need Manim: pip install -e ".[manim]"') from error
    return getattr(importlib.import_module(module), name)


class ManimCommand:
    """Mixed into a video command: draws the same video, from the same inputs, with Manim.

    The command it is mixed into gathers the video's inputs in ``inputs(args)``.

    Attributes:
        manim_video: ``(module, class name)`` of the Manim video.
    """

    manim_video = None

    def run(self, args, parser):
        """Gathers the inputs as the matplotlib command does, then draws the Manim video."""
        video = manim_video(*self.manim_video)
        finish(video(*self.inputs(args), fps=args.fps), args)
