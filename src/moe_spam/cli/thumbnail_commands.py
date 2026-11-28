"""``moe-spam thumbnails``: draw the YouTube thumbnail of every video in the playlist."""

from moe_spam.cli.common import Command
from moe_spam.cli.narration_commands import NarrateCommand
from moe_spam.errors import MoeSpamError
from moe_spam.narration.timeline import Timeline
from moe_spam.paths import PATHS
from moe_spam.training.config import MOE_RUN
from moe_spam.viz.thumbnails.card import frame_at, render, save
from moe_spam.viz.thumbnails.series import THUMBNAILS


class ThumbnailsCommand(Command):
    """``moe-spam thumbnails``: one 1280 × 720 JPEG per video, from a frame of the video."""

    name = "thumbnails"
    help = "draw the playlist's YouTube thumbnails (1280x720 JPEGs) from the rendered videos"

    def add_arguments(self, parser):
        """Adds the checkpoint the Manim videos were drawn from."""
        checkpoint = PATHS.checkpoint(MOE_RUN)
        parser.add_argument("checkpoint", nargs="?", default=str(checkpoint),
                            help=f"trained model the Manim videos were drawn from (default: "
                                 f"{checkpoint}); a training video uses its own run's")

    def run(self, args, parser):
        """Finds each thumbnail's frame by its beat, draws the thumbnail and saves it.

        Returns:
            The thumbnails' paths, in playlist order.

        Raises:
            MoeSpamError: If a video is not rendered yet.
        """
        written = []
        for thumbnail in THUMBNAILS:
            script = NarrateCommand.script(thumbnail.video, args.checkpoint)
            video = PATHS.video(script.video).with_suffix(".mp4")
            if not video.is_file():
                raise MoeSpamError(f"{video} not found: render it first with "
                                   f"`moe-spam {script.render_command}`")
            seconds = thumbnail.shot.seconds(Timeline(script.beats()))
            out = save(render(frame_at(video, seconds), thumbnail), PATHS.thumbnail(thumbnail.key))
            print(f"{out}: {thumbnail.pill.lower()}, \"{thumbnail.title}\", from {video} at "
                  f"{seconds:.2f} s")
            written.append(out)
        return written
