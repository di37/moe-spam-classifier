"""A YouTube thumbnail: a crop of one video frame on top, then a pill, a title and a subline.

The look is the IR theme's, as on the series' site and in the thumbnails of Animated Machine
Learning Algorithms: the picture fades into a navy band that holds an orange pill, a white
bold title and a pale subline. The frame is picked by beat, so it follows the video if the
video is rendered again with other timing.
"""

import io
import subprocess
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from moe_spam.errors import MoeSpamError
from moe_spam.viz.style import EXPERT_COLORS

SIZE = (1280, 720)        # YouTube's recommended thumbnail size
PICTURE_HEIGHT = 470      # the crop of the frame fills the thumbnail's top this far down
FADE = 130                # pixels over which the picture fades into the band
MARGIN = 56
NAVY, PALE, WHITE = "#0f2541", "#cfe3ff", "#ffffff"
ORANGE = EXPERT_COLORS[1]
TITLE_SIZES = tuple(range(96, 59, -4))  # the title is drawn at the largest that fits one line
SUBLINE_SIZE, PILL_SIZE = 36, 26
PILL_HEIGHT, PILL_PAD = 44, 16
GAPS = (22, 14)           # pill to title, title to subline
QUALITY = 90
MAX_BYTES = 2_000_000     # YouTube refuses larger thumbnails
ARIAL_BOLD = ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "Arial Bold.ttf", "arialbd.ttf")


@dataclass(frozen=True)
class Shot:
    """Which frame of a video a thumbnail shows, and the part of it that fills the picture.

    Attributes:
        step: The beat the frame belongs to.
        crop: ``(left, top, right)`` of the picture, as shares of the frame's width and
            height; its height follows from the picture's shape.
        fraction: How far through the beat the frame is (0: its first frame, 1: its last).
        occurrence: Which of the beats with that step (0: the first, -1: the last).
    """

    step: str
    crop: tuple[float, float, float]
    fraction: float = 0.95
    occurrence: int = 0

    def __post_init__(self):
        """Refuses a crop outside the frame or a point outside the beat."""
        left, top, right = self.crop
        if not (0 <= left < right <= 1 and 0 <= top < 1):
            raise ValueError(f"crop {self.crop} is not inside the frame")
        if not 0 <= self.fraction <= 1:
            raise ValueError(f"fraction {self.fraction} is not between 0 and 1")

    def seconds(self, timeline):
        """Returns the frame's time in the video, given the ``Timeline`` of its beats.

        Raises:
            MoeSpamError: If no beat of the video has the shot's step.
        """
        matches = [k for k, beat in enumerate(timeline.beats) if beat.step == self.step]
        if not matches:
            raise MoeSpamError(f"no beat {self.step!r} in the video")
        k = matches[self.occurrence]
        frames = sum(timeline.beats[k].frames(timeline.fps))
        return timeline.starts[k] + self.fraction * (frames - 1) / timeline.fps


@dataclass(frozen=True)
class Thumbnail:
    """One video's thumbnail.

    Attributes:
        key: The file name without extension, in playlist order (``00_introduction``).
        video: The video's name for ``moe-spam narrate`` (``intro``), whose beats place the shot.
        pill: The label above the title (``PART 1 OF 7``).
        title: The headline, on one line.
        subline: One line under it.
        shot: The frame and the part of it shown.
    """

    key: str
    video: str
    pill: str
    title: str
    subline: str
    shot: Shot


def bold_font(size):
    """Arial Bold where it is installed, else the DejaVu Sans Bold that matplotlib ships."""
    for path in ARIAL_BOLD:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    fallback = font_manager.FontProperties(family="DejaVu Sans", weight="bold")
    return ImageFont.truetype(font_manager.findfont(fallback), size)


def frame_at(video, seconds):
    """Returns the frame ``video`` shows at ``seconds``, as an RGB image.

    Raises:
        MoeSpamError: If the video cannot be read there.
    """
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-ss", f"{seconds:.3f}",
               "-i", str(video), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0 or not result.stdout:
        reason = result.stderr.decode(errors="replace").strip() or "no frame there"
        raise MoeSpamError(f"could not read {video} at {seconds:.2f} s: {reason}")
    return Image.open(io.BytesIO(result.stdout)).convert("RGB")


def picture(frame, crop):
    """Returns the ``crop`` of ``frame``, scaled to the thumbnail's width and picture height.

    Raises:
        MoeSpamError: If the crop's height takes it past the bottom of the frame.
    """
    width, height = frame.size
    left, top, right = crop
    box_width = (right - left) * width
    bottom = top * height + box_width * PICTURE_HEIGHT / SIZE[0]
    if bottom > height + 0.5:
        raise MoeSpamError(f"crop {crop} runs off the frame: it would end {bottom / height:.3f} "
                           f"of the way down")
    box = (round(left * width), round(top * height), round(right * width), round(bottom))
    return frame.crop(box).resize((SIZE[0], PICTURE_HEIGHT), Image.LANCZOS)


def title_font(draw, title):
    """Returns the largest title font at which ``title`` fits on one line.

    Raises:
        MoeSpamError: If it does not fit even at the smallest size.
    """
    room = SIZE[0] - 2 * MARGIN
    for size in TITLE_SIZES:
        font = bold_font(size)
        if draw.textlength(title, font=font) <= room:
            return font
    raise MoeSpamError(f"title {title!r} does not fit on one line of a thumbnail")


def _band():
    """The navy band: clear over the picture, fading in over its bottom, solid below it."""
    band = Image.new("RGBA", SIZE, NAVY)
    alpha = Image.new("L", SIZE, 255)
    shade = ImageDraw.Draw(alpha)
    shade.rectangle([0, 0, SIZE[0], PICTURE_HEIGHT - FADE], fill=0)
    for y in range(PICTURE_HEIGHT - FADE, PICTURE_HEIGHT):
        shade.line([(0, y), (SIZE[0], y)], fill=round(255 * (y - PICTURE_HEIGHT + FADE) / FADE))
    band.putalpha(alpha)
    return band


def render(frame, thumbnail):
    """Returns ``thumbnail`` drawn over its crop of ``frame``, as a 1280 × 720 RGB image.

    Raises:
        MoeSpamError: If the crop runs off the frame, or the title or subline does not fit.
    """
    canvas = Image.new("RGBA", SIZE, NAVY)
    canvas.paste(picture(frame, thumbnail.shot.crop), (0, 0))
    canvas = Image.alpha_composite(canvas, _band())
    draw = ImageDraw.Draw(canvas)
    title = title_font(draw, thumbnail.title)
    subline, pill = bold_font(SUBLINE_SIZE), bold_font(PILL_SIZE)
    if draw.textlength(thumbnail.subline, font=subline) > SIZE[0] - 2 * MARGIN:
        raise MoeSpamError(f"subline {thumbnail.subline!r} does not fit on one line of a "
                           f"thumbnail")
    y_subline = SIZE[1] - MARGIN - SUBLINE_SIZE
    y_title = y_subline - GAPS[1] - title.size
    y_pill = y_title - GAPS[0] - PILL_HEIGHT
    pill_width = draw.textlength(thumbnail.pill, font=pill) + 2 * PILL_PAD
    draw.rounded_rectangle([MARGIN, y_pill, MARGIN + pill_width, y_pill + PILL_HEIGHT],
                           radius=10, fill=ORANGE)
    draw.text((MARGIN + PILL_PAD, y_pill + (PILL_HEIGHT - PILL_SIZE) / 2 - 2), thumbnail.pill,
              font=pill, fill=WHITE)
    draw.text((MARGIN, y_title), thumbnail.title, font=title, fill=WHITE)
    draw.text((MARGIN, y_subline), thumbnail.subline, font=subline, fill=PALE)
    return canvas.convert("RGB")


def save(image, path, max_bytes=MAX_BYTES):
    """Writes ``image`` to ``path`` as a JPEG and returns the path.

    Raises:
        MoeSpamError: If the file is over ``max_bytes``, which YouTube would refuse.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "JPEG", quality=QUALITY, optimize=True)
    size = path.stat().st_size
    if size > max_bytes:
        raise MoeSpamError(f"{path} is {size:,} bytes, over the {max_bytes:,} a thumbnail may be")
    return path
