"""Places taken from a real matplotlib frame: text boxes, arrow paths and token chips.

Some layouts are matplotlib's own work: where it puts tick labels and axis labels, how far an
annotation's arrow stops short of its points, how big the box round a chip's word is. Rather
than redo that work, the port draws the matplotlib version on a ``Canvas`` once, reads the
places off it, and draws Manim shapes there. Pixels are those of the 2560 × 1440 frame.
"""

from contextlib import contextmanager

from manim import PI, VGroup, VMobject
from matplotlib.colors import to_hex

from moe_spam.viz.canvas import Canvas
from moe_spam.viz.manim_kit.glyphs import POINTS_PER_UNIT, text
from moe_spam.viz.manim_kit.layout import figure_point, stroke_width
from moe_spam.viz.shapes import HEIGHT, WIDTH
from moe_spam.viz.style import FIGURE_PX

QUARTER_TURN = 90  # degrees: a y label's rotation
CHIP_PAD = 0.25  # the chips' "round,pad=0.25" box, in font sizes (``draw_block``)
VIEW_SLACK = 1e-9  # data units: a tick this close outside the limits is still drawn


def pixel_point(x, y):
    """The Manim point of pixel ``(x, y)`` of a matplotlib frame, from its bottom-left corner."""
    width, height = FIGURE_PX
    return figure_point(x / width, y / height)


@contextmanager
def drawn(rect):
    """Yields ``(axes, draw)``: new axes at layout ``rect``; ``draw()`` returns a renderer.

    The axes are on a ``Canvas`` that is never saved; ``draw()`` lays the frame out as
    ``savefig`` would and returns the renderer that measured it.
    """
    with Canvas() as canvas:
        figure = canvas.figure

        def draw():
            renderer = figure.canvas.get_renderer()
            figure.draw(renderer)
            return renderer

        yield canvas.axes(rect), draw


def measured_text(artist, renderer):
    """A matplotlib ``Text`` as glyphs, centred in the box matplotlib laid it out in.

    Its lines are aligned as its ``ha`` says; a text turned a quarter turn (a y label) is
    turned about its box's centre.
    """
    turn = round(artist.get_rotation())
    if turn not in (0, QUARTER_TURN):
        raise ValueError(f"{artist.get_text()!r} is turned {turn} degrees; only 0 and "
                         f"{QUARTER_TURN} can be drawn")
    box = artist.get_window_extent(renderer)
    style = {"weight": artist.get_fontweight(), "style": artist.get_fontstyle(),
             "linespacing": artist.get_linespacing()}
    color, size = to_hex(artist.get_color()), artist.get_fontsize()
    (x0, y0), (x1, y1) = box.get_points()
    centre = pixel_point((x0 + x1) / 2, (y0 + y1) / 2)
    if turn == QUARTER_TURN:
        glyphs = text(artist.get_text(), size, color, ha="center", va="center", at=centre,
                      **style)
        return glyphs.rotate(PI / 2, about_point=centre)
    ha = artist.get_horizontalalignment()
    x = {"left": x0, "center": (x0 + x1) / 2, "right": x1}[ha]
    return text(artist.get_text(), size, color, ha=ha, va="center",
                at=[pixel_point(x, 0)[0], centre[1], 0], **style)


def arrow_strokes(patch):
    """The lines of a drawn ``FancyArrowPatch`` (its shaft and an open head), as strokes.

    They are drawn in the patch's own colour and line width.
    """
    path = patch.get_transform().transform_path(patch.get_path())
    color, width = to_hex(patch.get_edgecolor()), stroke_width(patch.get_linewidth())
    strokes = VGroup()
    for vertices in path.to_polygons(closed_only=False):
        line = VMobject().set_points_as_corners([pixel_point(x, y) for x, y in vertices])
        strokes.add(line.set_stroke(color, width=width).set_fill(opacity=0))
    return strokes


def chip_boxes(chips, y, fontsize):
    """``(x0, x1, y0, y1)`` of the box round each chip's word, in full-frame data units.

    Args:
        chips: ``(word, x, expert)`` of each chip, centred on ``(x, y)``.
        y: The height of the chips' centres.
        fontsize: The words' size, in points.
    """
    with drawn([0, 0, 1, 1]) as (ax, draw):
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(0, HEIGHT)
        words = [ax.text(x, y, word, ha="center", va="center", fontsize=fontsize,
                         bbox={"boxstyle": f"round,pad={CHIP_PAD}"}) for word, x, _ in chips]
        renderer = draw()
        to_data = ax.transData.inverted()
        boxes = []
        for word in words:
            corners = word.get_bbox_patch().get_window_extent(renderer).get_points()
            (x0, y0), (x1, y1) = to_data.transform(corners)
            boxes.append((float(x0), float(x1), float(y0), float(y1)))
    return boxes


def chip_rounding(panel, fontsize):
    """The chips' corner radius in ``panel``'s x units: the box's pad, as ``round`` makes it."""
    return CHIP_PAD * fontsize / POINTS_PER_UNIT / panel.dx(1)


def in_view(value, limits):
    """Whether a tick at ``value`` is inside ``limits`` (matplotlib draws only those)."""
    lo, hi = sorted(limits)
    return lo - VIEW_SLACK <= value <= hi + VIEW_SLACK
