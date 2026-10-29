r"""Text as Manim shapes: matplotlib's own glyph outlines, where a matplotlib frame puts them.

Every string goes through matplotlib's mathtext parser, so plain text comes out in the
project's sans-serif font and ``$...$`` in Computer Modern, as on the matplotlib frames,
with no LaTeX installed. matplotlib itself lays a block out, as a frame does at its dpi: the
same box, line spacing and ``ha``/``va`` anchoring, whichever matplotlib is installed. The
glyphs are unhinted outlines, so each line's glyphs are spaced out to the width the frame's
hinted text takes, and a line ends where it ends on the frame.

One Manim unit is one inch of the 16 × 9 inch canvas, so a font size in points is
``size / 72`` units.
"""

import textwrap

import numpy as np
from manim import ORIGIN, VGroup, VMobject
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cbook import is_math_text
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.text import Text
from matplotlib.textpath import text_to_path

from moe_spam.viz.style import DPI, INK, MATH_FONT

POINTS_PER_UNIT = 72  # one unit is an inch
_FRAME = Figure(dpi=DPI)  # text is laid out on it as on a frame
_RENDERER = FigureCanvasAgg(_FRAME).get_renderer()


class Glyphs(VGroup):
    """A block of text: one ``VGroup`` of glyph shapes per line.

    Attributes:
        source: The text.
        lines: The lines, each a ``Glyphs`` whose ``source`` is the line.
        anchor: The point the block was placed at.
        baselines: The height of each line's baseline.
        layout_width: The width a frame gives the block (its ink is a little narrower).
        box: ``(x0, y0, x1, y1)``: the layout box a frame gives the block (matplotlib's text
            bbox), or None for a line.
    """

    def __init__(self, source, lines=(), anchor=ORIGIN, baselines=(), layout_width=0.0,
                 box=None):
        super().__init__(*lines)
        self.source = source
        self.lines = list(lines)
        self.anchor = np.array(anchor, dtype=float)
        self.baselines = list(baselines)
        self.layout_width = layout_width
        self.box = None if box is None else tuple(box)


def text(string, size, color=INK, *, weight="normal", style="normal", family=None, ha="left",
         va="baseline", linespacing=None, at=ORIGIN):
    r"""Returns ``string`` (one or more lines) as glyph shapes, anchored at ``at``.

    Args:
        string: The text; ``$...$`` is math, ``\n`` starts a new line.
        size: The font size, in points.
        color: The fill colour.
        weight: ``"normal"`` or ``"bold"``.
        style: ``"normal"`` or ``"italic"``.
        family: The font family, or None for the project's default sans-serif.
        ha: ``"left"``, ``"center"`` or ``"right"``: which side of the block is at ``at``.
        va: ``"baseline"`` (of the last line, as matplotlib has it), ``"top"``,
            ``"center"``, ``"bottom"`` or ``"center_baseline"``.
        linespacing: As matplotlib's: None for its default.
        at: The anchor point.
    """
    prop = FontProperties(size=size, weight=weight, style=style, family=family,
                          math_fontfamily=MATH_FONT)
    box, rows = _layout(string, prop, ha, va, linespacing)
    at = np.asarray(at, dtype=float)
    lines = []
    for row, width, (x, y) in rows:
        origin = at + [x, y, 0.0]
        lines.append(Glyphs(row, _line(row, prop, size, color, origin, width), origin,
                            [origin[1]], width))
    x0, y0, x1, y1 = box
    return Glyphs(string, lines, at, [line.baselines[0] for line in lines], x1 - x0,
                  (at[0] + x0, at[1] + y0, at[0] + x1, at[1] + y1))


def wrapped(string, chars, size, color=INK, **style):
    """Returns ``string`` wrapped at ``chars`` characters per line, as ``text`` lays it out."""
    return text("\n".join(textwrap.wrap(string, chars)), size, color, **style)


def _layout(string, prop, ha, va, linespacing):
    """Matplotlib's layout of ``string`` anchored at (0, 0), in units.

    Returns:
        ``(box, rows)``: the layout box ``(x0, y0, x1, y1)``, and ``(line, width, (x, y))``
        per line, ``(x, y)`` being where its baseline starts.
    """
    spacing = {} if linespacing is None else {"linespacing": linespacing}
    artist = Text(0, 0, string, fontproperties=prop, ha=ha, va=va, **spacing)
    artist.set_figure(_FRAME)
    bbox, info, _ = artist._get_layout(_RENDERER)  # the only API that places each line
    rows = []
    for line, (width, *_), *place in info:
        # matplotlib 3.11 gives (line, (w, a, d), (x, y)); earlier ones (line, (w, h), x, y)
        x, y = place[0] if len(place) == 1 else place
        rows.append((line, width / DPI, (x / DPI, y / DPI)))
    return tuple(np.array([bbox.x0, bbox.y0, bbox.x1, bbox.y1]) / DPI), rows


def _plain(row):
    r"""A line without math as matplotlib prints it: ``\$`` is a dollar sign."""
    return row.replace(r"\$", "$")


def _line(row, prop, size, color, origin, width):
    """The glyphs of one line, its baseline starting at ``origin``, spread over ``width``."""
    if not row:
        return []
    # mathtext lays out every line; a line without math has its dollar signs escaped for it
    parsed = row if is_math_text(row) else _plain(row).replace("$", r"\$")
    glyph_info, glyph_map, rects = text_to_path.get_glyphs_mathtext(prop, parsed)
    unit = size / text_to_path.FONT_SCALE / POINTS_PER_UNIT  # glyphs come at FONT_SCALE points
    advance = _advance(parsed, prop) * unit
    spread = np.array([width / advance if advance else 1.0, 1.0, 1.0])  # hinted / unhinted
    shapes = []
    for glyph_id, ox, oy, scale in glyph_info:
        if glyph_id not in _OUTLINES:
            _OUTLINES[glyph_id] = _cubic_points(*glyph_map[glyph_id])
        if len(_OUTLINES[glyph_id]):  # a space has no outline, and gets no shape
            place = np.array([ox, oy, 0.0]) * spread
            shapes.append(_shape(_OUTLINES[glyph_id] * scale + place, unit, origin, color))
    for verts, codes in rects:  # fraction bars and the like
        shapes.append(_shape(_cubic_points(verts, codes) * spread, unit, origin, color))
    return shapes


def _advance(parsed, prop):
    """The width mathtext sets ``parsed`` in, at ``FONT_SCALE`` points, unhinted."""
    scaled = prop.copy()
    scaled.set_size(text_to_path.FONT_SCALE)
    return text_to_path.mathtext_parser.parse(parsed, text_to_path.DPI, scaled)[0]


_OUTLINES = {}  # matplotlib's glyph id: its outline as Manim points, at FONT_SCALE


def _shape(points, unit, origin, color):
    color = to_hex(color)
    mob = VMobject(fill_color=color, fill_opacity=1, stroke_color=color, stroke_width=0)
    return mob.set_points(points * unit + origin)


def _cubic_points(verts, codes):
    """Converts a matplotlib path's lines and curves to Manim's points, four per cubic."""
    scratch = VMobject()
    points = [np.array([x, y, 0.0]) for x, y in np.asarray(verts, dtype=float)]
    i, start = 0, None
    while i < len(codes):
        code = codes[i]
        if code == Path.MOVETO:
            start = points[i]
            scratch.start_new_path(start)
            i += 1
        elif code == Path.LINETO:
            scratch.add_line_to(points[i])
            i += 1
        elif code == Path.CURVE3:
            scratch.add_quadratic_bezier_curve_to(points[i], points[i + 1])
            i += 2
        elif code == Path.CURVE4:
            scratch.add_cubic_bezier_curve_to(points[i], points[i + 1], points[i + 2])
            i += 3
        else:  # CLOSEPOLY (its vertex is ignored) or STOP
            if code == Path.CLOSEPOLY and start is not None:
                scratch.add_line_to(start)
            i += 1
    return scratch.points.copy()
