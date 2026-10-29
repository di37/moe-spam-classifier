"""The training video's dashboard: one frame per kept step, in a layout that never moves.

The layout sits a little lower than the frame's top, below a caption under the title, the way the
other videos explain each scene; ``TrainingLesson`` fills that caption in.
"""

from moe_spam.viz.canvas import CAPTION_X, CAPTION_Y, Canvas
from moe_spam.viz.panels import draw_curve, draw_load, draw_shares, draw_tokens
from moe_spam.viz.style import GRID, INK, INK_2, MUTED
from moe_spam.viz.ternary import Ternary
from moe_spam.viz.video import FrameWriter

TITLE = "Tiny BERT + mixture of experts, learning ham vs spam"
LOSS_LIMITS = (1e-3, 2.0)
CAPTION_CHARS = 170  # as the other videos wrap a scene's caption
DASHBOARD_SCALE = 0.94  # the panels' heights and positions, scaled to leave the caption room
# The token panel keeps its full height (a three-line message and the legend need it): its top
# moves down with the others and its bottom into the gap above the next heading.
TOKENS_RECT = [0.46, 0.47, 0.29, 0.355]


def _fit(rect):
    """A dashboard rectangle, lowered and shortened to leave the caption its room."""
    left, bottom, width, height = rect
    return [left, bottom * DASHBOARD_SCALE, width, height * DASHBOARD_SCALE]


def balancing_label(aux_weight):
    """Says whether a run used the load-balancing loss, and with what weight."""
    if aux_weight == 0:
        return "without load balancing (aux weight 0)"
    return f"with load balancing (aux weight {aux_weight:g})"


class TrainingFrames:
    """Draws a training run's kept steps, all sharing one zoom on the routing triangle.

    Attributes:
        history: The run's ``History``.
        total_steps: The steps of the whole run (every curve's x axis).
        n_spam: Spam in the test set.
        n_ham: Ham in the test set.
        group_labels: The heatmap's row labels.
        aux_weight: The weight of the run's load-balancing loss (0: none), named in the title.
    """

    def __init__(self, history, total_steps, n_spam, n_ham, group_labels, aux_weight):
        """Creates the frames of a run; see the attributes."""
        self.history = history
        self.total_steps = total_steps
        self.n_spam = n_spam
        self.n_ham = n_ham
        self.group_labels = tuple(group_labels)
        self.aux_weight = aux_weight

    @classmethod
    def of(cls, run):
        """Returns the frames of a ``TrainingRun``."""
        data = run.data
        return cls(run.history, run.config.steps, data.n_spam, data.n_ham,
                   data.groups.labels(data.test_ids), run.config.aux_weight)

    def render(self, frame_dir):
        """Draws every kept step as ``frame_dir/<step>.jpg``.

        Args:
            frame_dir: The folder of the frames; earlier frames in it are deleted first.

        Returns:
            The number of frames.
        """
        writer = FrameWriter(frame_dir)
        writer.clear()
        half_width = self.half_width  # one zoom for every frame, computed once
        for index, (step, _, _) in enumerate(self.history.kept):
            with Canvas(writer.path(step)) as canvas:
                self.draw(canvas, index, half_width=half_width)
        return len(self.history.kept)

    @property
    def half_width(self):
        """The one zoom on the routing triangle that every kept step shares."""
        return Ternary.view([state.cls_probs for _, _, state in self.history.kept])

    def draw(self, canvas, index, caption=None, chapter=None, half_width=None):
        """Draws kept step ``index`` on ``canvas``.

        Args:
            canvas: The frame's ``Canvas``.
            index: Which kept step.
            caption: The words under the title, or None.
            chapter: The lesson chapter named before the step count, or None.
            half_width: The triangle's zoom; computed from every kept step if not given.
        """
        step, n_logged, state = self.history.kept[index]
        steps = f"step {step:,} of {self.total_steps:,}"
        canvas.title(f"{TITLE}   |   {balancing_label(self.aux_weight)}",
                     steps if chapter is None else f"{chapter}  ·  {steps}")
        if caption:
            canvas.caption(CAPTION_X, CAPTION_Y, caption, CAPTION_CHARS)
        self._draw_routing(canvas, state, self.half_width if half_width is None else half_width)
        self._draw_curves(canvas, n_logged)

    def _draw_routing(self, canvas, state, half_width):
        ax = canvas.axes(_fit([0.01, 0.06, 0.43, 0.82]))
        Ternary.draw(ax, state.cls_probs, state.is_spam, state.wrong, half_width)
        ax.set_title("Layer 2 router: where each test message's [CLS] token is sent",
                     fontsize=12, loc="center")
        zoom = "" if half_width is None else "   (zoomed in on the centre)"
        canvas.text(0.03, 0.025 * DASHBOARD_SCALE, f"{int(state.wrong.sum())} of "
                    f"{len(state.wrong):,} test messages misclassified{zoom}", fontsize=11,
                    color=INK_2)

        ax = canvas.axes(TOKENS_RECT)
        draw_tokens(ax, state.examples)
        ax.set_title("Layer 1: the expert that processes each token", fontsize=12)

        canvas.text(0.46, 0.455 * DASHBOARD_SCALE, "Layer 1: where each kind of token goes",
                    fontsize=12, color=INK)
        canvas.text(0.46, 0.43 * DASHBOARD_SCALE,
                    "share of each group's test tokens sent to each expert", fontsize=10,
                    color=INK_2)
        ax = canvas.axes(_fit([0.575, 0.04, 0.17, 0.32]))
        draw_shares(ax, state.group_shares, self.group_labels)

    def _draw_curves(self, canvas, n):
        """The history up to the n-th logged step, on axes that span the whole run."""
        history = self.history
        steps = history.steps[:n]
        ax = canvas.axes(_fit([0.79, 0.66, 0.195, 0.22]))
        for (name, values), color in zip(history.losses.items(), (MUTED, INK), strict=False):
            draw_curve(ax, steps, values[:n], color, name)
        ax.set_yscale("log")
        ax.set_ylim(*LOSS_LIMITS)
        ax.set_title("Loss (binary cross-entropy)")
        self._finish_curve_axes(ax)

        ax = canvas.axes(_fit([0.79, 0.36, 0.195, 0.22]))
        for (name, values), color in zip(history.errors.items(), (INK, MUTED), strict=False):
            draw_curve(ax, steps, values[:n], color, name)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(0, 1.3 * max(self.n_spam, self.n_ham))
        ax.set_title(f"Test errors ({self.n_spam:,} spam, {self.n_ham:,} ham)")
        self._finish_curve_axes(ax)

        for layer, bottom in enumerate((0.175, 0.06)):
            ax = canvas.axes(_fit([0.79, bottom, 0.195, 0.085]))
            draw_load(ax, steps, [load[layer] for load in history.loads[:n]], self.total_steps)
            ax.set_ylabel(f"layer {layer + 1}", rotation=0, ha="right", va="center")
            if layer == 0:
                ax.set_title("Share of tokens per expert")
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("training step   (dashed: an even split)")

    def _finish_curve_axes(self, ax):
        ax.set_xlim(0, self.total_steps)
        ax.grid(color=GRID, lw=0.8)
        ax.legend(fontsize=9, loc="upper right", frameon=False, labelcolor=INK_2)
