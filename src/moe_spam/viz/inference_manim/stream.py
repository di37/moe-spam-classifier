"""What the lanes and the work counter show at each moment of the stream, as plain numbers.

The matplotlib video lets ``motion.token_progress`` say how many tokens have gone in (``done``,
a float). Token ``k``'s turn runs from ``done = k`` to ``k + 1``; ``frac`` is how far into it the
stream is. In its turn a token:

* is in the word boxes, and is counted at once, as the matplotlib video counts it: its
  multiply-adds grow into the work bars over the first ``COUNT_GROW`` of its turn, so a bar
  shows the work its number counts;
* is carried by a dot along each lane's arrow, in the MoE lane to the router first;
* lights the layers while they work on it, for about as long as the matplotlib video lights
  them (``LIT_SHARE`` of its turn), from when its dot arrives.

At the end of a turn, once the layers are dark, the next token's word fades in over the current
one, so that it is fully drawn when the token goes in, when the matplotlib video shows it. The
last token stays lit, so the stream ends on the frame the matplotlib video ends on.
"""

from dataclasses import dataclass

from moe_spam.viz.inference.video import LIT_SHARE
from moe_spam.viz.video import ease

ROUTER_AT = 0.15  # the MoE lane's dot reaches the router
ARRIVE = 0.35  # the dots reach the networks
DOT_IN, ABSORB = 0.05, 0.06  # a dot fades in as it sets off, and fades into its network
RAMP = 0.12  # a light takes this share of a turn to come on, or to go off
WORD_SWAP = 1 - (LIT_SHARE + RAMP)  # the next word fades in once the layers are dark
COUNT_GROW = RAMP  # a counted token's multiply-adds grow into the bars this share of its turn

__all__ = ["ABSORB", "ARRIVE", "COUNT_GROW", "LIT_SHARE", "RAMP", "ROUTER_AT", "WORD_SWAP",
           "StreamState", "stream_state"]


@dataclass(frozen=True)
class StreamState:
    """The lanes and the counter at one moment of the stream.

    Attributes:
        token: The token in the lanes (the matplotlib video's current token).
        words: ``(token, strength)`` of each word in the boxes: the token's, and while they
            swap, the next one's; strengths add up to 1 (to less while the first one comes in).
        dot: How far into its turn the token is while its dot travels (``frac``), else None.
        dot_opacity: How strongly the dot is drawn.
        router: How lit the router is, in the colour of its choice (0 to 1).
        lit: How lit the layers working on the token are (0 to 1).
        worked: The tokens whose work the bars show: ``counted``, but for a fraction while
            a counted token's work grows in.
        counted: The tokens counted in the chart's title and numbers.
    """

    token: int
    words: tuple = ()
    dot: float | None = None
    dot_opacity: float = 0.0
    router: float = 0.0
    lit: float = 0.0
    worked: float = 0.0
    counted: int = 0


def stream_state(done, n):
    """The ``StreamState`` when ``done`` of the ``n`` tokens have gone in."""
    if done >= n:
        return StreamState(token=n - 1, words=((n - 1, 1.0),), router=1.0, lit=1.0,
                           worked=float(n), counted=n)
    k = int(done)
    frac = done - k
    off = 1.0 if k == n - 1 else ease((LIT_SHARE + RAMP - frac) / RAMP)
    return StreamState(
        token=k,
        words=_words(k, frac, n),
        dot=frac if frac < ARRIVE + ABSORB else None,
        dot_opacity=min(ease(frac / DOT_IN), ease((ARRIVE + ABSORB - frac) / ABSORB)),
        router=min(ease((frac - ROUTER_AT) / RAMP), off),
        lit=min(ease((frac - ARRIVE) / RAMP), off),
        worked=k + ease(frac / COUNT_GROW),
        counted=min(n, k + 1),
    )


def _words(k, frac, n):
    """``(token, strength)`` of the words in the boxes at ``frac`` of token ``k``'s turn."""
    if k == 0 and frac < WORD_SWAP:  # the first word comes in from nothing
        return ((0, ease(frac / WORD_SWAP)),)
    if k < n - 1 and frac > 1 - WORD_SWAP:
        coming = ease((frac - 1 + WORD_SWAP) / WORD_SWAP)
        return ((k, 1 - coming), (k + 1, coming))
    return ((k, 1.0),)
