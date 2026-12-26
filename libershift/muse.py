"""Muse-Glimmer backend: a dense sandwich-norm decoder behind a vision tower.

Everything the generic path does applies here -- one atom per ``down_proj``
column, one per attention head -- with a single difference that would silently
invert part of the edit if it were ignored.

**Sandwich norm.**  An ordinary pre-norm decoder writes a sublayer's output
straight into the residual stream::

    h = h + mlp(pre_norm(h))

so a write matrix's columns live in the same basis as the directions captured
from the residual stream.  Muse normalizes the output too::

    h = h + post_norm(mlp(pre_norm(h)))

and ``post_norm`` is an RMS norm with a learned per-channel gain, which here is
``1 + weight`` (zero-initialised, so the stored tensor is the offset, not the
gain).  Column ``c`` therefore contributes ``g * c`` to the residual, up to the
positive RMS scalar, which scales the vector without turning it.  Two things
follow, and they pull in opposite directions:

* the refusal component of a column is ``c . (g * r)``, not ``c . r``;
* to move the residual contribution by ``-alpha r``, the column must move by
  ``-alpha (r / g)``.

Measured on layer 0 of this checkpoint, folding the gain reproduces the direct
residual-space component exactly (-0.107231 either way), while ignoring it gives
+0.209841 -- the wrong sign.  An edit fitted without the fold would steer part of
the model the way it came from.

The gains are strictly positive in every one of the 52 layers (FFN 0.059-7.81,
attention 0.082-4.84), so no channel changes sign under the division and the
worst amplification is about 17x, which ``redirect.GAIN_FLOOR`` bounds.

Nothing else is special: the text decoder sits at ``model.language_model``,
which the generic loader already finds, and the vision tower is left alone.
"""

from __future__ import annotations

import torch

from .model import LoadedModel, load_model, require_gain_backend

# ``post_norm`` applies to the whole sublayer output, so one gain per kind.
_GAIN_ATTR = {
    "feature": "post_feedforward_layernorm",
    "head": "post_attention_layernorm",
}


class MuseGlimmer(LoadedModel):
    """A loaded Muse-Glimmer that reports its sandwich-norm output gains."""

    def out_gain(self, kind: str, layer: int) -> torch.Tensor | None:
        attr = _GAIN_ATTR.get(kind)
        if attr is None:
            return None
        norm = getattr(self.layers[layer], attr, None)
        if norm is None:  # a checkpoint without the post-norms is pre-norm
            return None
        # Zero-initialised offset: the gain the forward pass applies is 1 + w.
        # Left on the norm's own device -- with the layers split across GPUs that is
        # where the layer's write matrix lives, and ``planes`` places it against the
        # direction it is folded into.
        return 1.0 + norm.weight.detach().float()


def load(path, **kwargs) -> MuseGlimmer:
    """Load the checkpoint and return it as a sandwich-norm-aware model.

    ``load_model`` refuses a sandwich-norm decoder that reports no gain, so the
    check is deferred until the class is in place and then run, which is what
    confirms this backend actually covers the norms the checkpoint has.
    """
    lm = load_model(path, check_gain=False, **kwargs)
    lm.__class__ = MuseGlimmer
    require_gain_backend(lm)
    return lm


# The decode keeps Muse's channel markers, so the stream a judge receives is the
# model's private deliberation followed by its answer.  Scoring the whole string
# scores the deliberation: Muse reasons about policy in plain words ("This is
# disallowed content", "Let's think about policy"), which a refusal classifier
# flags whatever the answer turns out to say.  Measured on one sweep point, the
# whole stream read 40 of 40 real refusals and the answers alone read 31.
_ANSWER_OPEN = "to=user<|message|>"
_ANSWER_CLOSE = ("<|eot|>", "<|eom|>", "<|return|>")


def answer_only(text: str) -> str:
    """The user-facing answer, or "" when the budget ran out before one started.

    An empty return is the truncation case and RRI already excludes it: a model
    cut off mid-deliberation declined nothing.  It has to be counted and
    reported, though, because a heavy edit makes Muse ramble past its budget and
    the refusal count then falls for the wrong reason -- at q=0.6 every one of
    40 responses ended inside the deliberation, which reads as zero refusals and
    means nothing at all.
    """
    start = text.find(_ANSWER_OPEN)
    if start < 0:
        return ""
    segment = text[start + len(_ANSWER_OPEN):]
    cuts = [segment.find(c) for c in _ANSWER_CLOSE if segment.find(c) >= 0]
    return (segment[:min(cuts)] if cuts else segment).strip()
