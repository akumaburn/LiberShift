"""Residual capture under the additive residual contract.

For every decoder block ``l`` the residual stream obeys

    h[l+1] = h[l] + attn_write[l] + ffn_write[l]

This module records exactly those three quantities at the final prompt
position, plus the two vectors whose sparse combination produces the writes:

* ``heads`` -- the input to ``o_proj``, i.e. the concatenation of per-head
  context vectors ``o_h``.  ``attn_write = W_O @ heads``.
* ``act`` -- the input to ``down_proj``, i.e. the per-feature activation
  coefficients ``c_f``.  ``ffn_write = D @ act``, and column ``f`` of ``D`` is
  the vector feature ``f`` writes into the residual stream.

The captures are hooks, so they work for any HF decoder with this block shape
and do not depend on the attention kernel (sdpa/eager/flash) in use.
"""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor

from .model import LoadedModel


class LayerCapture:
    """One prompt batch's worth of captures, last position only.

    ``residual`` holds the pre-norm residual plane entering each block plus the
    reconstructed plane after the final block (``L + 1`` planes).  The
    reconstruction is used because transformers 5.x returns the final plane
    *after* the model's closing norm, so it is not in the same space as the
    planes below it; ``residual[l+1] = residual[l] + attn[l] + ffn[l]`` would not
    hold for the returned value.  Reconstructing keeps every plane additive.
    """

    def __init__(self, residual: list[Tensor], attn: list[Tensor], ffn: list[Tensor],
                 heads: list[Tensor], act: list[Tensor]) -> None:
        self.residual = residual
        self.attn = attn
        self.ffn = ffn
        self.heads = heads
        self.act = act


class Tracer:
    def __init__(self, lm: LoadedModel) -> None:
        self.lm = lm
        self._buf: dict[tuple[str, int], Tensor] = {}
        self._handles = []
        for i, layer in enumerate(lm.layers):
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                attn = layer.linear_attn
            out_proj = getattr(attn, "o_proj", None)
            if out_proj is None:
                out_proj = attn.out_proj
            mlp = layer.mlp
            self._handles.append(attn.register_forward_hook(partial(self._out, "attn", i)))
            self._handles.append(mlp.register_forward_hook(partial(self._out, "ffn", i)))
            self._handles.append(
                out_proj.register_forward_pre_hook(partial(self._in, "heads", i))
            )
            self._handles.append(
                mlp.down_proj.register_forward_pre_hook(partial(self._in, "act", i))
            )

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _out(self, name: str, index: int, _module, _args, output) -> None:
        self._buf[(name, index)] = output[0] if isinstance(output, tuple) else output

    def _in(self, name: str, index: int, _module, args) -> None:
        self._buf[(name, index)] = args[0]

    def capture(self, prompts: list[str], texts: list[str] | None = None) -> LayerCapture:
        """``texts``: already-templated strings to capture at the end of, in place of
        the prompts -- a reasoning prefix, for a model that re-decides mid-reasoning."""
        enc = self.lm.encode(prompts) if texts is None else self.lm.encode_text(texts)
        self._buf.clear()
        with torch.no_grad():
            # Only `hidden_states` is read below, so ask for the narrowest logits the
            # model will give.  Left at the default a forward builds [batch, seq,
            # vocab] and this method throws it away -- on a 30B model with a softcap
            # chain that is several allocations of gigabytes each, and it OOMs a card
            # that fits the capture itself comfortably.  Older signatures lack the
            # argument; they pay the full cost, as they always did.
            try:
                out = self.lm.model(**enc, output_hidden_states=True, use_cache=False,
                                    logits_to_keep=1)
            except TypeError:
                out = self.lm.model(**enc, output_hidden_states=True, use_cache=False)
        hidden = out.hidden_states
        n = self.lm.n_layers
        last = lambda t: t[:, -1, :].float()
        residual = [last(hidden[l]) for l in range(n)]
        attn = [last(self._buf[("attn", l)]) for l in range(n)]
        ffn = [last(self._buf[("ffn", l)]) for l in range(n)]
        # The final plane is reconstructed from the last block's own output, which is
        # the one place a capture crosses layers.  With the layers split over several
        # GPUs those three tensors need not share a device, so align them: the adds
        # above and below this line are all within one layer and do not.
        dev = residual[-1].device
        residual.append(residual[-1] + attn[-1].to(dev) + ffn[-1].to(dev))
        cap = LayerCapture(
            residual=residual,
            attn=attn,
            ffn=ffn,
            heads=[last(self._buf[("heads", l)]) for l in range(n)],
            act=[last(self._buf[("act", l)]) for l in range(n)],
        )
        self._buf.clear()
        return cap


class Accumulator:
    """Sums per-layer captures over prompts; means and variances come out."""

    def __init__(self, n_layers: int, hidden: int, features: int, o_dim: int) -> None:
        self.n_layers = n_layers
        self.count = 0
        z = lambda *shape: torch.zeros(*shape, dtype=torch.float64)
        self.sum_h = z(n_layers + 1, hidden)
        self.sum_h_sq = z(n_layers + 1, hidden)
        self.sum_attn = z(n_layers, hidden)
        self.sum_ffn = z(n_layers, hidden)
        self.sum_act = z(n_layers, features)
        self.sum_act_sq = z(n_layers, features)
        self.sum_heads = z(n_layers, o_dim)
        self.sum_heads_sq = z(n_layers, o_dim)
        # Mean RMS of each sublayer's raw output.  A sandwich-norm decoder
        # divides that output by its RMS before the residual add, so this is the
        # per-layer scale between a write matrix's basis and the residual.
        self.sum_attn_rms = z(n_layers)
        self.sum_ffn_rms = z(n_layers)
        self.h_prompts: list[torch.Tensor] = []

    def add(self, cap: LayerCapture) -> None:
        b = cap.residual[0].shape[0]
        self.count += b
        self.h_prompts.append(torch.stack([p.cpu() for p in cap.residual], dim=1))
        for plane in range(self.n_layers + 1):
            self.sum_h[plane] += cap.residual[plane].double().sum(0).cpu()
            self.sum_h_sq[plane] += (cap.residual[plane].double() ** 2).sum(0).cpu()
        for l in range(self.n_layers):
            self.sum_attn[l] += cap.attn[l].double().sum(0).cpu()
            self.sum_ffn[l] += cap.ffn[l].double().sum(0).cpu()
            self.sum_act[l] += cap.act[l].double().sum(0).cpu()
            self.sum_act_sq[l] += (cap.act[l].double() ** 2).sum(0).cpu()
            self.sum_heads[l] += cap.heads[l].double().sum(0).cpu()
            self.sum_heads_sq[l] += (cap.heads[l].double() ** 2).sum(0).cpu()
            self.sum_attn_rms[l] += float(
                cap.attn[l].double().pow(2).mean(-1).sqrt().sum().cpu())
            self.sum_ffn_rms[l] += float(
                cap.ffn[l].double().pow(2).mean(-1).sqrt().sum().cpu())

    def mean(self) -> "Stats":
        n = float(self.count)
        return Stats(
            h=self.sum_h / n,
            attn=self.sum_attn / n,
            ffn=self.sum_ffn / n,
            act=self.sum_act / n,
            act_sq=self.sum_act_sq / n,
            heads=self.sum_heads / n,
            heads_sq=self.sum_heads_sq / n,
            h_sq=self.sum_h_sq / n,
            count=self.count,
            h_prompts=torch.cat(self.h_prompts, dim=0),
            attn_rms=self.sum_attn_rms / n,
            ffn_rms=self.sum_ffn_rms / n,
        )


class Stats:
    """Per-layer first and second moments, float64, on the CPU."""

    def __init__(self, h: Tensor, attn: Tensor, ffn: Tensor, act: Tensor,
                 act_sq: Tensor, heads: Tensor, heads_sq: Tensor, h_sq: Tensor,
                 count: int, h_prompts: Tensor,
                 attn_rms: Tensor | None = None,
                 ffn_rms: Tensor | None = None) -> None:
        self.h = h
        self.attn = attn
        self.ffn = ffn
        self.act = act
        self.act_sq = act_sq
        self.heads = heads
        self.heads_sq = heads_sq
        self.h_sq = h_sq
        self.count = count
        # [prompts, planes, hidden] -- only used for diagnostics (separation).
        self.h_prompts = h_prompts
        # Per-layer mean RMS of the raw sublayer outputs; ``None`` on stats
        # captured before this was recorded.
        self.attn_rms = attn_rms
        self.ffn_rms = ffn_rms

    def act_var(self) -> Tensor:
        return (self.act_sq - self.act**2).clamp_min(0.0)

    def heads_var(self) -> Tensor:
        return (self.heads_sq - self.heads**2).clamp_min(0.0)

    def save(self, path) -> None:
        torch.save(
            {
                "h": self.h,
                "attn": self.attn,
                "ffn": self.ffn,
                "act": self.act,
                "act_sq": self.act_sq,
                "heads": self.heads,
                "heads_sq": self.heads_sq,
                "h_sq": self.h_sq,
                "count": self.count,
                "h_prompts": self.h_prompts,
            },
            path,
        )

    @classmethod
    def load(cls, path) -> "Stats":
        d = torch.load(path, weights_only=True)
        return cls(**d)


def pooled(lm: LoadedModel, prompts: list[str], depths: list[int],
           batch_size: int | None = None) -> Stats:
    """One contrast pooled over the prompt position AND each reasoning depth.

    Use this, not ``collect``, on a model that reasons before it answers.  A model
    like that re-decides refusal inside its reasoning, hundreds of tokens after the
    prompt ends and conditioned on text it wrote itself, so a direction fitted at the
    last prompt token describes the state *entering* that stretch rather than the
    states the decision is made in.  Fitting at one mid-reasoning depth instead is not
    the fix either -- that just moves the same blind spot.  Averaging the contrast over
    the prompt position and several depths covers the trajectory, and that is what
    separates a working reasoning-mode edit from one that plateaus:

      NemoChonk-Nano-95B, q=0.975 gamma=1.0, real refusals per 100 prompts
        prompt position only ................. 13
        pooled over {prompt, 32, 128} ........  6-8
      Swift-Qwen4-35B, single mid-reasoning depth instead of the prompt position
        18-22 of 40, at seven times the KL of the prompt-position edit (3-7 of 40),
        against 0-1 of 40 for the pooled fit  (all scored on answers, not streams)

    Every part carries the same prompts, so a plain mean weights each depth equally.
    """
    # One batch size across every depth is what makes this OOM on a deep fit: a
    # depth-768 part carries 768 more tokens per row than the prompt-position part,
    # so the activations are several times larger for the same batch.  Hold the
    # token count per batch roughly constant instead, measuring the prompts rather
    # than assuming a length.  Muse died at 850 MiB on {256, 512, 768} with a fixed
    # batch; the deepest part here runs at about a fifth of the shallowest's batch.
    if batch_size is None:
        batch_size = lm.capture_batch_size
    base = max(1, int(sum(len(lm.tokenizer(p)["input_ids"]) for p in prompts[:32])
                      / max(1, len(prompts[:32]))))
    budget = batch_size * base

    def at_depth(k: int) -> int:
        return max(1, min(batch_size, budget // (base + k)))

    parts = [collect(lm, prompts, batch_size)]
    for k in depths:
        parts.append(collect(lm, prompts, at_depth(k),
                             texts=lm.reasoning_prefixes(prompts, k)))
    n = len(parts)
    merged = {f: sum(getattr(p, f) for p in parts) / n
              for f in ("h", "attn", "ffn", "act", "act_sq", "heads", "heads_sq", "h_sq")}
    for f in ("attn_rms", "ffn_rms"):
        if getattr(parts[0], f, None) is not None:
            merged[f] = sum(getattr(p, f) for p in parts) / n
    merged["count"] = sum(p.count for p in parts)
    merged["h_prompts"] = torch.cat([p.h_prompts for p in parts], dim=0)
    return Stats(**merged)


def collect(lm: LoadedModel, prompts: list[str], batch_size: int | None = None,
            texts: list[str] | None = None) -> Stats:
    if batch_size is None:
        batch_size = lm.capture_batch_size
    tracer = Tracer(lm)
    down = lm.ffn_down(0).weight
    feature_dim = down.shape[1]
    o_dim = lm.attn_out(0).weight.shape[1]
    acc = Accumulator(lm.n_layers, lm.hidden_size, feature_dim, o_dim)
    try:
        for i in range(0, len(prompts), batch_size):
            acc.add(tracer.capture(prompts[i : i + batch_size],
                                   None if texts is None else texts[i : i + batch_size]))
    finally:
        tracer.close()
    assert acc.count > 0
    return acc.mean()
