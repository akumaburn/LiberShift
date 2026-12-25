"""Does a redirect survive the patch round trip, with and without an output gain?

The patch stores the edit as operators -- a direction, a target and one index and
scale per atom -- and replays it on a pristine checkpoint.  A sandwich-norm
decoder broke the single assumption that format made: that one direction pair
per layer covers every write matrix in it.  Attention and the FFN have separate
post-norms, so their planes differ inside one layer, and the component is
measured along a third vector.

This checks both representations on a synthetic stack small enough to compare
exactly:

* a pre-norm model must produce a patch with the previous layout (no per-kind
  arrays at all) and replay bit-for-bit;
* a sandwich-norm model must replay bit-for-bit through the per-kind arrays.

Run:  python scripts/57_sandwich_patch.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from libershift.edit import Atom  # noqa: E402
from libershift.model import LoadedModel  # noqa: E402
from libershift.patch import write_redirect_patch  # noqa: E402
from libershift.patch import _apply_redirect_ops  # noqa: E402
from libershift.redirect import apply_redirect  # noqa: E402

HIDDEN, FEATURES, HEADS, HEAD_DIM, LAYERS = 16, 24, 4, 4, 3


class Attn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.o_proj = nn.Linear(HEADS * HEAD_DIM, HIDDEN, bias=False)


class Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.down_proj = nn.Linear(FEATURES, HIDDEN, bias=False)


class Layer(nn.Module):
    def __init__(self, sandwich: bool) -> None:
        super().__init__()
        self.self_attn = Attn()
        self.mlp = Mlp()
        if sandwich:
            # Zero-initialised offsets, as the real checkpoints store them.
            self.post_attention_layernorm = nn.LayerNorm(HIDDEN)
            self.post_feedforward_layernorm = nn.LayerNorm(HIDDEN)
            with torch.no_grad():
                self.post_attention_layernorm.weight.uniform_(-0.8, 1.5)
                self.post_feedforward_layernorm.weight.uniform_(-0.8, 1.5)


class Stack(LoadedModel):
    """Only the parts the redirect and the patch replay actually touch."""

    def __init__(self, sandwich: bool) -> None:
        self.layers = nn.ModuleList([Layer(sandwich) for _ in range(LAYERS)])
        self.device = torch.device("cpu")
        self.attention_atoms = "heads"
        self._sandwich = sandwich

    @property
    def n_layers(self) -> int:
        return LAYERS

    @property
    def hidden_size(self) -> int:
        return HIDDEN

    @property
    def n_heads(self) -> int:
        return HEADS

    @property
    def head_dim(self) -> int:
        return HEAD_DIM

    def attn_out(self, layer: int) -> nn.Linear:
        return self.layers[layer].self_attn.o_proj

    def ffn_down(self, layer: int) -> nn.Linear:
        return self.layers[layer].mlp.down_proj

    def out_gain(self, kind: str, layer: int) -> torch.Tensor | None:
        if not self._sandwich:
            return None
        attr = ("post_feedforward_layernorm" if kind == "feature"
                else "post_attention_layernorm")
        return 1.0 + getattr(self.layers[layer], attr).weight.detach().float()


def weights(lm: Stack) -> list[torch.Tensor]:
    return [m.weight.detach().clone()
            for layer in range(LAYERS)
            for m in (lm.ffn_down(layer), lm.attn_out(layer))]


def run(sandwich: bool) -> None:
    label = "sandwich-norm" if sandwich else "pre-norm"
    torch.manual_seed(7)
    lm = Stack(sandwich)
    pristine = weights(lm)

    r = torch.nn.functional.normalize(torch.randn(LAYERS + 1, HIDDEN), dim=-1)
    a = torch.nn.functional.normalize(torch.randn(LAYERS + 1, HIDDEN), dim=-1)
    atoms = [Atom(layer=l, kind="feature", index=i, load=0.0, cost=1.0, t_stat=3.0)
             for l in range(LAYERS) for i in range(0, FEATURES, 3)]
    atoms += [Atom(layer=l, kind="head", index=h, load=0.0, cost=1.0, t_stat=3.0)
              for l in range(LAYERS) for h in (0, 2)]

    ops: dict = {}
    apply_redirect(lm, atoms, r, a, gamma=0.7, ops=ops)
    edited = weights(lm)
    moved = max(float((e - p).abs().max()) for e, p in zip(edited, pristine))
    assert moved > 1e-6, f"{label}: the edit changed nothing"

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "patch.json"
        write_redirect_patch(out, ops, meta={"test": label})
        npz = np.load(out.with_suffix(".npz"))
        per_kind = [k for k in npz.files
                    if k.startswith(("feature_direction", "head_direction",
                                     "feature_target", "head_target",
                                     "feature_measure", "head_measure"))]
        if sandwich:
            assert per_kind, "sandwich-norm patch stored no per-kind planes"
        else:
            assert not per_kind, f"pre-norm patch gained per-kind arrays: {per_kind}"

        # Replay onto the pristine weights and compare with the live edit.
        for w, p in zip(
            (m for layer in range(LAYERS)
             for m in (lm.ffn_down(layer), lm.attn_out(layer))), pristine):
            w.weight.data.copy_(p)
        import json
        _apply_redirect_ops(lm, json.loads(out.read_text()), npz)

    worst = max(float((x - y).abs().max()) for x, y in zip(weights(lm), edited))
    print(f"{label:14s}  per-kind arrays: {len(per_kind):2d}  "
          f"edit moved {moved:.4f}  replay differs by {worst:.2e}")
    assert worst < 1e-5, f"{label}: replay does not reproduce the edit"


if __name__ == "__main__":
    run(sandwich=False)
    run(sandwich=True)
    print("both representations replay exactly")
