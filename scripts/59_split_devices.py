"""Does the edit survive a model whose layers are split across GPUs?

A checkpoint too large to leave room for its own KV cache on one card is loaded with
``device_map="auto"``, which puts the first layers on one GPU and the rest on
another.  Three places then stop being able to assume a single device:

* the capture reconstructs the final residual plane from the last block's own
  output, the one place it crosses layers;
* the redirect placed its direction and target on ``lm.device`` and then multiplied
  them against a weight that may live elsewhere;
* the sandwich-norm gain is read off a norm that sits with its own layer.

This builds a stack whose layers alternate between two devices and checks that a
redirect runs and produces the same weights as the same redirect on a single-device
copy.  With only one GPU present it alternates between ``cuda:0`` and the CPU, which
exercises the same code; with none it reports that and exits, rather than passing
vacuously.

Run:  python scripts/59_split_devices.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from libershift.edit import Atom  # noqa: E402
from libershift.model import LoadedModel  # noqa: E402
from libershift.redirect import apply_redirect  # noqa: E402

HIDDEN, FEATURES, HEADS, HEAD_DIM, LAYERS = 16, 24, 4, 4, 4


class Attn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.o_proj = nn.Linear(HEADS * HEAD_DIM, HIDDEN, bias=False)


class Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.down_proj = nn.Linear(FEATURES, HIDDEN, bias=False)


class Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = Attn()
        self.mlp = Mlp()
        self.post_attention_layernorm = nn.LayerNorm(HIDDEN)
        self.post_feedforward_layernorm = nn.LayerNorm(HIDDEN)


class Stack(LoadedModel):
    """Only the parts the redirect touches."""

    def __init__(self, devices: list[torch.device]) -> None:
        self.layers = nn.ModuleList(Layer() for _ in range(LAYERS))
        for i, layer in enumerate(self.layers):
            layer.to(devices[i % len(devices)])
        self.device = devices[0]
        self.attention_atoms = "heads"
        # n_layers, hidden_size and head_dim are properties on LoadedModel; a plain
        # namespace standing in for the decoder config is all they need.
        self.text_config = SimpleNamespace(hidden_size=HIDDEN, head_dim=HEAD_DIM,
                                           num_attention_heads=HEADS)

    def ffn_down(self, layer: int) -> nn.Linear:
        return self.layers[layer].mlp.down_proj

    def attn_out(self, layer: int) -> nn.Linear:
        return self.layers[layer].self_attn.o_proj

    def out_gain(self, kind: str, layer: int) -> torch.Tensor | None:
        attr = {"feature": "post_feedforward_layernorm",
                "head": "post_attention_layernorm"}.get(kind)
        if attr is None:
            return None
        return 1.0 + getattr(self.layers[layer], attr).weight.detach().float()


def run(devices: list[torch.device]) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    lm = Stack(devices)
    atoms = [Atom(l, k, i, 1.0, 1.0, 9.0)
             for l in range(LAYERS) for k, n in (("feature", FEATURES), ("head", HEADS))
             for i in range(0, n, 3)]
    r = torch.randn(LAYERS + 1, HIDDEN)
    a = torch.randn(LAYERS + 1, HIDDEN)
    r = r / r.norm(dim=-1, keepdim=True)
    a = a / a.norm(dim=-1, keepdim=True)
    devs = {str(lm.ffn_down(l).weight.device) for l in range(LAYERS)}
    assert len(devs) == len(set(str(d) for d in devices)), f"stack not split: {devs}"
    apply_redirect(lm, atoms, r, a, gamma=0.75)
    return {f"{l}.{k}": (lm.ffn_down(l) if k == "feature" else lm.attn_out(l))
            .weight.detach().float().cpu()
            for l in range(LAYERS) for k in ("feature", "head")}


def main() -> None:
    if not torch.cuda.is_available():
        print("no CUDA device: nothing to split across, skipping")
        return
    n = torch.cuda.device_count()
    split = ([torch.device("cuda:0"), torch.device("cuda:1")] if n >= 2
             else [torch.device("cuda:0"), torch.device("cpu")])
    print(f"{n} CUDA device(s); split across {[str(d) for d in split]}")

    one = run([torch.device("cuda:0")])
    many = run(split)
    worst, where = 0.0, ""
    for k in one:
        d = float((one[k] - many[k]).abs().max())
        if d > worst:
            worst, where = d, k
    print(f"max |single-device - split| = {worst:.3e}  (at {where})")
    assert worst == 0.0, "the split edit does not match the single-device edit"
    print("the redirect is placed per module and the result is identical")


if __name__ == "__main__":
    main()
