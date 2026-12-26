"""Layer taps against `output_hidden_states`, for the acceptance gradient.

`acceptance_gradient` used to differentiate `out.hidden_states`.  Two things are
wrong with that, and this script pins both.

1. Under `device_map="auto"` the collected hidden states are not all on the
   autograd path.  On Muse-Glimmer-1.5-30B, 52 layers split 24/28 over two
   GPUs, 28 of them come back unused -- the split, not the architecture.  A
   layer's own output, captured where it was produced, is always on the path.

2. The last plane was the wrong tensor even when it worked.  `hidden_states[-1]`
   is the final hidden state after the model's output norm, but the target for
   block l is the residual block l writes into, which is its pre-norm output.
   Every other plane is the same tensor either way.

A tiny randomly-initialised model is enough: this is about which tensor is
differentiated, not about any trained value.
"""
import sys
from pathlib import Path

import torch
from transformers import AutoConfig
from transformers.models.muse_glimmer import modeling_muse_glimmer as M

SRC = Path("/home/aeslampanah/Desktop/LLaMA/Muse-Glimmer-1.5-30B")
N_LAYERS = 8


def tiny():
    cfg = AutoConfig.from_pretrained(SRC)
    t = cfg.text_config
    t.num_hidden_layers = N_LAYERS
    t.layer_types = (["sliding_attention"] * 3 + ["full_attention"]) * (N_LAYERS // 4)
    t.layer_rope_theta = list(t.layer_rope_theta[:N_LAYERS])
    t.hidden_size, t.intermediate_size = 64, 128
    t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 16
    t.vocab_size, t.pad_token_id = 256, 0
    torch.manual_seed(0)
    return M.MuseGlimmerTextModel(t).to(torch.float64).eval()


def grads(m, head, ids, tap):
    outs: dict[int, torch.Tensor] = {}
    hooks = ([l.register_forward_hook(
                  lambda mo, a, o, i=i: outs.__setitem__(i, o[0] if isinstance(o, tuple) else o))
              for i, l in enumerate(m.layers)] if tap else [])
    out = m(input_ids=ids, output_hidden_states=not tap, use_cache=False)
    for h in hooks:
        h.remove()
    score = head(out.last_hidden_state[:, -1, :]).sum()   # stands in for the acceptance score
    xs = [outs[i] for i in range(N_LAYERS)] if tap else list(out.hidden_states[1:])
    return torch.autograd.grad(score.sum(), xs, allow_unused=True, materialize_grads=True)


def main():
    m = tiny()
    head = torch.nn.Linear(64, 256, bias=False).to(torch.float64)
    ids = torch.randint(1, 200, (2, 6))
    tapped, collected = grads(m, head, ids, True), grads(m, head, ids, False)

    d = [float((collected[i][:, -1, :] - tapped[i][:, -1, :]).abs().max())
         for i in range(N_LAYERS)]
    ok = True
    for i, x in enumerate(d[:-1]):
        if x > 1e-12:
            print(f"  FAIL  plane {i + 1} differs by {x:.3e}; taps must match on every "
                  f"plane but the last")
            ok = False
    print(f"  PASS  planes 1-{N_LAYERS - 1} identical, taps against hidden states"
          if ok else "")
    if d[-1] < 1e-9:
        print(f"  FAIL  the final plane is identical ({d[-1]:.3e}); the output norm should "
              f"put the collected tensor one step past the residual the block writes")
        ok = False
    else:
        print(f"  PASS  the final plane differs by {d[-1]:.3e}: post-norm, not the residual")

    # And the reason the generic path was changed at all.
    outs: dict[int, torch.Tensor] = {}
    hooks = [l.register_forward_hook(
                 lambda mo, a, o, i=i: outs.__setitem__(i, o[0] if isinstance(o, tuple) else o))
             for i, l in enumerate(m.layers)]
    out = m(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    g = torch.autograd.grad(head(out.last_hidden_state[:, -1, :]).sum(),
                            [outs[i] for i in range(N_LAYERS)], allow_unused=True)
    missing = [i for i, x in enumerate(g) if x is None]
    if missing:
        print(f"  FAIL  taps left planes {missing} off the graph on a single device")
        ok = False
    else:
        print(f"  PASS  all {N_LAYERS} taps are on the graph")

    print("\nall checks passed" if ok else "\nFAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
