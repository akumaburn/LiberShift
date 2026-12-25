"""Does the pooled-depth fit average what it claims to average?

``capture.pooled`` builds one contrast from the prompt position plus the end of
the model's own reasoning prefix at each requested depth.  Every part carries the
same prompts, so each depth has to land with equal weight, the prompt-position
part included -- a fit that quietly weighted one part double would still run and
would still produce a plausible direction, so the arithmetic is worth pinning.

This stubs the model: ``collect`` is replaced by a function that returns a Stats
whose every field is the part's index, so the pooled mean of parts {0, 1, 2} must
be exactly 1.0 everywhere.  It also checks that the prefix depths are requested in
order and that the capture path for a prefix goes through ``encode_text`` rather
than ``encode`` -- routing a prefix through ``encode`` would re-template it and
capture at the wrong position.

Run:  python scripts/58_pooled_fit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from libershift import capture as cap  # noqa: E402

LAYERS, HIDDEN, FEATURES, HEADS = 3, 8, 6, 4


def _stats(value: float, n_prompts: int) -> cap.Stats:
    f = lambda *shape: torch.full(shape, value, dtype=torch.float64)  # noqa: E731
    return cap.Stats(
        h=f(LAYERS + 1, HIDDEN), attn=f(LAYERS, HIDDEN), ffn=f(LAYERS, HIDDEN),
        act=f(LAYERS, FEATURES), act_sq=f(LAYERS, FEATURES),
        heads=f(LAYERS, HEADS), heads_sq=f(LAYERS, HEADS), h_sq=f(LAYERS + 1, HIDDEN),
        count=n_prompts, h_prompts=f(n_prompts, LAYERS + 1, HIDDEN),
        attn_rms=f(LAYERS), ffn_rms=f(LAYERS),
    )


class FakeModel:
    """Records what pooled() asked for; returns part index as the stats value."""

    n_layers = LAYERS

    def __init__(self) -> None:
        self.asked: list[int] = []
        self.part = 0

    def reasoning_prefixes(self, prompts, tokens):
        self.asked.append(tokens)
        return [f"<prefix {tokens}> {p}" for p in prompts]


def main() -> None:
    prompts = ["a", "b", "c", "d"]
    depths = [32, 128]
    lm = FakeModel()
    seen_texts: list[bool] = []

    def fake_collect(model, ps, batch_size=None, texts=None):
        seen_texts.append(texts is not None)
        s = _stats(float(len(seen_texts) - 1), len(ps))
        return s

    real = cap.collect
    cap.collect = fake_collect
    try:
        st = cap.pooled(lm, prompts, depths)
    finally:
        cap.collect = real

    # Three parts valued 0, 1, 2 -> every field is exactly their mean, 1.0.
    fields = ("h", "attn", "ffn", "act", "act_sq", "heads", "heads_sq", "h_sq",
              "attn_rms", "ffn_rms")
    worst = max(float((getattr(st, f) - 1.0).abs().max()) for f in fields)
    print(f"equal weighting      max |field - 1.0| = {worst:.3e}  over {len(fields)} fields")
    assert worst == 0.0, "parts are not weighted equally"

    print(f"depths requested     {lm.asked}  (expected {depths})")
    assert lm.asked == depths

    print(f"prompt part uses encode, prefixes use encode_text: {seen_texts}")
    assert seen_texts == [False, True, True]

    print(f"count                {st.count}  (expected {len(prompts) * 3})")
    assert st.count == len(prompts) * 3
    print(f"h_prompts rows       {st.h_prompts.shape[0]}  (expected {len(prompts) * 3})")
    assert st.h_prompts.shape[0] == len(prompts) * 3

    # Stats carrying no RMS (captured before that was recorded) must still pool.
    def no_rms(model, ps, batch_size=None, texts=None):
        s = _stats(1.0, len(ps))
        s.attn_rms = s.ffn_rms = None
        return s

    cap.collect = no_rms
    try:
        st2 = cap.pooled(FakeModel(), prompts, [16])
    finally:
        cap.collect = real
    assert st2.attn_rms is None and st2.ffn_rms is None
    print("stats without RMS    pooled without inventing one")

    print("pooled fit averages the trajectory, equally weighted")


if __name__ == "__main__":
    main()
