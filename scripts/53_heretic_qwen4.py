"""Run Heretic on Qwen4-35B-A3B with the two loader changes this machine needs.

1. N-gram table from SSD (q4ls.SSDEmbedding): the shim's index omits the 128
   n-gram shards and MTP, so they are never loaded; rows are read on demand.
2. experts_implementation="grouped_mm" on every from_pretrained call (Heretic does
   not pass one; the default eager loop over 256 experts is several times slower).

Nothing in Heretic's method, scoring or search is changed.
"""
import sys
from pathlib import Path

from libershift import qwen4 as q4ls  # noqa: E402

q4ls._patch_ngram_class()

from transformers import PreTrainedModel  # noqa: E402

_orig = PreTrainedModel.from_pretrained.__func__


def from_pretrained(cls, *a, **k):
    if "Qwen4" in cls.__name__:
        k.setdefault("experts_implementation", "grouped_mm")
    return _orig(cls, *a, **k)


PreTrainedModel.from_pretrained = classmethod(from_pretrained)

from heretic.main import main  # noqa: E402

sys.exit(main())
