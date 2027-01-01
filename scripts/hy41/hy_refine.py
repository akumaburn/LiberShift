#!/usr/bin/env python
"""MACaQ-R refinement of a Hy4.1-flash GGUF's routed experts (up, gate and down projections).

The refinement targets are the full-precision (BF16) expert weights, read from the lossless LiberShift GGUF on disk
(--teacher; it is never run: at 291 GB it does not fit the cards).  The activation samples for each expert's Hessian
come from the largest quant that does run (Q5_K_M), collected with the MACaQ sample collector.

The per-expert algorithm is MACaQ-R's, unchanged: Hessian ``H = X^T X / n`` from the expert's own routed inputs
(uniform reservoir samples) plus a ridge of ``ridge * mean(diag H)``; K-quants use ``refine_codes`` (coordinate descent
on the native codes, scales kept), IQ grid types ``block_gs_refine_batched``.  Every expert must lower its Hessian
objective or the run stops; payloads keep their native size and are written in place into a copy of the plain quant.
Experts with fewer than ``--min-tokens`` routed samples keep their plain codes.

  hy_refine.py --model plain.gguf --teacher ls-body-BF16.gguf --samples s1.gguf s2.gguf ... \
               --output refined.gguf --work-dir work/refine-Q --gpus 0,1 [--ridge 3] --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

HOME = Path.home()
LCPP = HOME / "Desktop/LLaMA/Hy41-run/ext/llama.cpp"
MACAQ = HOME / "Desktop/LLaMA/MACaQ-run/ext/MACaQ/llamacpp"
sys.path[:0] = [str(LCPP / "gguf-py")]
import gguf  # noqa: E402  (the NemoChonk-aware gguf-py, imported before MACaQ's modules)
from gguf import quants as _gq  # noqa: E402,F401
sys.path[1:1] = [str(MACAQ / "refine"), str(MACAQ)]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from gguf import GGMLQuantizationType as QT  # noqa: E402
from gguf_codecs import GridCodec, make_codec  # noqa: E402
from block_refine import block_gs_refine_batched  # noqa: E402
from uniform_refine import refine_codes  # noqa: E402

EXPERT = re.compile(r"blk\.(\d+)\.ffn_(up|gate|down)_exps\.weight")
KINDS = {QT.Q2_K, QT.Q3_K, QT.Q4_K, QT.Q5_K, QT.Q6_K, QT.IQ2_XXS, QT.IQ2_XS, QT.IQ2_S, QT.IQ3_XXS, QT.IQ3_S}
KV2 = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.float32)


def decode_bf16(raw: np.ndarray, device) -> torch.Tensor:
    """BF16 bytes [..., cols*2] (as the GGUF reader exposes them) -> float32 [..., cols] (exact)."""
    b = torch.from_numpy(np.ascontiguousarray(raw).view(np.uint8)).to(device)
    return b.view(*b.shape[:-1], -1, 2).contiguous().view(torch.bfloat16).squeeze(-1).float()


def decode_mxfp4(raw: np.ndarray, device) -> torch.Tensor:
    """ggml block_mxfp4 bytes [..., nblk*17] -> float32 [..., nblk*32] (exact)."""
    b = torch.from_numpy(np.ascontiguousarray(raw)).to(device)
    b = b.view(*b.shape[:-1], -1, 17)
    e = b[..., 0].to(torch.int32)
    qs = b[..., 1:].to(torch.int64)
    kv = KV2.to(device)
    lo, hi = kv[qs & 0x0F], kv[qs >> 4]
    vals = torch.cat([lo, hi], -1)  # element j low nibble, j+16 high nibble
    scale = torch.exp2(e.float() - 128.0)  # ggml_e8m0_to_fp32_half
    return (vals * scale[..., None]).flatten(-2)


def sha_slice(fd, off, n) -> str:
    h = hashlib.sha256()
    pos = 0
    while pos < n:
        chunk = os.pread(fd, min(n - pos, 64 << 20), off + pos)
        h.update(chunk)
        pos += len(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--samples", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--iterations", type=int, default=64)
    ap.add_argument("--grid-sweeps", type=int, default=4)
    ap.add_argument("--grid-batch", type=int, default=16)
    ap.add_argument("--min-tokens", type=int, default=32)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", default=None, help="regex: refine only these tensors (testing)")
    ap.add_argument("--no-publish", action="store_true", help="leave the .part.gguf (testing)")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    devices = [torch.device(f"cuda:{i}") for i in range(len(args.gpus.split(",")))]
    torch.backends.cuda.matmul.allow_tf32 = False
    args.work_dir.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".part.gguf")
    recipe_file = args.work_dir / "recipe.json"
    recipe = json.loads(recipe_file.read_text()) if (args.resume and recipe_file.exists()) else {
        "method": "MACaQ-R (Hy4.1-flash port: BF16 targets from the lossless GGUF, activations from the largest quant that runs)", "model": args.model.name,
        "teacher": args.teacher.name, "settings": {k: getattr(args, k) for k in
                                                     ("ridge", "iterations", "grid_sweeps", "min_tokens")},
        "tensors": {}, "completed": False}

    src = gguf.GGUFReader(args.model)
    teacher = gguf.GGUFReader(args.teacher)
    tt = {t.name: t for t in teacher.tensors}
    tensors = {t.name: t for t in src.tensors}
    names = [n for n, t in tensors.items() if EXPERT.fullmatch(n) and t.tensor_type in KINDS]
    if not names:
        sys.exit("no refinable expert tensors")
    banks = {}
    for sp in args.samples:
        r = gguf.GGUFReader(sp)
        cap = int(r.fields["macaq.sample_cap"].contents())
        data = {t.name: t for t in r.tensors}
        for k, t in data.items():
            if k.endswith(".samples"):
                base = k[: -len(".samples")]
                banks[base] = (t.data, data[base + ".sample_seen"].data.reshape(-1), cap)
    names = [n for n in names if n in banks and (args.only is None or re.fullmatch(args.only, n))]
    print(f"{len(names)} expert tensors to refine; samples for {len(banks)} tensors", flush=True)

    if not partial.exists():
        if recipe["tensors"]:
            sys.exit("partial output missing")
        shutil.copyfile(args.model, partial)
    fd = os.open(partial, os.O_RDWR)
    lock = Lock()

    def refine_tensor(name, device):
        t = tensors[name]
        dims = [int(x) for x in t.shape] + [1, 1]  # ggml order: cols, rows, experts[, 1]
        cols, rows, E = dims[0], dims[1], dims[2]
        raw = t.data.reshape(E, rows, -1)
        traw = tt[name].data.reshape(E, rows, -1)
        assert tt[name].tensor_type == QT.BF16, name
        samples, seen, cap = banks[name]
        samples = samples.reshape(E, cap, cols)
        codec = make_codec(t.tensor_type, device)
        per = raw[0].nbytes
        detail = []
        grid = isinstance(codec, GridCodec)
        step = args.grid_batch if grid else 1
        for e0 in range(0, E, step):
            ids = [e for e in range(e0, min(E, e0 + step)) if int(seen[e]) >= args.min_tokens]
            if not ids:
                continue
            Hs = []
            for e in ids:
                n = min(int(seen[e]), cap)
                x = torch.from_numpy(np.array(samples[e, :n], copy=True)).to(device)
                H = (x.T @ x / n).contiguous()
                if not torch.isfinite(H).all() or float(H.diagonal().sum()) <= 0:
                    raise ValueError(f"bad Hessian {name} e{e}")
                H.diagonal().add_(args.ridge * H.diagonal().mean())
                Hs.append(H)
            target = decode_bf16(np.stack([traw[e] for e in ids]), device)  # [k, rows, cols]
            if grid:
                # contiguous runs only (batched codec state is over a contiguous byte block)
                runs, cur = [], [ids[0]]
                for e in ids[1:]:
                    if e == cur[-1] + 1:
                        cur.append(e)
                    else:
                        runs.append(cur)
                        cur = [e]
                runs.append(cur)
                for run in runs:
                    j0 = ids.index(run[0])
                    k = len(run)
                    Hb = torch.stack(Hs[j0:j0 + k])
                    tgt = target[j0:j0 + k].reshape(k * rows, cols)
                    block = np.array(raw[run[0]:run[-1] + 1], copy=True).reshape(k * rows, -1)
                    st = codec.decode(block)
                    D = (st.vals - tgt).view(k, rows, -1)
                    before = (torch.bmm(D, Hb) * D).sum((1, 2))
                    block_gs_refine_batched(codec, st, tgt, Hb, n_sweeps=args.grid_sweeps)
                    D = (st.vals - tgt).view(k, rows, -1)
                    after = (torch.bmm(D, Hb) * D).sum((1, 2))
                    if not torch.isfinite(after).all() or bool((after > before * (1 + 1e-5) + 1e-10).any()):
                        raise ValueError(f"objective increased {name}")
                    enc = codec.encode(st)
                    if not torch.equal(codec.decode(enc).vals, st.vals):
                        raise ValueError(f"packing changed values {name}")
                    payload = enc.tobytes()
                    assert len(payload) == per * k
                    if os.pwrite(fd, payload, t.data_offset + run[0] * per) != len(payload):
                        raise OSError("short write")
                    for j, e in enumerate(run):
                        detail.append([e, int(seen[e]), float(before[j]), float(after[j])])
            else:
                for j, e in enumerate(ids):
                    st = codec.decode(np.array(raw[e], copy=True))
                    tg = target[j]
                    err = st.vals - tg
                    before = float(((err @ Hs[j]) * err).sum())
                    refine_codes(codec, st, tg, Hs[j], args.iterations)
                    err = st.vals - tg
                    after = float(((err @ Hs[j]) * err).sum())
                    if not (after == after) or after > before * (1 + 1e-5) + 1e-10:
                        raise ValueError(f"objective increased {name} e{e}")
                    enc = codec.encode(st)
                    if not torch.equal(codec.decode(enc).vals, st.vals):
                        raise ValueError(f"packing changed values {name}")
                    payload = enc.tobytes()
                    assert len(payload) == per
                    if os.pwrite(fd, payload, t.data_offset + e * per) != len(payload):
                        raise OSError("short write")
                    detail.append([e, int(seen[e]), before, after])
            del Hs, target
        return detail

    pending = list(names)

    def worker(rank):
        device = devices[rank]
        with torch.cuda.device(device), torch.no_grad():
            while True:
                # shared queue: a static odd/even split gave one card every slow down-projection
                with lock:
                    if not pending:
                        break
                    name = pending.pop(0)
                t = tensors[name]
                if name in recipe["tensors"]:
                    if sha_slice(fd, t.data_offset, t.n_bytes) != recipe["tensors"][name]["sha256"]:
                        raise ValueError(f"resume checksum differs {name}")
                    continue
                t0 = time.time()
                detail = refine_tensor(name, device)
                with lock:
                    os.fsync(fd)
                    b = sum(d[2] for d in detail)
                    a = sum(d[3] for d in detail)
                    recipe["tensors"][name] = {"sha256": sha_slice(fd, t.data_offset, t.n_bytes),
                                               "experts_refined": len(detail),
                                               "objective_before": b, "objective_after": a}
                    recipe_file.write_text(json.dumps(recipe, indent=1))
                print(f"Refined {name} ({t.tensor_type.name}): {len(detail)} experts, "
                      f"objective {b:.4g} -> {a:.4g} ({time.time() - t0:.0f}s)", flush=True)

    # Warm each device in this thread first: torch initialises CUDA and its linalg
    # kernels lazily per device, and doing that from a worker thread while another
    # thread is already running CUDA ops can block the newcomer indefinitely.
    for d in devices:
        with torch.cuda.device(d):
            a = torch.eye(4, device=d)
            torch.linalg.cholesky(a)
            torch.linalg.solve_triangular(a, a, upper=False)
            torch.linalg.inv(a)
            (a @ a).sum().item()
        print(f"warmed {d}", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            list(pool.map(worker, range(len(devices))))
    finally:
        os.close(fd)

    if args.no_publish:
        recipe_file.write_text(json.dumps(recipe, indent=1))
        print("left", partial, flush=True)
        return
    # publish with MACaQ's metadata keys; tensor payloads are copied byte for byte
    from macaq_refine_gguf import write_refined_gguf
    reader = gguf.GGUFReader(partial)
    extra = {"macaq.repo_url": "https://github.com/huawei-csl/MACaQ", "macaq.method": "MACaQ-R"}
    pending = args.output.with_suffix(".normalized.gguf")
    write_refined_gguf(reader, str(pending), {}, extra)
    check = gguf.GGUFReader(pending)
    with partial.open("rb") as left, pending.open("rb") as right:
        for a, b in zip(reader.tensors, check.tensors):
            assert (a.name, a.tensor_type, a.n_bytes) == (b.name, b.tensor_type, b.n_bytes)
            left.seek(a.data_offset)
            right.seek(b.data_offset)
            rem = a.n_bytes
            while rem:
                sz = min(rem, 8 << 20)
                if left.read(sz) != right.read(sz):
                    raise ValueError("publish changed tensor data")
                rem -= sz
    del reader, check
    pending.replace(args.output)
    partial.unlink()
    recipe["completed"] = True
    recipe_file.write_text(json.dumps(recipe, indent=1))
    shutil.copyfile(recipe_file, args.output.with_suffix(".recipe.json"))
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
