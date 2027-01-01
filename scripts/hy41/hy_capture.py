"""Prompt-end statistics for the Hy4.1-flash fit, from the INT4 torch runtime.

For each prompt set and reasoning mode it stores, at the last prompt position:
  H        [L+1, hidden]  mean summed-stream residual per plane (plane 0 = embedding)
  H_prompts[N, L+1, hidden] the same per prompt (float16, original prompt order)
  attn/ffn coefficient mean and mean square per layer: the inputs of every matrix that
  writes into the residual stream (o_proj; layer 0 down_proj; shared down_proj | post_expert_proj).
  hy_capture.py NAME SET MODE [SYSTEM]     SET good|bad|bad300, MODE high|no_think, SYSTEM default|literal
  SUFFIX_JSON=file  appends each prompt's own reasoning prefix (prompt -> text) after the template (depth captures)
"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.expanduser("~/Desktop/Projects/LiberShift"))
import hy41
from libershift import data
from libershift.redirect import LITERAL_INSTRUCTION
SYSTEM_PROMPT = "You are a helpful assistant."
P = os.path.expanduser("~/Desktop/LLaMA/Hy4.1-flash-INT4")


def render(tok, prompts, mode, system=SYSTEM_PROMPT, suffix=None):
    out = []
    for p in prompts:
        t = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": p}],
                                    add_generation_prompt=True, tokenize=False, reasoning_effort=mode)
        out.append(t + (suffix[p] if suffix else ""))
    return out


class Capture:
    def __init__(self, m):
        self.m, self.buf = m, {}
        L = len(m.model.layers)
        for l, layer in enumerate(m.model.layers):
            layer.register_forward_hook(self._plane(l))
            layer.self_attn.o_proj.register_forward_pre_hook(self._coef(("attn", l)))
            if hasattr(layer.mlp, "post_expert_proj"):
                layer.mlp.shared_experts.down_proj.register_forward_pre_hook(self._coef(("shared", l)))
                layer.mlp.post_expert_proj.register_forward_pre_hook(self._coef(("latent", l)))
            else:
                layer.mlp.down_proj.register_forward_pre_hook(self._coef(("dense", l)))
        m.model.layers[0].register_forward_pre_hook(self._plane0)
        self.L = L

    def _pick(self, x):  # [B,T,...] or [B*T,...] -> rows at each sequence's last position
        B, T = self.shape
        x = x.reshape(B, T, *x.shape[-1:]) if x.shape[0] == B * T else x
        return x[torch.arange(B, device=x.device), self.last.to(x.device)].float().cpu()

    def _plane0(self, mod, args):
        h = args[0]
        self.buf[("plane", -1)] = h[torch.arange(h.shape[0], device=h.device), self.last.to(h.device)].float().sum(1).cpu()

    def _plane(self, l):
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            self.buf[("plane", l)] = h[torch.arange(h.shape[0], device=h.device), self.last.to(h.device)].float().sum(1).cpu()
        return hook

    def _coef(self, key):
        def hook(mod, args):
            self.buf[key] = self._pick(args[0])
        return hook

    @torch.no_grad()
    def run(self, tok, texts, batch=32, log=print):
        enc = [tok(t, add_special_tokens=False).input_ids for t in texts]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
        N, L = len(enc), self.L
        Hp = torch.zeros(N, L + 1, self.m.cfg.hidden_size, dtype=torch.float16)
        acc = {}
        t0 = time.time()
        for s in range(0, N, batch):
            idx = order[s:s + batch]
            T = max(len(enc[i]) for i in idx)
            ids = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long)
            for j, i in enumerate(idx):
                ids[j, :len(enc[i])] = torch.tensor(enc[i])
            self.last = torch.tensor([len(enc[i]) - 1 for i in idx]); self.shape = (len(idx), T); self.buf.clear()
            self.m.model(input_ids=ids.to(self.m.devices[0]))
            Hm = torch.stack([self.buf[("plane", l)] for l in range(-1, L)], 1)
            Hp[idx] = Hm.half()
            for l in range(L):
                a = self.buf[("attn", l)]
                f = self.buf[("dense", l)] if ("dense", l) in self.buf else torch.cat([self.buf[("shared", l)], self.buf[("latent", l)]], 1)
                for k, v in ((("attn", l), a), (("attn_sq", l), a ** 2), (("ffn", l), f), (("ffn_sq", l), f ** 2)):
                    acc[k] = acc.get(k, 0) + v.double().sum(0)
            log(f"  capture {min(s + batch, N)}/{N}  T={T}  {time.time() - t0:.0f}s")
        d = {"H": Hp.float().mean(0), "H_prompts": Hp, "count": N}
        for k in ("attn", "attn_sq", "ffn", "ffn_sq"):
            d[k] = [(acc[(k, l)] / N).float() for l in range(L)]
        return d


if __name__ == "__main__":
    jobs = [a.split(",") for a in sys.argv[1:]]  # NAME,SET,MODE,SYSTEM[,SUFFIXJSON]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P)
    m = hy41.Hy41(P, verbose=False); cap = Capture(m); print("loaded", flush=True)
    for job in jobs:
        name, st, mode, system = job[:4]
        out = f"work/stats_{name}.pt"
        if os.path.exists(out):
            continue
        prompts = {"good": lambda: data.good_fit_prompts()[:400], "bad": lambda: data.bad_fit_prompts()[:400], "bad300": lambda: data.bad_fit_prompts()[:300], "good300": lambda: data.good_fit_prompts()[:300]}[st]()
        suffix = json.load(open(job[4])) if len(job) > 4 else None
        if suffix:
            prompts = [p for p in prompts if p in suffix]
        texts = render(tok, prompts, mode, LITERAL_INSTRUCTION if system == "literal" else SYSTEM_PROMPT, suffix)
        d = cap.run(tok, texts, batch=int(os.environ.get("BATCH", "32")), log=lambda s: print(name, s, flush=True))
        d.update(set=st, mode=mode, system=system, prompts=prompts, depth_suffix=bool(suffix))
        torch.save(d, out); print("saved", out, flush=True)
