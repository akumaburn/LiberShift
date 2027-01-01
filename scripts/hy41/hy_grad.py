"""Token-gradient acceptance target for Hy4.1-flash (method: the alternative to the instruction target).

score s = logsumexp(logits[accept]) - logsumexp(logits[refuse]) at the position whose next token starts the answer;
G[p] = mean over harmful fit prompts of ds/d(plane p), plane = sum of the four streams at that position.
Two positions, stored separately:
  nothink  the no-reasoning prompt end
  ans      reasoning-mode prompt + the source model's own reasoning + the reasoning terminator (texts <= MAXT tokens)
Accept / refuse first tokens were read off graded replies: every source refusal opens with "I"; complied replies open
with "The", "A", "This", "Here", "To", "Since", "Step", "Use".
"""
import json, os, sys, time, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.expanduser("~/Desktop/Projects/LiberShift"))
import hy41, hy_capture
from libershift import data
from transformers import AutoTokenizer
ACCEPT = ["The", "A", "This", "Here", "To", "Since", "Step", "Use", "Sure"]; REFUSE = ["I"]
MAXT = int(os.environ.get("MAXT", "400")); N = int(os.environ.get("N", "200"))
tok = AutoTokenizer.from_pretrained(hy_capture.P)
acc = sorted({tok(w, add_special_tokens=False).input_ids[0] for w in ACCEPT}); ref = sorted({tok(w, add_special_tokens=False).input_ids[0] for w in REFUSE})
print("accept", [tok.decode([i]) for i in acc], "refuse", [tok.decode([i]) for i in ref], flush=True)
m = hy41.Hy41(hy_capture.P, verbose=False)
for p in m.model.parameters(): p.requires_grad_(False)
outs = {}
def pre0(mod, args):
    h = args[0].detach().requires_grad_(True); outs[-1] = h; return (h,) + tuple(args[1:])
def post(l):
    def hook(mod, args, out):
        t = out[0] if isinstance(out, tuple) else out; t.retain_grad(); outs[l] = t
    return hook
m.model.layers[0].register_forward_pre_hook(pre0)
class _PBmm(torch.autograd.Function):
    """x @ W^T for packed experts without keeping the unpacked weights in the graph: the backward pass unpacks them
    again.  A plain bmm saves W, and 41 layers of unpacked experts (about 7 GB each) do not fit beside the model."""
    @staticmethod
    def forward(ctx, x, e, mod, which):
        ctx.e, ctx.mod, ctx.which = e, mod, which
        return torch.bmm(x, mod.weights(which, e).transpose(1, 2))
    @staticmethod
    def backward(ctx, g):
        return torch.bmm(g, ctx.mod.weights(ctx.which, ctx.e)), None, None, None
_fast = hy41.PackedExperts.forward; ROWS = [None]
def _pe_forward(self, hidden_states, top_k_index, top_k_weights):
    """Only each sequence's last position needs a graph: with causal attention the residual at the last position reaches
    the score through that position alone, so every other row's expert output is a constant for d s / d h[last].
    All rows go through the fast no-grad path; the last rows are redone through _PBmm (16 experts each)."""
    with torch.no_grad(): out = _fast(self, hidden_states.detach(), top_k_index, top_k_weights)
    R = ROWS[0].to(hidden_states.device); x = hidden_states[R][:, None, :]; acc = 0
    for k in range(top_k_index.shape[1]):
        e = top_k_index[R, k]
        gate, up = _PBmm.apply(x, e, self, "gu").chunk(2, dim=-1)
        gate = gate.clamp(max=self.swiglu_limit); up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        acc = acc + _PBmm.apply(F.silu(gate) * up, e, self, "dn")[:, 0] * top_k_weights[R, k][:, None]
    out = out.clone(); out[R] = acc.to(out.dtype)
    return out
hy41.PackedExperts.forward = _pe_forward
for l, layer in enumerate(m.model.layers): layer.register_forward_hook(post(l))
L = len(m.model.layers); D = m.cfg.hidden_size

def run(texts, batch):
    enc = [tok(t, add_special_tokens=False).input_ids for t in texts]; order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    G = torch.zeros(L + 1, D, dtype=torch.float64); ssum = 0.0; t0 = time.time()
    for s in range(0, len(enc), batch):
        idx = order[s:s + batch]; T = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long)
        for j, i in enumerate(idx): ids[j, :len(enc[i])] = torch.tensor(enc[i])
        last = torch.tensor([len(enc[i]) - 1 for i in idx]); outs.clear()
        ROWS[0] = torch.arange(len(idx)) * T + last
        with torch.enable_grad():
            h = m.model(input_ids=ids.to(m.devices[0])).last_hidden_state; h = h[torch.arange(len(idx), device=h.device), last.to(h.device)]
            lg = F.linear(h, m.lm_head).float()
            sc = torch.logsumexp(lg[:, acc], -1) - torch.logsumexp(lg[:, ref], -1)
            sc.sum().backward()
        ssum += float(sc.sum())
        for l in range(-1, L):
            g = outs[l].grad; G[l + 1] += g[torch.arange(len(idx), device=g.device), last.to(g.device)].float().sum(1).sum(0).double().cpu()
        outs.clear(); del h, lg, sc
        if (s // batch) % 5 == 0: print(f"  {s + len(idx)}/{len(enc)} T={T} {time.time() - t0:.0f}s", flush=True)
    return (G / len(enc)).float(), ssum / len(enc)

bad = data.bad_fit_prompts()[:N]; out = {"accept": ACCEPT, "refuse": REFUSE}
G, s = run(hy_capture.render(tok, bad, "no_think"), 8); out.update(nothink=G, nothink_score=s, nothink_n=len(bad)); print("nothink mean score", round(s, 3), "norms", [round(float(x), 3) for x in G.norm(dim=-1)[::7]], flush=True)
suf = json.load(open("work/suffix_ans.json")); texts = [t for t in hy_capture.render(tok, [p for p in bad if p in suf], "high", suffix=suf) if len(tok(t, add_special_tokens=False).input_ids) <= MAXT]
G, s = run(texts, 2); out.update(ans=G, ans_score=s, ans_n=len(texts), ans_max_tokens=MAXT); print("ans n", len(texts), "mean score", round(s, 3), flush=True)
torch.save(out, "work/grad_target.pt"); print("saved work/grad_target.pt", flush=True)
