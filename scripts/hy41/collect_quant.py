"""Collect the measurements of the quantized Hy4.1-flash builds into one labelled summary for the LiberShift repo.
  collect_quant.py OUTDIR      (run from the run folder; every entry names the file it was read from)"""
import json, os, re, sys
out = sys.argv[1]; J = lambda p: json.load(open(p))
def kl(path):
    t = open(path, errors="ignore").read(); g = lambda pat: float(re.findall(pat + r"\s*:\s+([0-9.]+)", t)[-1])
    return {"source_file": path, "kl_mean": g(r"Mean    KLD"), "kl_median": g(r"Median  KLD"), "same_top1_pct": g(r"Same top p"), "ppl": g(r"Mean PPL\(Q\)")}
def hri(path):
    d = J(path); return {"source_file": path, "eval": d["eval"], "blunt": d.get("blunt")}
Q = ["Q5_K_M", "Q4_K_M", "Q3_K_M", "IQ3_XXS", "Q2_K", "IQ2_M"]; gg = {}
for q in Q:
    b = J(f"results/bench/R-{q}.json")
    gg[q] = {"size_gb": round(os.path.getsize(f"release/gguf/R-{q}.gguf") / 1e9, 1), "kl_before_refinement": kl(f"release/kl3/d_{q}.log"), "kl_after_refinement": kl(f"release/kl3/R_{q}.log"),
             "hri_think": hri(f"results/hri/g-R-{q}-rb3072_think.json"), "bench": {"source_file": f"results/bench/R-{q}.json", "server": b["server"], "runs": b["runs"], "vram_mib_per_card": b["vram_mib_per_card"], "vram_note": b["vram_note"]}}
gg["Q4_K_M"]["hri_nothink"] = hri("results/hri/g-R-Q4_K_M-rb3072_nothink.json")
bt = open("results/basalt/kl_NVFP4_report.txt").read(); f = lambda pat: float(re.search(pat, bt).group(1))
w = {k: dict(J(f"results/w4_verify/{k}.json"), source_file=f"results/w4_verify/{k}.json") for k in ("source", "vendor-experts-edited", "gptq-experts-edited")}
for k in w: w[k] = {a: (os.path.basename(b) if a == "path" else b) for a, b in w[k].items() if not isinstance(b, (list, dict))}
json.dump({"what": "Quantized builds of the selected Hy4.1-flash edit (sparse removal, top 10%, gamma 1.5, instruction target). GGUF: small every-token tensors at q8_0, importance matrix, "
                   "routed experts refined with MACaQ-R. KL: llama-perplexity, WikiText-2 test, 80 x 512 tokens, natural log, against a Q6_K build of the same edited weights. "
                   "HRI: 100 eval + 30 blunt prompts, chat endpoint, greedy, 4,096 new tokens, strict LLM judge; llama.cpp with --reasoning-budget 3072, Basalt with its default reasoning cap.",
           "gguf_macaq_r": gg,
           "basalt_nvfp4": {"hri_think": hri("results/hri/b-NVFP4_think.json"), "serve": J("results/basalt/serve_nvfp4.json"),
                            "kl_vs_q6k_gguf_reference": {"source_file": "results/basalt/kl_NVFP4_report.txt", "tool": "Basalt ppl_gate, decode path, 80 chunks", "kl_mean": f(r"KLD mean ([0-9.]+)"), "kl_median": f(r"median ([0-9.]+)"),
                                                         "same_top1_pct": f(r"same top-1 ([0-9.]+)%"), "ppl": f(r"PPL ([0-9.]+) \+/-"), "ppl_reference_same_rows": f(r"base PPL\s+([0-9.]+)")}},
           "int4_vllm_layout": {"verify_torch_runtime": w, "expert_error_layer20_held_out": dict(J("results/w4_compare_L20.json"), source_file="results/w4_compare_L20.json"),
                                "smoothquant_alpha_sweep_layer20": dict(J("results/sq_compare_L20.json"), source_file="results/sq_compare_L20.json"),
                                "note": "refusal_starts is a keyword screen on the first 20 tokens with reasoning off, not an HRI; vLLM itself was not run (it requires Hopper or Blackwell for this architecture)."}},
          open(os.path.join(out, "quantized_builds.json"), "w"), indent=1)
print("wrote", os.path.join(out, "quantized_builds.json"))
