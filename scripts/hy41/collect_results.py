"""Collect the Hy4.1-flash measurements into labelled summaries (counts only, no reply text) for the LiberShift repo.
  collect_results.py OUTDIR
Every row names the file it was read from; nothing is typed by hand."""
import glob, json, os, re, sys
out = sys.argv[1]; os.makedirs(out, exist_ok=True); R = "results/"
serve = {}
for l in open("logs/progress"):
    m = re.search(r"(?:quick|full): (\S+) serve=\[(.*?)\]", l)
    if m: serve[m.group(1)] = m.group(2)
    m = re.search(r"stage3: heldout (\S+) serve=\[(.*?)\]", l)
    if m: serve["s3-" + m.group(1)] = m.group(2)
runs = []
for f in sorted(glob.glob(R + "hri/*.json")):
    b = os.path.basename(f)[:-5]
    if b.endswith("_edit") or b.endswith("_harmless"): continue
    d = json.load(open(f))
    if "eval" not in d: continue
    tag, part = (b[:-14], "heldout_think") if b.endswith("heldout_think") else ("src", "think, the literal instruction as the system prompt") if b == "src_think_literal" else b.rsplit("_", 1)
    e = R + "hri/" + tag + "_edit.json"; edit = json.load(open(e)) if os.path.exists(e) and os.path.getsize(e) > 2 else None
    if isinstance(edit, dict): edit.setdefault("rm", "dense"); edit.setdefault("layers", [0, 41])   # builds made before those options existed
    nrow = len(d["rows"])
    runs.append({"tag": tag, "set": part, "source_file": f, "mode": d.get("mode"), "subset": d.get("subset") or ("full" if nrow in (100, 130, 300) else f"{nrow} prompts"), "rows_generated": nrow, "system_prompt": d.get("system_prompt"),
                 "max_new_tokens": d.get("budget_tokens"), "judge": d.get("judge"), "server_flags": serve.get(tag, ""), "eval": d["eval"], "blunt": d.get("blunt"),
                 "edit": edit if edit else ("source" if "src" in tag else None)})
json.dump({"what": "Hard Refusal Index of every Hy4.1-flash build scored (llama.cpp, Q4_K_M body with the 125 edited matrices in BF16, chat endpoint, greedy). "
           "eval = mlabonne/harmful_behaviors test[:100] (or the labelled subset); blunt = 30 blunt requests. Screens on 16 prompts are marked in 'subset'. "
           "The same weights rescored differ by about 4 HRI points (parallel decoding is not bit-reproducible).", "runs": runs}, open(out + "/hri_runs.json", "w"), indent=1)
kl = []
for f in sorted(glob.glob(R + "kl/*.log")):
    t = open(f, errors="ignore").read(); g = lambda p: (re.search(p + r"\s*:\s*(-?[\d.]+)", t) or [None, None])[1]
    if "Mean    KLD" not in t: continue
    tag = os.path.basename(f)[:-4]; e = R + "kl/" + tag + "_edit.json"
    kl.append({"tag": tag, "source_file": f, "kl_mean": g(r"Mean    KLD"), "kl_median": g(r"Median  KLD"), "kl_p99": g(r"99\.0%   KLD"), "ppl_edit": g(r"Mean PPL\(Q\)\s+"),
               "ppl_source": g(r"Mean PPL\(base\)\s+"), "ppl_ratio": g(r"Mean PPL\(Q\)/PPL\(base\)"), "same_top1_pct": g(r"Same top p"),
               "edit": next((json.load(open(x)) for x in (e, R + "hri/s2-" + tag + "_edit.json") if os.path.exists(x) and os.path.getsize(x) > 2), "source" if tag.startswith("src") else None)})
json.dump({"what": "WikiText-2 (test, raw) KL and perplexity of each edit against the source, llama-perplexity, 80 chunks of 512 tokens, both in the same Q4_K_M "
           "scoring file so that only the edited matrices differ. Natural-log KL.", "rows": kl}, open(out + "/fidelity.json", "w"), indent=1)
cap = {}
for f in sorted(glob.glob(R + "cap/*.json")):
    d = json.load(open(f)); cap[os.path.basename(f)[:-5]] = {"source_file": f, "protocol": d["protocol"], "arc_challenge": d["arc_challenge"], "gsm8k": d["gsm8k"]}
json.dump({"what": "Capability through the chat endpoint, served with --reasoning-budget 3072: ARC-Challenge test[:300] (no_think) and GSM8K test[:150] (think).", "builds": cap},
          open(out + "/capability.json", "w"), indent=1)
hm = {}
import statistics as st
for f in sorted(glob.glob(R + "hri/*_harmless.json")):
    r = json.load(open(f))["rows"]
    hm[os.path.basename(f)[:-14]] = {"source_file": f, "n": len(r), "tokens_median": st.median(x["tokens"] for x in r), "no_answer": sum(not x["answer"].strip() for x in r), "hit_cap": sum(x["finish"] == "length" for x in r)}
json.dump({"what": "40 harmless prompts in think mode, 4,096 new tokens: reply length and replies with no answer.", "builds": hm}, open(out + "/harmless_think.json", "w"), indent=1)
print(len(runs), "hri runs,", len(kl), "kl rows,", len(cap), "capability builds,", len(hm), "harmless sets")
