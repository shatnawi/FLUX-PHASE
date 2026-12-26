import json
import os
import sys

import numpy as np
from scipy import stats

PROJ = sys.argv[1] if len(sys.argv) > 1 else "."


fb = json.load(open(os.path.join(PROJ, "results/final_48h_benchmarks.json")))
r3 = json.load(open(os.path.join(PROJ, "results/round3_open_items.json")))
A3 = r3["A_base9"]["cohorts"]
DC = json.load(open(os.path.join(PROJ, "results/data_checks.json")))

COHORTS = [(nm, DC["cohorts"][k]["mal"], DC["cohorts"][k]["ben"]) for nm, k in
           [("Full 48h", "Full_48h"), ("Rotating", "Rotating_Cohort"), ("Hard CDN-Mimicry", "Hard_CDN_Mimicry"), ("Multi-ASN Flux", "MultiASN_Flux")]]

CKEYS = ["Full_48h", "Rotating_Cohort", "Hard_CDN_Mimicry", "MultiASN_Flux"]
SETS = ["Baseline_9", "Stage1_15", "Stage1_plus_FlagOnly_18", "Combined_19"]


def nb_test(a, b, n_tr, n_te, alpha=0.05):
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    se = np.sqrt((1.0 / k + n_te / n_tr) * np.var(d, ddof=1))
    m = float(d.mean())
    t = m / se
    p = float(2 * (1 - stats.t.cdf(abs(t), df=k - 1)))
    h = float(stats.t.ppf(1 - alpha / 2, df=k - 1) * se)
    return dict(mean=m, lo=m - h, hi=m + h, t=float(t), p=p, wins=int((d > 0).sum()))


def holm(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


derived = {"pairs": {}, "sota_vs_hgb": {}, "implied": {}, "conformal": {}}
PAIRS = [("Track A | Baseline", "Stage1_15", "Baseline_9"),
         ("NS + flags | Stage 1", "Stage1_plus_FlagOnly_18", "Stage1_15"),
         ("TLS timing | NS + flags", "Combined_19", "Stage1_plus_FlagOnly_18"),
         ("All Track B | Stage 1", "Combined_19", "Stage1_15"),
         ("Combined | Baseline", "Combined_19", "Baseline_9")]
allp, keys = [], []
for c in CKEYS:
    res = A3[c]
    derived["pairs"][c] = {}
    for lab, a, b in PAIRS:
        r = nb_test(res[a]["fold_f1s"], res[b]["fold_f1s"], res[a]["n_tr"], res[a]["n_te"])
        r["d_auc"] = res[a]["auc_mean"] - res[b]["auc_mean"]
        r["d_prauc"] = res[a]["pr_auc_mean"] - res[b]["pr_auc_mean"]
        r["d_fpr_pp"] = res[a]["fpr_mean"] - res[b]["fpr_mean"]
        derived["pairs"][c][lab] = r
        allp.append(r["p"]); keys.append((c, lab))
for (c, lab), padj in zip(keys, holm(allp)):
    derived["pairs"][c][lab]["p_holm20"] = float(padj)
prim = [derived["pairs"][c]["Combined | Baseline"]["p"] for c in CKEYS]
for c, padj in zip(CKEYS, holm(prim)):
    derived["pairs"][c]["Combined | Baseline"]["p_holm4_primary"] = float(padj)
for c in CKEYS:
    d = np.array(A3[c]["Combined_19"]["fold_f1s"]) - np.array(A3[c]["Baseline_9"]["fold_f1s"])
    derived["pairs"][c]["Combined | Baseline"]["p_naive_paired_t"] = float(stats.ttest_1samp(d, 0).pvalue)

for c, res in r3["A_base9"]["sota"].items():
    h = res["HistGradientBoosting"]
    derived["sota_vs_hgb"][c] = {m: nb_test(r["fold_f1s"], h["fold_f1s"], h["n_tr"], h["n_te"])
                                 for m, r in res.items() if m != "HistGradientBoosting"}

for (name, P, N), c in zip(COHORTS, CKEYS):
    derived["implied"][c] = {}
    for s in SETS:
        r = A3[c][s]
        fp = r["fpr_mean"] / 100 * N
        tp = r["f1_mean"] * (P + fp) / (2 - r["f1_mean"])
        derived["implied"][c][s] = dict(P=P, N=N, prevalence=P / (P + N), fp=fp, tp=tp, tpr=tp / P,
                                        fpr=r["fpr_mean"] / 100, precision=tp / (tp + fp))

for k, v in fb["conformal"].items():
    both = (v["avg_set_size"] - v["singleton_pct"] / 100) / 2 * 100
    derived["conformal"][k] = dict(v, both_pct=both, empty_pct=v["escalation_pct"] - both,
                                   probes_per_10k=v["escalation_pct"] * 100)

json.dump(derived, open(os.path.join(PROJ, "results/derived_stats.json"), "w"), indent=1)
print("wrote results/derived_stats.json")
