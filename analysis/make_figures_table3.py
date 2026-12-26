import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

PROJ = sys.argv[1] if len(sys.argv) > 1 else "."
J = lambda n: json.load(open(os.path.join(PROJ, "results", n)))
HZ, OOT, F, O = J("horizon_eval.json"), J("oot_final.json"), J("matched_final.json"), J("matched_order.json")
TO, M, LX = J("matched_transfer_order.json"), J("matched_mechanism.json"), J("matched_lexical.json")
PB, R3 = J("prior_baselines_results.json"), J("round3_open_items.json")
FIG, TAB = os.path.join(PROJ, "figures"), os.path.join(PROJ, "tables")

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ORANGE, AQUA, DARKBLUE, LIGHTBLUE = "#f47230", "#00b894", "#1b64be", "#84b9f3"
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7.5, "axes.labelsize": 7.5,
    "axes.titlesize": 7.8, "axes.titleweight": "bold", "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID,
    "grid.linewidth": 0.5, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.titlepad": 4,
})
W2 = 7.16
SETS = [("FLUX_PHASE_19", "FLUX-PHASE (19)", DARKBLUE, "o", "-"),
        ("Baseline_9", "Baseline features (9)", LIGHTBLUE, "D", "-"),
        ("PASSVM_HistGB_6", "PASSVM-style (6)", ORANGE, "s", "-"),
        ("Holz_HistGB_3", "Holz-inspired (3)", INK2, "^", (0, (3, 1.5)))]
HT = [1, 2, 3, 6, 12, 24, 48]


def time_axis(ax):
    ax.axvline(6, color=AXIS, lw=0.7, ls=(0, (2, 2)), zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(HT, [str(t) for t in HT])
    ax.minorticks_off()
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("Hours observed")


def curves(ax, get_mu, get_sd):
    for key, lab, col, mk, ls in SETS:
        mu = np.array([get_mu(t, key) for t in HT])
        if key == "FLUX_PHASE_19":
            sd = np.array([get_sd(t, key) for t in HT])
            ax.fill_between(HT, mu - sd, mu + sd, color=col, alpha=0.13, lw=0, zorder=1)
        ax.plot(HT, mu, color=col, lw=1.5, ls=ls, marker=mk, ms=3.6, markeredgecolor="white", markeredgewidth=0.5,
                label=lab, zorder=3 if key == "FLUX_PHASE_19" else 2)


fig, axs = plt.subplots(1, 4, figsize=(W2, 2.25), gridspec_kw=dict(wspace=0.44))
ax = axs[0]
C1 = HZ["cohorts"]["Rotating_Cohort"]["by_T"]
curves(ax, lambda t, k: C1[str(t)][k]["f1_mean"], lambda t, k: C1[str(t)][k]["f1_sd"])
time_axis(ax)
ax.set_ylim(0.62, 0.90)
ax.set_ylabel("F1 (first collection)")
ax.set_title("(a) First, Rotating", loc="left", fontsize=7.2)

ax = axs[1]
C2 = OOT["within_run2"]["by_T"]
curves(ax, lambda t, k: C2[str(t)]["Full"]["sets"][k]["auc_mean"], lambda t, k: C2[str(t)]["Full"]["sets"][k]["auc_sd"])
time_axis(ax)
ax.set_ylim(0.70, 0.94)
ax.set_ylabel("ROC-AUC")
ax.set_title("(b) Second collection", loc="left", fontsize=7.2)

ax = axs[2]
C3 = F["M3"]["by_T"]
curves(ax, lambda t, k: C3[str(t)][k]["auc_mean"], lambda t, k: C3[str(t)][k]["auc_sd"])
I = O["I_snapshot_unordered_ordered"]
tu = [t for t in HT if t > 1]
ax.plot(tu, [I[str(t)]["summary"]["unordered_fp19_mean"] for t in tu], ls="none", marker="o", ms=4.2,
        markerfacecolor="white", markeredgecolor=DARKBLUE, markeredgewidth=0.9, zorder=4,
        label="FLUX-PHASE, answers shuffled")
time_axis(ax)
ax.set_ylim(0.54, 0.84)
ax.set_ylabel("ROC-AUC")
ax.set_title("(c) Matched collection", loc="left", fontsize=7.2)

ax = axs[3]
for c, col, mk, lab in [("Rotating_Cohort", DARKBLUE, "o", "Rotating"), ("Full_48h", AQUA, "s", "Full")]:
    v = HZ["conformal"][c]
    ax.plot(HT, [v[str(t)]["singleton_pct"] for t in HT], color=col, lw=1.5, marker=mk, ms=3.6,
            markeredgecolor="white", markeredgewidth=0.5, label=lab)
time_axis(ax)
ax.set_ylim(60, 90)
ax.set_ylabel(r"Decided by Stage 1, $\alpha$ = 0.05 (%)")
ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2)
ax.set_title("(d) Gate, first collection", loc="left", fontsize=7.2)

h, l = axs[2].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.42, 0.965), ncol=5, handlelength=2.0, columnspacing=1.1)
fig.savefig(os.path.join(FIG, "fig_time.pdf"))
plt.close(fig)
print("wrote fig_time.pdf")

NAMES = {"FLUX_PHASE_19": "FLUX-PHASE (19)", "FLUX_PHASE_cert_21": "FLUX-PHASE + cert. (21)",
         "Baseline_9": "Baseline features (9)", "PASSVM_HistGB_6": "PASSVM-style (6)", "Holz_HistGB_3": "Holz-inspired (3)"}
ORDER = ["FLUX_PHASE_19", "FLUX_PHASE_cert_21", "Baseline_9", "PASSVM_HistGB_6", "Holz_HistGB_3"]
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw=dict(wspace=0.40, width_ratios=[1.05, 0.9, 1.15]))
ax = axs[0]
W = F["M4"]["within_vs_run2"]
ys = np.arange(len(ORDER))[::-1]
for y, k in zip(ys, ORDER):
    a, b = W[k]["run2"], W[k]["matched"]
    ax.plot([b, a], [y, y], color=AXIS, lw=1.2, zorder=1)
    ax.plot(a, y, "o", color=INK2, ms=4, markeredgecolor="white", markeredgewidth=0.5, zorder=2)
    ax.plot(b, y, "o", color=DARKBLUE if "FLUX" in k else ORANGE if "PASSVM" in k else LIGHTBLUE if "Base" in k else INK2,
            ms=4.6, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
    ax.text(a + 0.006, y, ("%+.3f" % (b - a)).replace("-", "−"), va="center", fontsize=6, color=INK2)
    ax.text(0.585, y + 0.32, NAMES[k], va="bottom", ha="left", fontsize=6.2, color=INK)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_ylim(-0.6, len(ORDER) - 0.2)
ax.set_xlim(0.58, 0.96)
ax.xaxis.grid(True)
ax.set_axisbelow(True)
ax.set_xlabel("ROC-AUC within the collection (48 h)")
ax.set_title("(a) Second (grey) vs matched", loc="left", fontsize=7.2)

ax = axs[1]
T = F["M4"]["transfer"]
src = [("from_run1", "First"), ("from_run2", "Second"), ("from_both", "Both")]
for k, col, mk, off in [("FLUX_PHASE_19", DARKBLUE, "o", -0.12), ("PASSVM_HistGB_6", ORANGE, "s", 0.12)]:
    for i, (s, _) in enumerate(src):
        v = T[s][k]
        ax.errorbar(i + off, v["auc"], yerr=[[v["auc"] - v["auc_ci"][0]], [v["auc_ci"][1] - v["auc"]]], fmt=mk, color=col,
                    ms=4, mec="white", mew=0.5, elinewidth=1.0, capsize=0, label=NAMES[k] if i == 0 else None)
for k, col in (("FLUX_PHASE_19", DARKBLUE), ("PASSVM_HistGB_6", ORANGE)):
    ax.axhline(F["M1"]["sets"][k]["auc_mean"], color=col, lw=0.7, ls=(0, (2, 2)), zorder=0)
ax.set_xticks(range(3), [s[1] for s in src])
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(0.62, 0.84)
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.set_xlabel("Training collection")
ax.set_ylabel("ROC-AUC on matched")
ax.set_title("(b) Transfer to matched", loc="left", fontsize=7.2)
ax.legend(loc="lower right", fontsize=6, borderaxespad=0.1)

ax = axs[2]
LC = J("oot_exploratory_learning_curve.json")["learning_curve"]
LCC = J("oot_source_checks.json")["learning_curve_current_feeds"]["with_ttl"]
KL = [0, 1, 2, 5, 10, 25, 50]
xpos = {k: i for i, k in enumerate(KL)}
for key, col, mk in [("FLUX_PHASE_19", DARKBLUE, "o"), ("PASSVM_HistGB_6", ORANGE, "s")]:
    for mode, ls, ks in [("run1_plus", "-", KL), ("local_only", (0, (3, 1.5)), [k for k in KL if k >= 5])]:
        ks = [k for k in ks if f"{mode}|k{k}|{key}" in LC]
        mu = np.array([LC[f"{mode}|k{k}|{key}"]["auc"]["mean"] for k in ks])
        xs = [xpos[k] for k in ks]
        if key == "FLUX_PHASE_19" and mode == "local_only":
            lo = np.array([LC[f"{mode}|k{k}|{key}"]["auc"]["p2_5"] for k in ks])
            hi = np.array([LC[f"{mode}|k{k}|{key}"]["auc"]["p97_5"] for k in ks])
            ax.fill_between(xs, lo, hi, color=col, alpha=0.11, lw=0, zorder=1)
        ax.plot(xs, mu, color=col, lw=1.5, ls=ls, marker=mk, ms=3.6, markeredgecolor="white",
                markeredgewidth=0.5, zorder=3 if key == "FLUX_PHASE_19" else 2)
    ks = [k for k in (0, 5, 10, 25, 50) if f"k{k}|{key}" in LCC]
    ax.plot([xpos[k] for k in ks], [LCC[f"k{k}|{key}"]["mean"] for k in ks], color=col, lw=1.2,
            ls=(0, (1, 1.2)), marker=mk, ms=2.8, markerfacecolor="white", markeredgewidth=0.8, zorder=2)
ax.set_xticks(range(len(KL)), [f"{k}" for k in KL])
ax.set_xlim(-0.3, len(KL) - 0.7)
ax.set_ylim(0.52, 0.92)
hl = [Line2D([], [], color=INK2, lw=1.3, ls="-"), Line2D([], [], color=INK2, lw=1.2, ls=(0, (1, 1.2))),
      Line2D([], [], color=INK2, lw=1.3, ls=(0, (3, 1.5)))]
ax.legend(hl, ["first collection + labels", "its current feeds + labels", "labels only"], loc="lower right",
          handlelength=2.2, borderaxespad=0.2, fontsize=6.3)
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.set_xlabel("Second-collection apexes labelled (%)")
ax.set_ylabel("ROC-AUC on held-out half")
ax.set_title("(c) Local labels, second collection", loc="left", fontsize=7.2)
fig.savefig(os.path.join(FIG, "fig_replicate.pdf"))
plt.close(fig)
print("wrote fig_replicate.pdf")


def f3(x):
    return "--" if x is None else "%.3f" % x


def sg(x):
    return ("$+$%.3f" % x) if x >= 0 else ("$-$%.3f" % -x)


def pv(p):
    return "$<$0.001" if p < 0.001 else "%.3f" % p if p < 0.1 else "%.2f" % p


PBF = PB["Full_48h"]
C1A = {"Holz_HistGB_3": PBF["Holz_HistGB_3"]["auc_mean"], "PASSVM_HistGB_6": PBF["PASSVM_HistGB_6"]["auc_mean"],
       "Baseline_9": R3["A_base9"]["cohorts"]["Full_48h"]["Baseline_9"]["auc_mean"],
       "FLUX_PHASE_19": PBF["FLUX_PHASE_19"]["auc_mean"]}
R2 = OOT["within_run2"]["by_T"]["48"]["Full"]["sets"]
Z1 = OOT["zero_shot"]["all_run1"]
S1, S2, TR = F["M1"]["sets"], F["M2"]["sets"], F["M4"]["transfer"]["from_run2"]
LXA = LX["apex_pairs"]["M1"]["sets"]
LXK = {"PASSVM_HistGB_6": "passvm_6", "Baseline_9": "baseline_9", "FLUX_PHASE_19": "flux_phase_19"}
JJ1, JJ2, KO = TO["J_within"]["M1"]["sets"], TO["J_within"]["M2"]["sets"], TO["K_transfer_run2_to_matched"]["ordered"]
A1, A2 = M["A_ablation"]["M1"]["sets"], M["A_ablation"]["M2"]["sets"]
H1, H2 = O["H_static_vs_fluxphase_with_vt"]["M1"]["sets"], O["H_static_vs_fluxphase_with_vt"]["M2"]["sets"]


def row(label, c1, c2, m1, reg, m2, z1, tr):
    return "%s & %s & %s & %s & %s & %s & %s & %s \\\\" % (label, f3(c1), f3(c2), f3(m1), f3(reg), f3(m2), f3(z1), f3(tr))


rows = []
for k in ("Holz_HistGB_3", "PASSVM_HistGB_6", "Baseline_9"):
    rows.append(row(NAMES[k], C1A[k], R2[k]["auc_mean"], S1[k]["auc_mean"],
                    LXA[LXK[k]]["auc_mean"] if k in LXK else None, S2[k]["auc_mean"], Z1[k]["auc"], TR[k]["auc"]))
rows.append(row("FLUX-PHASE, order-free (13)", None, None, JJ1["flux_phase_13_order_free"]["auc_mean"], None,
                JJ2["flux_phase_13_order_free"]["auc_mean"], None, KO["flux_phase_13_order_free"]))
k = "FLUX_PHASE_19"
rows.append(row("\\textbf{FLUX-PHASE (19)}", C1A[k], R2[k]["auc_mean"], S1[k]["auc_mean"], LXA["flux_phase_19"]["auc_mean"],
                S2[k]["auc_mean"], Z1[k]["auc"], TR[k]["auc"]))
k = "FLUX_PHASE_cert_21"
rows.append(row("FLUX-PHASE + cert.\\ (21)", None, R2[k]["auc_mean"], S1[k]["auc_mean"], None, S2[k]["auc_mean"],
                Z1[k]["auc"], TR[k]["auc"]))
rows.append("\\multicolumn{8}{@{}l}{\\textit{With the four VirusTotal features (matched collection only)}} \\\\")
rows.append(row("PASSVM-style + VT (10)", None, None, A1["passvm_6_vt4"]["auc_mean"], None, A2["passvm_6_vt4"]["auc_mean"], None, None))
rows.append(row("Baseline features + VT (13)", None, None, H1["baseline_9_vt4"]["auc_mean"], None, H2["baseline_9_vt4"]["auc_mean"], None, None))
rows.append(row("FLUX-PHASE + VT (23)", None, None, H1["flux_phase_19_vt4"]["auc_mean"], LXA["flux_phase_19_vt4"]["auc_mean"],
                H2["flux_phase_19_vt4"]["auc_mean"], None, None))
c1d = C1A["FLUX_PHASE_19"] - C1A["PASSVM_HistGB_6"]
p1 = OOT["within_run2"]["by_T"]["48"]["Full"]["tests"]["FP19_minus_PASSVM_auc"]
tFP, tFP2 = F["M1"]["tests"]["FP19_minus_PASSVM"], F["M2"]["tests"]["FP19_minus_PASSVM"]
tl = LX["apex_pairs"]["M1"]["tests"]["fp_minus_passvm"]
z = Z1["FP19_minus_PASSVM"]
tr = TR["FP19_minus_PASSVM"]
ci = lambda lo, hi: "{[}%s, %s{]}" % (sg(lo), sg(hi))
rows += ["\\midrule",
         "\\makecell[l]{FLUX-PHASE $-$\\\\PASSVM-style} & %s$^{a}$ & \\makecell{%s\\\\(%s)$^{b}$} & \\makecell{%s\\\\(%s)} & \\makecell{%s\\\\(%s)} & "
         "\\makecell{%s\\\\(%s)} & \\makecell{%s\\\\%s} & \\makecell{%s\\\\%s} \\\\" % (
             sg(c1d), sg(p1["mean"]), "%.2f" % p1["p_holm"], sg(tFP["mean"]), pv(tFP["p"]), sg(tl["mean"]), pv(tl["p"]),
             sg(tFP2["mean"]), pv(tFP2["p"]), sg(z["auc"]), ci(*z["auc_ci"]), sg(tr["auc"]), ci(*tr["auc_ci"]))]
with open(os.path.join(TAB, "tab_sets.tex"), "w") as fh:
    fh.write("\n".join(rows) + "\n")
print("wrote tab_sets.tex")
print(json.dumps({"c1_FP_minus_PASSVM_auc": c1d, "c1_auc": C1A}, indent=1))
