import json
import os
import sys

PROJ = sys.argv[1] if len(sys.argv) > 1 else "."
F = json.load(open(os.path.join(PROJ, "results", "matched_final.json")))
TAB = os.path.join(PROJ, "tables")
os.makedirs(TAB, exist_ok=True)


def f3(x):
    return "%.3f" % x


def sd3(x):
    return ("$+$%.3f" % x) if x >= 0 else ("$-$%.3f" % -x)


def ci(lo, hi):
    return "[%s, %s]" % (sd3(lo), sd3(hi))


def write(name, rows):
    with open(os.path.join(TAB, name), "w") as f:
        f.write("\n".join(rows) + "\n")


S1, S2 = F["M1"]["sets"], F["M2"]["sets"]
tFP = F["M1"]["tests"]["FP19_minus_PASSVM"]; tFP2 = F["M2"]["tests"]["FP19_minus_PASSVM"]

P = F["predictions"]
t3 = F["M3"]["vs_48"]["FLUX_PHASE_19"]
sec = F["secondary_levels_1_3"]; ts = sec["tests"]["FP19_minus_PASSVM"]
ch = P["PM4"]["changes"]
rows = ["PM1 & FLUX-PHASE $>$ PASSVM-style, $p<0.05$ (M-1) & %s vs %s, %s %s, $p=%s$ & Not supported \\\\" % (
            f3(S1["FLUX_PHASE_19"]["auc_mean"]), f3(S1["PASSVM_HistGB_6"]["auc_mean"]), sd3(tFP["mean"]), ci(tFP["lo"], tFP["hi"]), "%.2f" % tFP["p"]),
        "PM2 & Positive with providers held out, $\\ge$4 of 5 folds (M-2) & %s vs %s, %s; %d of 5 folds & Not supported \\\\" % (
            f3(S2["FLUX_PHASE_19"]["auc_mean"]), f3(S2["PASSVM_HistGB_6"]["auc_mean"]), sd3(tFP2["mean"]), F["M2"]["fp_wins_folds"]),
        "PM3 & No horizon from 6\\,h differs from 48\\,h (M-3) & Holm $p$ %s, %s, %s at 6, 12, 24\\,h & Holds \\\\" % (
            "%.2f" % t3["6"]["p_holm"], "%.2f" % t3["12"]["p_holm"], "%.2f" % t3["24"]["p_holm"]),
        "PM4 & Matching lowers every set; PASSVM-style most (M-4) & %s to %s vs second collection; PASSVM-style %s & Partly supported \\\\" % (
            sd3(max(ch.values())), sd3(min(ch.values())), sd3(ch["PASSVM_HistGB_6"])),
        "\\midrule",
        "Sec. & Levels 1--3 (%d pairs), not a test of PM1 & %s vs %s, %s %s, $p=%s$ & Unadjusted \\\\" % (
            sec["pairs"], f3(sec["sets"]["FLUX_PHASE_19"]["auc_mean"]), f3(sec["sets"]["PASSVM_HistGB_6"]["auc_mean"]),
            sd3(ts["mean"]), ci(ts["lo"], ts["hi"]), "%.3f" % ts["p"])]
write("tab_matched_pred.tex", rows)
print("wrote tables/tab_matched_pred.tex")
