import json
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, confusion_matrix

P48 = sys.argv[1] if len(sys.argv) > 1 else 'data/longitudinal_fastflux_48h.csv'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'prior_baselines_results.json'

def nadeau_bengio_ttest(diffs, n_train, n_test):
    k = len(diffs)
    se = np.sqrt((1.0 / k + n_test / n_train) * np.var(diffs, ddof=1))
    if se == 0:
        return 0.0, 1.0
    t_stat = np.mean(diffs) / se
    p_val = 2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=k - 1))
    return float(t_stat), float(p_val)

def eval_cv(df, feats, model_fn):
    X = df[feats].values
    y = df['label'].values
    groups = df['apex'].values
    cv = StratifiedGroupKFold(n_splits=5)
    f1s, aucs, pr_aucs, fprs, n_trs, n_tes = [], [], [], [], [], []
    for tr, va in cv.split(X, y, groups):
        clf = model_fn()
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[va])[:, 1]
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[va], pred, labels=[0, 1]).ravel()
        f1s.append(f1_score(y[va], pred, zero_division=0))
        aucs.append(roc_auc_score(y[va], p))
        pr_aucs.append(average_precision_score(y[va], p))
        fprs.append(fp / max(fp + tn, 1) * 100.0)
        n_trs.append(len(tr))
        n_tes.append(len(va))
    return {
        'f1_mean': float(np.mean(f1s)), 'f1_sd': float(np.std(f1s, ddof=1)),
        'auc_mean': float(np.mean(aucs)), 'auc_sd': float(np.std(aucs, ddof=1)),
        'pr_auc_mean': float(np.mean(pr_aucs)),
        'fpr_mean': float(np.mean(fprs)), 'fpr_sd': float(np.std(fprs, ddof=1)),
        'fold_f1s': [float(x) for x in f1s],
        'n_tr': float(np.mean(n_trs)), 'n_te': float(np.mean(n_tes)),
    }

def main():
    df = pd.read_csv(P48)
    df['apex'] = df['domain'].astype(str).apply(lambda d: '.'.join(d.split('.')[-2:]))
    df['domain_length'] = df['domain'].astype(str).str.len()
    df['asn_ratio'] = df['asn_count'] / np.maximum(df['ip_count_mean'], 1.0)
    df['regional_spread'] = df['country_count'] / np.maximum(df['ip_count_mean'], 1.0)
    df['has_ns_asn'] = (df['ns_a_as_decoupling'] > 0).astype(int)
    df['has_tls'] = (df['proxy_hop_inflation_iqr'] > 0).astype(int)
    df.loc[df['has_tls'] == 0, 'proxy_hop_inflation_iqr'] = np.nan

    holz_feats = ['ip_count_mean', 'asn_count', 'ttl_mean']
    passvm_feats = ['domain_length', 'ip_count_mean', 'ttl_mean', 'asn_ratio', 'country_count', 'regional_spread']
    flux_phase_19 = [
        'ttl_mean', 'ip_count_mean', 'total_unique_ips', 'asn_count', 'country_count',
        'ip_growth_ratio', 'domain_lex_entropy', 'cname_chain_depth', 'eyeball_asn_ratio',
        'idf_cidr', 'atme', 'tsd_centroid', 'tsd_hf_ratio', 'transition_spectral_gap',
        'diurnal_phase_coherence', 'ns_a_as_decoupling', 'proxy_hop_inflation_iqr', 'has_ns_asn', 'has_tls'
    ]

    cohorts = {
        'Full_48h': df,
        'Rotating_Cohort': df[((df['label'] == 1) & (df['total_unique_ips'] >= 2)) | ((df['label'] == 0) & (df['total_unique_ips'] >= 2))].copy(),
        'Hard_CDN_Mimicry': df[(df['ttl_mean'] <= 600) & (df['ip_count_mean'] >= 2)].copy(),
        'MultiASN_Flux': df[((df['label'] == 1) & (df['asn_count'] >= 2)) | ((df['label'] == 0) & (df['asn_count'] >= 2))].copy(),
    }

    methods = [
        ('Holz_Logistic_3', holz_feats, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))),
        ('Holz_HistGB_3', holz_feats, lambda: HistGradientBoostingClassifier(random_state=42)),
        ('PASSVM_SVM_RBF_6', passvm_feats, lambda: make_pipeline(StandardScaler(), SVC(kernel='rbf', probability=True, random_state=42))),
        ('PASSVM_HistGB_6', passvm_feats, lambda: HistGradientBoostingClassifier(random_state=42)),
        ('FLUX_PHASE_19', flux_phase_19, lambda: HistGradientBoostingClassifier(random_state=42)),
    ]

    out = {}
    for cname, cdf in cohorts.items():
        print(f"\n=== {cname} (n={len(cdf)}) ===")
        out[cname] = {}
        for mname, feats, mfn in methods:
            r = eval_cv(cdf, feats, mfn)
            out[cname][mname] = r
            print(f"  {mname:18s}: F1={r['f1_mean']:.4f}±{r['f1_sd']:.4f} | AUC={r['auc_mean']:.4f} | PR-AUC={r['pr_auc_mean']:.4f} | FPR={r['fpr_mean']:.2f}%")
        fp_f1 = np.array(out[cname]['FLUX_PHASE_19']['fold_f1s'])
        for base_name in ['Holz_HistGB_3', 'PASSVM_SVM_RBF_6', 'PASSVM_HistGB_6']:
            _, p_val = nadeau_bengio_ttest(fp_f1 - np.array(out[cname][base_name]['fold_f1s']),
                                           out[cname]['FLUX_PHASE_19']['n_tr'], out[cname]['FLUX_PHASE_19']['n_te'])
            out[cname][f'p_vs_{base_name}'] = p_val
            print(f"  Nadeau-Bengio p (FLUX-PHASE vs {base_name}): {p_val:.4f}")

    with open(OUT, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT}")

if __name__ == '__main__':
    main()
