import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, confusion_matrix
from scipy import stats

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

import argparse
_ap = argparse.ArgumentParser(description='48-hour benchmark suite')
_ap.add_argument('--csv', default='data/longitudinal_fastflux_48h.csv')
_ap.add_argument('--vt', default='data/vt_confirmed_flux.csv')
_ap.add_argument('--pool', default='data/verified_pivoted_fastflux_balanced.csv')
_ap.add_argument('--out', default='final_48h_benchmarks.json')
_ARGS = _ap.parse_args()
P48, PVT, PBAL, OUT = _ARGS.csv, _ARGS.vt, _ARGS.pool, _ARGS.out

BASE_FEATS = [
    'ttl_mean', 'ip_count_mean', 'total_unique_ips', 'asn_count', 'country_count',
    'ip_growth_ratio', 'domain_lex_entropy', 'cname_chain_depth', 'eyeball_asn_ratio'
]
TRACK_A = ['idf_cidr', 'atme', 'tsd_centroid', 'tsd_hf_ratio', 'transition_spectral_gap', 'diurnal_phase_coherence']
TRACK_B = ['ns_a_as_decoupling', 'proxy_hop_inflation_iqr']
ALL_FEATS = BASE_FEATS + TRACK_A + TRACK_B

def eval_cv(df, feats, model_fn, use_group=True, n_splits=5):
    X = df[feats].values
    y = df['label'].values
    groups = df['apex'].values
    cv = StratifiedGroupKFold(n_splits=n_splits) if use_group else StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    f1s, aucs, pr_aucs, fprs = [], [], [], []
    oof_p = np.zeros(len(df))
    for tr, va in cv.split(X, y, groups if use_group else None):
        clf = model_fn()
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[va])[:, 1]
        oof_p[va] = p
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[va], pred, labels=[0, 1]).ravel()
        f1s.append(f1_score(y[va], pred, zero_division=0))
        aucs.append(roc_auc_score(y[va], p))
        pr_aucs.append(average_precision_score(y[va], p))
        fprs.append(fp / max(fp + tn, 1) * 100.0)
    return {
        'f1_mean': float(np.mean(f1s)), 'f1_sd': float(np.std(f1s, ddof=1)),
        'auc_mean': float(np.mean(aucs)), 'auc_sd': float(np.std(aucs, ddof=1)),
        'pr_auc_mean': float(np.mean(pr_aucs)), 'pr_auc_sd': float(np.std(pr_aucs, ddof=1)),
        'fpr_mean': float(np.mean(fprs)), 'fpr_sd': float(np.std(fprs, ddof=1)),
        'fold_f1s': [float(x) for x in f1s],
        'oof_p': oof_p
    }

def mondrian_conformal_triage(df, stage1_feats, stage2_feats, alpha=0.05):
    X1 = df[stage1_feats].values
    X2 = df[stage2_feats].values
    y = df['label'].values
    groups = df['apex'].values
    cv = StratifiedGroupKFold(n_splits=5)

    esc_rates, s1_accs, set_sizes, singletons = [], [], [], []
    cov0, cov1 = [], []
    oof_final = np.zeros(len(df))

    for tr, te in cv.split(X1, y, groups):
        n_tr = len(tr)
        rng = np.random.RandomState(42)
        perm = rng.permutation(n_tr)
        cut = int(0.8 * n_tr)
        tr_idx, cal_idx = tr[perm[:cut]], tr[perm[cut:]]

        m1 = HistGradientBoostingClassifier(random_state=42)
        m1.fit(X1[tr_idx], y[tr_idx])
        p1_cal = m1.predict_proba(X1[cal_idx])[:, 1]
        p1_te = m1.predict_proba(X1[te])[:, 1]

        s0 = 1.0 - (1.0 - p1_cal[y[cal_idx] == 0])
        s1 = 1.0 - p1_cal[y[cal_idx] == 1]
        q0 = np.quantile(s0, min(1.0, (1 - alpha) * (1 + 1 / max(len(s0), 1))))
        q1 = np.quantile(s1, min(1.0, (1 - alpha) * (1 + 1 / max(len(s1), 1))))

        in0 = p1_te <= q0
        in1 = (1.0 - p1_te) <= q1
        sizes = in0.astype(int) + in1.astype(int)
        ambig = (sizes != 1)

        m2 = HistGradientBoostingClassifier(random_state=42)
        m2.fit(X2[tr], y[tr])
        p2_te = m2.predict_proba(X2[te])[:, 1]

        final_p = np.where(ambig, p2_te, p1_te)
        oof_final[te] = final_p

        esc_rates.append(float(ambig.mean() * 100.0))
        singletons.append(float((sizes == 1).mean() * 100.0))
        set_sizes.append(float(sizes.mean()))
        if (~ambig).sum() > 0:
            s1_pred = np.where(in1[~ambig], 1, 0)
            s1_accs.append(float((s1_pred == y[te][~ambig]).mean() * 100.0))
        c0 = in0[y[te] == 0].mean() * 100.0
        c1 = in1[y[te] == 1].mean() * 100.0
        cov0.append(float(c0))
        cov1.append(float(c1))

    pred = (oof_final >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        'alpha': alpha,
        'escalation_pct': float(np.mean(esc_rates)),
        'singleton_pct': float(np.mean(singletons)),
        'avg_set_size': float(np.mean(set_sizes)),
        'stage1_acc_pct': float(np.mean(s1_accs)),
        'cov_benign_pct': float(np.mean(cov0)),
        'cov_malicious_pct': float(np.mean(cov1)),
        'overall_f1': float(f1_score(y, pred)),
        'overall_auc': float(roc_auc_score(y, oof_final)),
        'overall_fpr_pct': float(fp / (fp + tn) * 100.0),
    }

def main():
    df = pd.read_csv(P48)
    df['apex'] = df['domain'].astype(str).apply(lambda d: '.'.join(d.split('.')[-2:]))
    df['has_tls_proxy'] = (df['proxy_hop_inflation_iqr'] > 0).astype(int)

    cohorts = {
        'Full_48h': df,
        'M1_Clean_Rotating': df[((df['label'] == 1) & (df['total_unique_ips'] >= 2)) | ((df['label'] == 0) & (df['total_unique_ips'] >= 2))].copy(),
        'Hard_CDN_Mimicry': df[(df['ttl_mean'] <= 600) & (df['ip_count_mean'] >= 2)].copy(),
    }

    results = {'cohorts': {}, 'sota': {}, 'conformal': {}, 'vt_ood': {}}

    print("=== 1. ABLATION (StratifiedGroupKFold by apex, mean +/- SD) ===")
    for cname, cdf in cohorts.items():
        print(f"\nCohort: {cname} (n={len(cdf)}, mal={(cdf['label']==1).sum()}, ben={(cdf['label']==0).sum()}, apexes={cdf['apex'].nunique()})")
        c_res = {}
        for sname, feats in [('Baseline_9', BASE_FEATS), ('Stage1_15', BASE_FEATS + TRACK_A), ('Combined_17', ALL_FEATS)]:
            r = eval_cv(cdf, feats, lambda: HistGradientBoostingClassifier(random_state=42), use_group=True)
            r_clean = {k: v for k, v in r.items() if k != 'oof_p'}
            c_res[sname] = r_clean
            print(f"  {sname:14s}: F1={r['f1_mean']:.4f}±{r['f1_sd']:.4f} | AUC={r['auc_mean']:.4f}±{r['auc_sd']:.4f} | PR-AUC={r['pr_auc_mean']:.4f} | FPR={r['fpr_mean']:.2f}%±{r['fpr_sd']:.2f}%")
        t_stat, p_val = stats.ttest_rel(c_res['Combined_17']['fold_f1s'], c_res['Baseline_9']['fold_f1s'])
        c_res['paired_t_p'] = float(p_val)
        print(f"  Paired t-test (Combined vs Baseline F1): t={t_stat:.3f}, p={p_val:.4f}")
        results['cohorts'][cname] = c_res

    print("\n=== 2. SOTA MODEL COMPARISON (M1-Clean Rotating & Full 48h, StratifiedGroupKFold) ===")
    models = {
        'HistGradientBoosting': lambda: HistGradientBoostingClassifier(random_state=42),
        'RandomForest': lambda: RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1),
        'Neural_MLP': lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=150, random_state=42)),
    }
    if HAS_LGB:
        models['LightGBM'] = lambda: lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=1)
    if HAS_XGB:
        models['XGBoost'] = lambda: xgb.XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=6, random_state=42, eval_metric='logloss', n_jobs=1)

    for cname in ['Full_48h', 'M1_Clean_Rotating', 'Hard_CDN_Mimicry']:
        print(f"\nSOTA on {cname}:")
        results['sota'][cname] = {}
        for mname, mfn in models.items():
            r = eval_cv(cohorts[cname], ALL_FEATS, mfn, use_group=True)
            results['sota'][cname][mname] = {k: v for k, v in r.items() if k != 'oof_p'}
            print(f"  {mname:22s}: F1={r['f1_mean']:.4f}±{r['f1_sd']:.4f} | AUC={r['auc_mean']:.4f} | PR-AUC={r['pr_auc_mean']:.4f} | FPR={r['fpr_mean']:.2f}%")

    print("\n=== 3. MONDRIAN CONFORMAL TRIAGE EFFICIENCY (StratifiedGroupKFold) ===")
    for cname in ['Full_48h', 'M1_Clean_Rotating']:
        for alpha in [0.05, 0.10]:
            cr = mondrian_conformal_triage(cohorts[cname], BASE_FEATS + TRACK_A, ALL_FEATS, alpha=alpha)
            results['conformal'][f"{cname}_a{alpha}"] = cr
            print(f"  {cname} (alpha={alpha}): Esc={cr['escalation_pct']:.2f}%, Singleton={cr['singleton_pct']:.2f}%, AvgSize={cr['avg_set_size']:.3f}, S1_Acc={cr['stage1_acc_pct']:.2f}%, Cov0={cr['cov_benign_pct']:.1f}%, Cov1={cr['cov_malicious_pct']:.1f}%, F1={cr['overall_f1']:.4f}, AUC={cr['overall_auc']:.4f}, FPR={cr['overall_fpr_pct']:.2f}%")

    vt = pd.read_csv(PVT)
    bal = pd.read_csv(PBAL)
    vt_m = vt.merge(bal[['domain', 'ttl_mean', 'total_unique_ips', 'asn_count']], on='domain', how='left')
    common_vt_feats = ['ttl_mean', 'total_unique_ips', 'asn_count']
    m_clean = cohorts['M1_Clean_Rotating']
    clf_vt = HistGradientBoostingClassifier(random_state=42)
    clf_vt.fit(m_clean[common_vt_feats].values, m_clean['label'].values)
    vt_probs = clf_vt.predict_proba(vt_m[common_vt_feats].values)[:, 1]
    vt_recall = float((vt_probs >= 0.5).mean() * 100.0)
    results['vt_ood'] = {
        'n_domains': int(len(vt_m)),
        'n_apexes': int(vt_m['apex'].nunique()),
        'recall_pct_3feat_proxy': vt_recall,
        'note': 'VT-confirmed 90 domains probed across 2 DoH rounds; evaluated OOD on shared DNS-rate features.'
    }
    print(f"\n=== 4. EXTERNAL OOD ON 90 VT-CONFIRMED DOMAINS ===")
    print(f"  n={len(vt_m)} ({vt_m['apex'].nunique()} apexes), 3-feature OOD recall={vt_recall:.1f}%")

    with open(OUT, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {OUT} successfully.")

if __name__ == '__main__':
    main()
