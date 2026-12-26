import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, confusion_matrix, recall_score

import lightgbm as lgb
import xgboost as xgb

import argparse
_ap = argparse.ArgumentParser(description='Round-2 revision experiments')
_ap.add_argument('--csv', default='data/longitudinal_fastflux_48h.csv')
_ap.add_argument('--vt', default='data/vt_confirmed_flux.csv')
_ap.add_argument('--pool', default='data/verified_pivoted_fastflux_balanced.csv')
_ap.add_argument('--out', default='round2_revision_results.json')
_ARGS = _ap.parse_args()
P48, PVT, PBAL, OUT = _ARGS.csv, _ARGS.vt, _ARGS.pool, _ARGS.out

BASE_8 = [
    'ttl_mean', 'ip_count_mean', 'total_unique_ips', 'asn_count', 'country_count',
    'ip_growth_ratio', 'domain_lex_entropy', 'eyeball_asn_ratio'
]
TRACK_A = ['idf_cidr', 'atme', 'tsd_centroid', 'tsd_hf_ratio', 'transition_spectral_gap', 'diurnal_phase_coherence']
TRACK_B = ['ns_a_as_decoupling', 'proxy_hop_inflation_iqr', 'has_ns_asn', 'has_tls']
TRACK_B_FLAG_ONLY = ['ns_a_as_decoupling', 'has_ns_asn', 'has_tls']

def nadeau_bengio_ttest(diffs, n_train, n_test):
    k = len(diffs)
    mean_d = np.mean(diffs)
    s2 = np.var(diffs, ddof=1)
    se = np.sqrt((1.0 / k + n_test / n_train) * s2)
    if se == 0:
        return 0.0, 1.0
    t_stat = mean_d / se
    p_val = 2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=k - 1))
    return float(t_stat), float(p_val)

def eval_cv(df, feats, model_fn):
    X = df[feats].values
    y = df['label'].values
    groups = df['apex'].values
    cv = StratifiedGroupKFold(n_splits=5)
    f1s, aucs, pr_aucs, fprs = [], [], [], []
    n_trs, n_tes = [], []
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
    df['has_ns_asn'] = (df['ns_a_as_decoupling'] > 0).astype(int)
    df['has_tls'] = (df['proxy_hop_inflation_iqr'] > 0).astype(int)
    df.loc[df['has_tls'] == 0, 'proxy_hop_inflation_iqr'] = np.nan

    cohorts = {
        'Full_48h': df,
        'Rotating_Cohort': df[((df['label'] == 1) & (df['total_unique_ips'] >= 2)) | ((df['label'] == 0) & (df['total_unique_ips'] >= 2))].copy(),
        'Hard_CDN_Mimicry': df[(df['ttl_mean'] <= 600) & (df['ip_count_mean'] >= 2)].copy(),
        'MultiASN_Flux': df[((df['label'] == 1) & (df['asn_count'] >= 2)) | ((df['label'] == 0) & (df['asn_count'] >= 2))].copy(),
    }

    out = {'cohorts': {}, 'sota': {}, 'table3': [], 'vt_90': {}, 'spoofing': {}}

    print("=== 1. ABLATION + has_tls CHECK + NADEAU-BENGIO CORRECTED t-TEST ===")
    for cname, cdf in cohorts.items():
        print(f"\nCohort: {cname} (n={len(cdf)}, mal={(cdf['label']==1).sum()}, ben={(cdf['label']==0).sum()}, apexes={cdf['apex'].nunique()})")
        c_res = {}
        for sname, feats in [
            ('Baseline_8', BASE_8),
            ('Stage1_14', BASE_8 + TRACK_A),
            ('Stage1_plus_FlagOnly', BASE_8 + TRACK_A + TRACK_B_FLAG_ONLY),
            ('Combined_18', BASE_8 + TRACK_A + TRACK_B),
        ]:
            r = eval_cv(cdf, feats, lambda: HistGradientBoostingClassifier(random_state=42))
            c_res[sname] = r
            print(f"  {sname:22s}: F1={r['f1_mean']:.4f}±{r['f1_sd']:.4f} | AUC={r['auc_mean']:.4f}±{r['auc_sd']:.4f} | PR-AUC={r['pr_auc_mean']:.4f} | FPR={r['fpr_mean']:.2f}%")
        t_cb, p_cb = nadeau_bengio_ttest(np.array(c_res['Combined_18']['fold_f1s']) - np.array(c_res['Baseline_8']['fold_f1s']), c_res['Combined_18']['n_tr'], c_res['Combined_18']['n_te'])
        t_cs, p_cs = nadeau_bengio_ttest(np.array(c_res['Combined_18']['fold_f1s']) - np.array(c_res['Stage1_14']['fold_f1s']), c_res['Combined_18']['n_tr'], c_res['Combined_18']['n_te'])
        c_res['nb_p_comb_vs_base'] = p_cb
        c_res['nb_p_comb_vs_s1'] = p_cs
        print(f"  Nadeau-Bengio p (Comb vs Base): {p_cb:.4f} | (Comb vs Stage1): {p_cs:.4f}")
        out['cohorts'][cname] = c_res

    print("\n=== 2. SOTA ON ROTATING_COHORT & HARD_CDN_MIMICRY ===")
    ALL_18 = BASE_8 + TRACK_A + TRACK_B
    models = {
        'HistGradientBoosting': lambda: HistGradientBoostingClassifier(random_state=42),
        'LightGBM': lambda: lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=1),
        'XGBoost': lambda: xgb.XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=6, random_state=42, eval_metric='logloss', n_jobs=1),
        'RandomForest': lambda: make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1)),
        'Neural_MLP': lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42)),
    }
    for cname in ['Full_48h', 'Rotating_Cohort', 'Hard_CDN_Mimicry']:
        out['sota'][cname] = {}
        print(f"\nSOTA on {cname}:")
        for mname, mfn in models.items():
            r = eval_cv(cohorts[cname], ALL_18, mfn)
            out['sota'][cname][mname] = r
            print(f"  {mname:22s}: F1={r['f1_mean']:.4f}±{r['f1_sd']:.4f} | AUC={r['auc_mean']:.4f} | PR-AUC={r['pr_auc_mean']:.4f} | FPR={r['fpr_mean']:.2f}%")

    print("\n=== 3. FULL 18-FEATURE TABLE III ON ROTATING_COHORT ===")
    rc = cohorts['Rotating_Cohort']
    cv = StratifiedGroupKFold(n_splits=5)
    tr, te = next(cv.split(rc[ALL_18].values, rc['label'].values, rc['apex'].values))
    clf_pi = HistGradientBoostingClassifier(random_state=42).fit(rc[ALL_18].values[tr], rc['label'].values[tr])
    pi = permutation_importance(clf_pi, rc[ALL_18].values[te], rc['label'].values[te], scoring='roc_auc', n_repeats=10, random_state=42, n_jobs=1)
    for idx, f in enumerate(ALL_18):
        b = rc[rc['label'] == 0][f].dropna()
        m = rc[rc['label'] == 1][f].dropna()
        b_iqr = b.quantile(0.75) - b.quantile(0.25)
        m_iqr = m.quantile(0.75) - m.quantile(0.25)
        b_deg = ((rc[rc['label'] == 0][f].fillna(-999) == 0) | (rc[rc['label'] == 0][f].fillna(-999) == 1)).mean() * 100
        m_deg = ((rc[rc['label'] == 1][f].fillna(-999) == 0) | (rc[rc['label'] == 1][f].fillna(-999) == 1)).mean() * 100
        row = {
            'feature': f, 'ben_med': float(b.median()), 'ben_iqr': float(b_iqr),
            'mal_med': float(m.median()), 'mal_iqr': float(m_iqr),
            'ben_deg': float(b_deg), 'mal_deg': float(m_deg),
            'perm_imp': float(pi.importances_mean[idx]), 'perm_sd': float(pi.importances_std[idx])
        }
        out['table3'].append(row)
        print(f"  {f:25s}: Ben={row['ben_med']:.4f} ({row['ben_iqr']:.4f}) | Mal={row['mal_med']:.4f} ({row['mal_iqr']:.4f}) | Imp={row['perm_imp']:.4f}")

    print("\n=== 4. N9 PARTIAL FEATURE-SPACE SPOOFING AT FIXED 5% FPR ===")
    p_clean = clf_pi.predict_proba(rc[ALL_18].values[te])[:, 1]
    y_te = rc['label'].values[te]
    thr_5fpr = np.quantile(p_clean[y_te == 0], 0.95)
    X_spoof = rc[ALL_18].iloc[te].copy()
    mal_mask = (y_te == 1)
    for col in ['ttl_mean', 'ip_count_mean', 'total_unique_ips', 'ip_growth_ratio']:
        X_spoof.loc[mal_mask, col] = rc[rc['label'] == 0][col].median()
    p_spoof = clf_pi.predict_proba(X_spoof.values)[:, 1]
    out['spoofing'] = {
        'clean_auc': float(roc_auc_score(y_te, p_clean)),
        'clean_tpr_5fpr': float((p_clean[mal_mask] >= thr_5fpr).mean()),
        'spoof_auc': float(roc_auc_score(y_te, p_spoof)),
        'spoof_tpr_5fpr': float((p_spoof[mal_mask] >= thr_5fpr).mean()),
        'thr_5fpr': float(thr_5fpr),
    }
    print(f"  Clean AUC={out['spoofing']['clean_auc']:.4f}, TPR@5%FPR={out['spoofing']['clean_tpr_5fpr']:.4f}")
    print(f"  Spoof AUC={out['spoofing']['spoof_auc']:.4f}, TPR@5%FPR={out['spoofing']['spoof_tpr_5fpr']:.4f}")

    print("\n=== 5. N4 SCORING 90 VT-CONFIRMED DOMAINS + 774 UNCONFIRMED APEXES (RATE-NORMALIZED) ===")
    vt = pd.read_csv(PVT)
    bal = pd.read_csv(PBAL)
    bal['in_vt'] = bal['domain'].isin(set(vt['domain'])).astype(int)
    def lex_ent(s):
        s = str(s).strip().lower()
        if not s: return 0.0
        probs = [s.count(c) / len(s) for c in set(s)]
        return -sum(p * np.log2(p) for p in probs)
    rc_norm = rc.copy()
    rc_norm['ips_per_round'] = rc_norm['total_unique_ips'] / 48.0
    bal['ips_per_round'] = bal['total_unique_ips'] / 2.0
    bal['domain_lex_entropy'] = bal['domain'].map(lex_ent)
    norm_feats = ['ttl_mean', 'ips_per_round', 'asn_count', 'domain_lex_entropy']
    clf_norm = HistGradientBoostingClassifier(random_state=42).fit(rc_norm[norm_feats].values, rc_norm['label'].values)
    bal_probs = clf_norm.predict_proba(bal[norm_feats].values)[:, 1]
    vt_probs = bal_probs[bal['in_vt'] == 1]
    non_vt_probs = bal_probs[bal['in_vt'] == 0]
    out['vt_90'] = {
        'n_vt': int((bal['in_vt'] == 1).sum()),
        'n_unconfirmed': int((bal['in_vt'] == 0).sum()),
        'vt_recall_at_05': float((vt_probs >= 0.5).mean() * 100.0),
        'non_vt_flagged_at_05': float((non_vt_probs >= 0.5).mean() * 100.0),
        'vt_mean_prob': float(vt_probs.mean()),
        'non_vt_mean_prob': float(non_vt_probs.mean()),
    }
    print(f"  VT-90 recall@0.5={out['vt_90']['vt_recall_at_05']:.1f}% (mean prob={out['vt_90']['vt_mean_prob']:.3f})")
    print(f"  Unconfirmed-pivot flagged@0.5={out['vt_90']['non_vt_flagged_at_05']:.1f}% (mean prob={out['vt_90']['non_vt_mean_prob']:.3f})")

    with open(OUT, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT}")

if __name__ == '__main__':
    main()
