import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

BASE_9 = ['ttl_mean', 'ip_count_mean', 'total_unique_ips', 'asn_count', 'country_count',
          'ip_growth_ratio', 'domain_lex_entropy', 'eyeball_asn_ratio', 'cname_chain_depth']
TRACK_A = ['idf_cidr', 'atme', 'tsd_centroid', 'tsd_hf_ratio', 'transition_spectral_gap', 'diurnal_phase_coherence']
TRACK_B = ['ns_a_as_decoupling', 'proxy_hop_inflation_iqr', 'has_ns_asn', 'has_tls']
PASSVM = ['domain_length', 'ip_count_mean', 'ttl_mean', 'asn_ratio', 'country_count', 'regional_spread']
HOLZ = ['ip_count_mean', 'asn_count', 'ttl_mean']
SETS = {'Baseline_9': BASE_9, 'FLUX_PHASE_19': BASE_9 + TRACK_A + TRACK_B,
        'PASSVM_HistGB_6': PASSVM, 'Holz_HistGB_3': HOLZ}


def apex(d):
    return '.'.join(str(d).split('.')[-2:])


def load(path, T):
    df = pd.read_csv(path)
    if 'T' in df.columns:
        T = int(df['T'].max()) if T is None else T
        df = df[df['T'] == T].copy()
    if 'observed' in df.columns:
        df = df[df['observed'] == 1].copy()
    df = df.reset_index(drop=True)
    df['apex'] = df['domain'].map(apex)
    df['domain_length'] = df['domain'].astype(str).str.len()
    df['asn_ratio'] = df['asn_count'] / np.maximum(df['ip_count_mean'], 1.0)
    df['regional_spread'] = df['country_count'] / np.maximum(df['ip_count_mean'], 1.0)
    df['has_ns_asn'] = (df['ns_a_as_decoupling'] > 0).astype(int)
    df['has_tls'] = (df['proxy_hop_inflation_iqr'] > 0).astype(int)
    df.loc[df['has_tls'] == 0, 'proxy_hop_inflation_iqr'] = np.nan
    return df


def cohort_masks(df):
    return {'Full_48h': np.ones(len(df), bool),
            'Rotating_Cohort': (df['total_unique_ips'] >= 2).values,
            'Hard_CDN_Mimicry': ((df['ttl_mean'] <= 600) & (df['ip_count_mean'] >= 2)).values,
            'MultiASN_Flux': (df['asn_count'] >= 2).values}


def fit(X, y):
    X = X.astype(float).copy()
    X[:, np.isnan(X).all(axis=0)] = 0.0
    return HistGradientBoostingClassifier(random_state=42).fit(X, y)


def score(m, X, y):
    X = X.astype(float)
    p = m.predict_proba(X)[:, 1]
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {'f1': float(f1_score(y, pred, zero_division=0)), 'auc': float(roc_auc_score(y, p)) if both else None,
            'pr_auc': float(average_precision_score(y, p)) if both else None,
            'fpr': float(100 * fp / max(fp + tn, 1)), 'tpr': float(100 * tp / max(tp + fn, 1)), 'n': int(len(y)),
            'n_mal': int(y.sum())}


def nb(diffs, n_tr, n_te):
    d = np.asarray(diffs, float)
    k = len(d)
    se = np.sqrt((1.0 / k + n_te / n_tr) * np.var(d, ddof=1))
    m = float(d.mean())
    if se == 0:
        return {'mean': m, 'lo': m, 'hi': m, 'p': 1.0}
    tc = stats.t.ppf(0.975, k - 1)
    return {'mean': m, 'lo': float(m - tc * se), 'hi': float(m + tc * se),
            'p': float(2 * (1 - stats.t.cdf(abs(m / se), k - 1)))}


STAGE1 = BASE_9 + TRACK_A


def cluster_boot(groups, fn, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([idx_by[g] for g in pick])
        v = fn(ix)
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def fresh_eval(A, Bf, n_boot=1000):
    y = Bf['label'].values
    g = Bf['apex'].values
    probs, out = {}, {}
    for sname, feats in SETS.items():
        m = fit(A[feats].values, A['label'].values)
        Xb = Bf[feats].values.astype(float)
        probs[sname] = m.predict_proba(Xb)[:, 1]
        r = score(m, Xb, y)
        p = probs[sname]

        def f1_at(ix, p=p):
            return f1_score(y[ix], (p[ix] >= 0.5).astype(int), zero_division=0)

        def auc_at(ix, p=p):
            return roc_auc_score(y[ix], p[ix]) if len(np.unique(y[ix])) == 2 else None
        r['f1_ci'] = cluster_boot(g, f1_at, n_boot)
        r['auc_ci'] = cluster_boot(g, auc_at, n_boot)
        out[sname] = r
    for key, a_, b_ in [('FP19_minus_PASSVM', 'FLUX_PHASE_19', 'PASSVM_HistGB_6'), ('FP19_minus_B9', 'FLUX_PHASE_19', 'Baseline_9')]:
        pa, pb = probs[a_], probs[b_]

        def df1(ix, pa=pa, pb=pb):
            return (f1_score(y[ix], (pa[ix] >= .5).astype(int), zero_division=0)
                    - f1_score(y[ix], (pb[ix] >= .5).astype(int), zero_division=0))

        def dauc(ix, pa=pa, pb=pb):
            return (roc_auc_score(y[ix], pa[ix]) - roc_auc_score(y[ix], pb[ix])) if len(np.unique(y[ix])) == 2 else None
        out[key] = {'f1': float(df1(np.arange(len(y)))), 'f1_ci': cluster_boot(g, df1, n_boot),
                    'auc': float(dauc(np.arange(len(y)))), 'auc_ci': cluster_boot(g, dauc, n_boot)}
    return out


def conformal_oot(A, Bf, alphas=(0.05, 0.10), seed=42):
    from sklearn.model_selection import GroupShuffleSplit
    tr, cal = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(A, A['label'], A['apex']))
    Atr, Acal = A.iloc[tr], A.iloc[cal]
    m = fit(Atr[STAGE1].values, Atr['label'].values)
    pc = m.predict_proba(Acal[STAGE1].values.astype(float))[:, 1]
    yc = Acal['label'].values
    pt = m.predict_proba(Bf[STAGE1].values.astype(float))[:, 1]
    yt = Bf['label'].values
    res = {}
    for alpha in alphas:
        s0, s1 = pc[yc == 0], 1.0 - pc[yc == 1]
        q0 = np.quantile(s0, min(1.0, (1 - alpha) * (1 + 1 / len(s0))), method='higher')
        q1 = np.quantile(s1, min(1.0, (1 - alpha) * (1 + 1 / len(s1))), method='higher')
        in0, in1 = pt <= q0, (1.0 - pt) <= q1
        single = (in0.astype(int) + in1.astype(int)) == 1
        acc = float(100 * (np.where(in1[single], 1, 0) == yt[single]).mean()) if single.any() else None
        res[str(alpha)] = {'singleton_pct': float(100 * single.mean()), 'stage1_acc_pct': acc,
                           'cov_benign_pct': float(100 * in0[yt == 0].mean()),
                           'cov_malicious_pct': float(100 * in1[yt == 1].mean()),
                           'n_cal': int(len(cal)), 'n_test': int(len(yt))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--train-T', type=int, default=None)
    ap.add_argument('--test-T', type=int, default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--label', default='', help='free-text description stored in the output')
    ap.add_argument('--horizons', default='', help='e.g. 1,6,12,48: repeat the fresh protocol per horizon')
    ap.add_argument('--n-boot', type=int, default=1000)
    a = ap.parse_args()
    W1, W2 = load(a.train, a.train_T), load(a.test, a.test_T)
    m1, m2 = cohort_masks(W1), cohort_masks(W2)

    fold_of_apex = {}
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=5).split(W1, W1['label'], W1['apex'])):
        for ap_ in W1['apex'].values[te]:
            fold_of_apex[ap_] = k
    W1['fold'] = W1['apex'].map(fold_of_apex)
    W2['fold'] = W2['apex'].map(fold_of_apex)
    w1_dom = set(W1['domain'])

    res = {'label': a.label, 'train': a.train, 'test': a.test,
           'n_train_domains': int(len(W1)), 'n_test_domains': int(len(W2)),
           'migration': {}, 'cohorts': {}}
    common = W1.merge(W2, on='domain', suffixes=('_1', '_2'))
    for lab in (0, 1):
        c = common[common['label_1'] == lab]
        r1 = c['total_unique_ips_1'] >= 2
        res['migration'][f'label{lab}'] = {
            'in_train': int((W1['label'] == lab).sum()), 'also_answering_in_test': int(len(c)),
            'rotating_train': int(r1.sum()),
            'rotating_train_and_test': int((r1 & (c['total_unique_ips_2'] >= 2)).sum()),
            'same_ip_set_size': int((c['total_unique_ips_1'] == c['total_unique_ips_2']).sum())}

    for cname in m1:
        A, B = W1[m1[cname]], W2[m2[cname]]
        cres = {'n_train': int(len(A)), 'n_test': int(len(B)), 'n_test_mal': int(B['label'].sum())}
        for sname, feats in SETS.items():
            within, cross, ntr, nte = [], [], [], []
            for k in range(5):
                tr = A[A['fold'] != k]
                tw = A[A['fold'] == k]
                tc = B[B['fold'] == k]
                if tc['label'].nunique() < 2 or tw['label'].nunique() < 2:
                    continue
                m = fit(tr[feats].values, tr['label'].values)
                within.append(score(m, tw[feats].values, tw['label'].values))
                cross.append(score(m, tc[feats].values, tc['label'].values))
                ntr.append(len(tr)); nte.append(len(tc))
            if not within:
                g = {'folds': 0}
            else:
                g = {'within': {k: float(np.mean([r[k] for r in within])) for k in ('f1', 'auc', 'pr_auc', 'fpr', 'tpr')},
                     'cross': {k: float(np.mean([r[k] for r in cross])) for k in ('f1', 'auc', 'pr_auc', 'fpr', 'tpr')},
                     'folds': len(within)}
            if len(within) >= 3:
                g['f1_cross_minus_within'] = nb([c['f1'] - w['f1'] for c, w in zip(cross, within)], np.mean(ntr), np.mean(nte))
                g['auc_cross_minus_within'] = nb([c['auc'] - w['auc'] for c, w in zip(cross, within)], np.mean(ntr), np.mean(nte))
            m = fit(A[feats].values, A['label'].values)
            same = B[B['domain'].isin(w1_dom)]
            entry = {'grouped': g}
            if same['label'].nunique() == 2:
                entry['same'] = score(m, same[feats].values, same['label'].values)
            cres[sname] = entry
            if g['folds']:
                print(f"{cname:17s} {sname:16s} within F1 {g['within']['f1']:.3f} -> cross {g['cross']['f1']:.3f} | "
                      f"AUC {g['within']['auc']:.3f} -> {g['cross']['auc']:.3f}"
                      + (f" | same F1 {entry['same']['f1']:.3f}" if 'same' in entry else ''), flush=True)
        fresh = B[~B['apex'].isin(set(W1['apex']))]
        cres['n_fresh'] = int(len(fresh))
        cres['n_fresh_mal'] = int(fresh['label'].sum())
        if len(fresh) and fresh['label'].nunique() == 2 and fresh['label'].sum() >= 10 and (fresh['label'] == 0).sum() >= 10:
            cres['fresh'] = fresh_eval(A, fresh, a.n_boot)
            if cname in ('Full_48h', 'Rotating_Cohort'):
                cres['fresh_conformal'] = conformal_oot(A, fresh)
            fr = cres['fresh']
            print(f"{cname:17s} FRESH n={len(fresh)} (mal {int(fresh['label'].sum())}): "
                  + ' '.join(f"{s.split('_')[0]}={fr[s]['f1']:.3f}/{fr[s]['auc']:.3f}" for s in SETS)
                  + f" | C19-PASSVM F1 {fr['FP19_minus_PASSVM']['f1']:+.3f} {fr['FP19_minus_PASSVM']['f1_ci']}", flush=True)
            if 'fresh_conformal' in cres:
                cc = cres['fresh_conformal']['0.05']
                print(f"{'':17s} gate a=0.05: decided {cc['singleton_pct']:.1f}% acc {cc['stage1_acc_pct']}"
                      f" cov ben {cc['cov_benign_pct']:.1f} mal {cc['cov_malicious_pct']:.1f}", flush=True)
        res['cohorts'][cname] = cres

    if a.horizons:
        res['fresh_by_T'] = {}
        for T in [int(t) for t in a.horizons.split(',')]:
            A1, B1 = load(a.train, T), load(a.test, T)
            Bf = B1[~B1['apex'].isin(set(A1['apex']))]
            res['fresh_by_T'][str(T)] = {}
            for cname, mk in cohort_masks(load(a.train, None)).items():
                keep1 = set(load(a.train, None)[mk]['domain'])
                full2 = load(a.test, None)
                keep2 = set(full2[cohort_masks(full2)[cname]]['domain'])
                AA, BB = A1[A1['domain'].isin(keep1)], Bf[Bf['domain'].isin(keep2)]
                if BB['label'].nunique() < 2:
                    continue
                res['fresh_by_T'][str(T)][cname] = fresh_eval(AA, BB, n_boot=200)
            print(f"T={T}: " + ' '.join(f"{c.split('_')[0]} C19 {v['FLUX_PHASE_19']['f1']:.3f} PASSVM {v['PASSVM_HistGB_6']['f1']:.3f}"
                                        for c, v in res['fresh_by_T'][str(T)].items()), flush=True)
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
