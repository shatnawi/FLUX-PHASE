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
SETS = [('Baseline_9', BASE_9), ('Stage1_15', BASE_9 + TRACK_A), ('FLUX_PHASE_19', BASE_9 + TRACK_A + TRACK_B),
        ('PASSVM_HistGB_6', PASSVM), ('Holz_HistGB_3', HOLZ)]
CONF_S1 = ['ttl_mean', 'ip_count_mean', 'total_unique_ips', 'asn_count', 'country_count', 'ip_growth_ratio',
           'domain_lex_entropy', 'cname_chain_depth', 'eyeball_asn_ratio'] + TRACK_A
CONF_S2 = CONF_S1 + ['ns_a_as_decoupling', 'proxy_hop_inflation_iqr_raw']


def apex(d):
    return '.'.join(str(d).split('.')[-2:])


def prep(df):
    df = df.copy()
    df['apex'] = df['domain'].map(apex)
    df['domain_length'] = df['domain'].astype(str).str.len()
    df['asn_ratio'] = df['asn_count'] / np.maximum(df['ip_count_mean'], 1.0)
    df['regional_spread'] = df['country_count'] / np.maximum(df['ip_count_mean'], 1.0)
    df['has_ns_asn'] = (df['ns_a_as_decoupling'] > 0).astype(int)
    df['has_tls'] = (df['proxy_hop_inflation_iqr'] > 0).astype(int)
    df['proxy_hop_inflation_iqr_raw'] = df['proxy_hop_inflation_iqr']
    df.loc[df['has_tls'] == 0, 'proxy_hop_inflation_iqr'] = np.nan
    return df


def cohort_index(base):
    return {'Full_48h': base.index,
            'Rotating_Cohort': base.index[base['total_unique_ips'] >= 2],
            'Hard_CDN_Mimicry': base.index[(base['ttl_mean'] <= 600) & (base['ip_count_mean'] >= 2)],
            'MultiASN_Flux': base.index[base['asn_count'] >= 2]}


def eval_cv(df, feats):
    X, y, g = df[feats].values.astype(float), df['label'].values, df['apex'].values
    allnan = np.isnan(X).all(axis=0)
    X[:, allnan] = 0.0
    r = {k: [] for k in ('f1', 'auc', 'pr', 'fpr', 'ntr', 'nte')}
    for tr, te in StratifiedGroupKFold(n_splits=5).split(X, y, g):
        clf = HistGradientBoostingClassifier(random_state=42).fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
        r['f1'].append(f1_score(y[te], pred, zero_division=0)); r['auc'].append(roc_auc_score(y[te], p))
        r['pr'].append(average_precision_score(y[te], p)); r['fpr'].append(100.0 * fp / max(fp + tn, 1))
        r['ntr'].append(len(tr)); r['nte'].append(len(te))
    return {'f1_mean': float(np.mean(r['f1'])), 'f1_sd': float(np.std(r['f1'], ddof=1)),
            'auc_mean': float(np.mean(r['auc'])), 'pr_auc_mean': float(np.mean(r['pr'])),
            'fpr_mean': float(np.mean(r['fpr'])), 'fold_f1s': [float(x) for x in r['f1']],
            'fold_aucs': [float(x) for x in r['auc']],
            'n_tr': float(np.mean(r['ntr'])), 'n_te': float(np.mean(r['nte']))}


def nb(a, b, n_tr, n_te):
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    se = np.sqrt((1.0 / k + n_te / n_tr) * np.var(d, ddof=1))
    mean = float(d.mean())
    tcrit = stats.t.ppf(0.975, df=k - 1)
    if se == 0:
        return {'mean': mean, 'lo': mean, 'hi': mean, 'p': 1.0, 'folds_pos': int((d > 0).sum())}
    t = mean / se
    return {'mean': mean, 'lo': float(mean - tcrit * se), 'hi': float(mean + tcrit * se),
            'p': float(2 * (1 - stats.t.cdf(abs(t), df=k - 1))), 'folds_pos': int((d > 0).sum())}


def holm(ps):
    keys = sorted(ps, key=lambda k: ps[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def conformal(df, alpha=0.05):
    X1, X2 = df[CONF_S1].values.astype(float), df[CONF_S2].values.astype(float)
    X1[:, np.isnan(X1).all(axis=0)] = 0.0
    X2[:, np.isnan(X2).all(axis=0)] = 0.0
    y, g = df['label'].values, df['apex'].values
    acc = {k: [] for k in ('esc', 'single', 'acc', 'cov0', 'cov1')}
    final = np.zeros(len(df))
    for tr, te in StratifiedGroupKFold(n_splits=5).split(X1, y, g):
        perm = np.random.RandomState(42).permutation(len(tr))
        cut = int(0.8 * len(tr))
        ptr, cal = tr[perm[:cut]], tr[perm[cut:]]
        m1 = HistGradientBoostingClassifier(random_state=42).fit(X1[ptr], y[ptr])
        pc, pt = m1.predict_proba(X1[cal])[:, 1], m1.predict_proba(X1[te])[:, 1]
        s0, s1 = pc[y[cal] == 0], 1.0 - pc[y[cal] == 1]
        q0 = np.quantile(s0, min(1.0, (1 - alpha) * (1 + 1 / max(len(s0), 1))))
        q1 = np.quantile(s1, min(1.0, (1 - alpha) * (1 + 1 / max(len(s1), 1))))
        in0, in1 = pt <= q0, (1.0 - pt) <= q1
        size = in0.astype(int) + in1.astype(int)
        amb = size != 1
        m2 = HistGradientBoostingClassifier(random_state=42).fit(X2[tr], y[tr])
        final[te] = np.where(amb, m2.predict_proba(X2[te])[:, 1], pt)
        acc['esc'].append(100 * amb.mean()); acc['single'].append(100 * (size == 1).mean())
        if (~amb).any():
            acc['acc'].append(100 * (np.where(in1[~amb], 1, 0) == y[te][~amb]).mean())
        acc['cov0'].append(100 * in0[y[te] == 0].mean()); acc['cov1'].append(100 * in1[y[te] == 1].mean())
    pred = (final >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {'alpha': alpha, 'singleton_pct': float(np.mean(acc['single'])), 'escalation_pct': float(np.mean(acc['esc'])),
            'stage1_acc_pct': float(np.mean(acc['acc'])), 'cov_benign_pct': float(np.mean(acc['cov0'])),
            'cov_malicious_pct': float(np.mean(acc['cov1'])), 'overall_f1': float(f1_score(y, pred)),
            'overall_fpr_pct': float(100 * fp / (fp + tn))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--horizon-csv', required=True)
    ap.add_argument('--csv', required=True, help='48-hour table (defines cohorts and row order)')
    ap.add_argument('--out', default='results/horizon_eval.json')
    ap.add_argument('--cohorts', default='Full_48h,Rotating_Cohort,Hard_CDN_Mimicry,MultiASN_Flux')
    ap.add_argument('--no-conformal', action='store_true')
    ap.add_argument('--cohorts-from-horizon', action='store_true',
                    help='define cohorts from the longest horizon of --horizon-csv (use with repaired features)')
    a = ap.parse_args()

    base = pd.read_csv(a.csv)
    H = pd.read_csv(a.horizon_csv)
    horizons = sorted(H['T'].unique())
    Tmax = max(horizons)
    order = {d: i for i, d in enumerate(base['domain'])}
    by_T = {}
    for T in horizons:
        h = H[H['T'] == T].copy()
        h['_o'] = h['domain'].map(order)
        h = h.sort_values('_o').reset_index(drop=True)
        assert (h['domain'].values == base['domain'].values).all()
        by_T[int(T)] = prep(h)
    cidx = cohort_index(by_T[Tmax] if a.cohorts_from_horizon else base)
    want = a.cohorts.split(',')

    res = {'horizons': [int(t) for t in horizons], 'cohorts': {}, 'conformal': {},
           'cohort_sizes': {c: {'n': int(len(cidx[c])), 'malicious': int(base.loc[cidx[c], 'label'].sum())} for c in want},
           'rounds_with_answers_mean': {int(T): float(by_T[T]['rounds_with_answers'].mean()) for T in horizons}}
    for c in want:
        cres = {int(T): {} for T in horizons}
        for T in horizons:
            df = by_T[T].loc[cidx[c]]
            for s, f in SETS:
                cres[T][s] = eval_cv(df, f)
            print(f"{c:18s} T={T:2d}: " + ' '.join(f"{s.split('_')[0]}={cres[T][s]['f1_mean']:.3f}/{cres[T][s]['auc_mean']:.3f}"
                                                for s, _ in SETS), flush=True)
        tests = {}
        for s, _ in SETS:
            ref = cres[Tmax][s]
            ps = {}
            for T in horizons:
                if T == Tmax:
                    continue
                t = nb(cres[T][s]['fold_f1s'], ref['fold_f1s'], ref['n_tr'], ref['n_te'])
                tests[f'{s}_T{T}_minus_T{Tmax}'] = t
                ps[f'{s}_T{T}_minus_T{Tmax}'] = t['p']
            for k, v in holm(ps).items():
                tests[k]['p_holm'] = v
        for T in horizons:
            r = cres[T]['FLUX_PHASE_19']
            tests[f'FP19_minus_PASSVM_T{T}'] = nb(r['fold_f1s'], cres[T]['PASSVM_HistGB_6']['fold_f1s'], r['n_tr'], r['n_te'])
            tests[f'FP19_minus_B9_T{T}'] = nb(r['fold_f1s'], cres[T]['Baseline_9']['fold_f1s'], r['n_tr'], r['n_te'])
            tests[f'B9_minus_PASSVM_T{T}'] = nb(cres[T]['Baseline_9']['fold_f1s'], cres[T]['PASSVM_HistGB_6']['fold_f1s'], r['n_tr'], r['n_te'])
        res['cohorts'][c] = {'by_T': {str(T): v for T, v in cres.items()}, 'tests': tests}
        if not a.no_conformal and c in ('Full_48h', 'Rotating_Cohort'):
            res['conformal'][c] = {str(T): conformal(by_T[T].loc[cidx[c]]) for T in horizons}
            print(f"{c} conformal: " + ' '.join(f"T{T}={res['conformal'][c][str(T)]['singleton_pct']:.1f}%/"
                                                 f"{res['conformal'][c][str(T)]['stage1_acc_pct']:.1f}%" for T in horizons), flush=True)
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
