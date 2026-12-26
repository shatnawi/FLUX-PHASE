import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

BASE_9 = ['ttl_mean', 'ip_count_mean', 'total_unique_ips', 'asn_count', 'country_count',
          'ip_growth_ratio', 'domain_lex_entropy', 'eyeball_asn_ratio', 'cname_chain_depth']
TRACK_A = ['idf_cidr', 'atme', 'tsd_centroid', 'tsd_hf_ratio', 'transition_spectral_gap', 'diurnal_phase_coherence']
TRACK_B = ['ns_a_as_decoupling', 'proxy_hop_inflation_iqr', 'has_ns_asn', 'has_tls']
CERT = ['cert_validity_days_mean', 'san_count_mean']
PASSVM = ['domain_length', 'ip_count_mean', 'ttl_mean', 'asn_ratio', 'country_count', 'regional_spread']
HOLZ = ['ip_count_mean', 'asn_count', 'ttl_mean']
SETS = {'Baseline_9': BASE_9, 'FLUX_PHASE_19': BASE_9 + TRACK_A + TRACK_B,
        'FLUX_PHASE_cert_21': BASE_9 + TRACK_A + TRACK_B + CERT,
        'PASSVM_HistGB_6': PASSVM, 'Holz_HistGB_3': HOLZ}
STAGE1 = BASE_9 + TRACK_A
FP, PV, B9, FC = 'FLUX_PHASE_19', 'PASSVM_HistGB_6', 'Baseline_9', 'FLUX_PHASE_cert_21'
CONTRASTS = [('FP19_minus_PASSVM', FP, PV), ('FP19_minus_B9', FP, B9), ('FPcert21_minus_FP19', FC, FP)]
FRACS = (0, 5, 10, 25)
ALPHAS = (0.05, 0.10)


def apex(d):
    return '.'.join(str(d).split('.')[-2:])


ROUND_DIGITS = None


def prep(df):
    df = df.copy().sort_values('domain').reset_index(drop=True)
    if ROUND_DIGITS is not None:
        num = [c for c in df.columns if c not in ('domain', 'label', 'T', 'observed') and df[c].dtype.kind == 'f']
        df[num] = df[num].round(ROUND_DIGITS)
    df['apex'] = df['domain'].map(apex)
    df['domain_length'] = df['domain'].astype(str).str.len()
    df['asn_ratio'] = df['asn_count'] / np.maximum(df['ip_count_mean'], 1.0)
    df['regional_spread'] = df['country_count'] / np.maximum(df['ip_count_mean'], 1.0)
    df['has_ns_asn'] = (df['ns_a_as_decoupling'] > 0).astype(int)
    df['has_tls'] = (df['proxy_hop_inflation_iqr'] > 0).astype(int)
    df.loc[df['has_tls'] == 0, 'proxy_hop_inflation_iqr'] = np.nan
    return df


def horizon(path, T):
    h = pd.read_csv(path)
    if 'T' in h.columns:
        h = h[h['T'] == T]
    return prep(h)


def mat(df, feats):
    X = df[feats].values.astype(float)
    return X


def fit(X, y, w=None):
    X = X.copy()
    X[:, np.isnan(X).all(axis=0)] = 0.0
    return HistGradientBoostingClassifier(random_state=42).fit(X, y, sample_weight=w)


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {'auc': float(roc_auc_score(y, p)) if both else None, 'f1': float(f1_score(y, pred, zero_division=0)),
            'pr_auc': float(average_precision_score(y, p)) if both else None,
            'fpr': float(100 * fp / max(fp + tn, 1)), 'tpr': float(100 * tp / max(tp + fn, 1)),
            'n': int(len(y)), 'n_mal': int(y.sum())}


def nb(diffs, n_tr, n_te):
    d = np.asarray(diffs, float)
    k = len(d)
    se = np.sqrt((1.0 / k + n_te / n_tr) * np.var(d, ddof=1))
    m = float(d.mean())
    if se == 0:
        return {'mean': m, 'lo': m, 'hi': m, 'p': 1.0, 'folds_pos': int((d > 0).sum())}
    tc = stats.t.ppf(0.975, k - 1)
    return {'mean': m, 'lo': float(m - tc * se), 'hi': float(m + tc * se),
            'p': float(2 * (1 - stats.t.cdf(abs(m / se), k - 1))), 'folds_pos': int((d > 0).sum())}


def holm(ps):
    keys = sorted(ps, key=lambda k: ps[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def pct(v):
    v = np.asarray([x for x in v if x is not None], float)
    return {'mean': float(v.mean()), 'p2_5': float(np.percentile(v, 2.5)), 'p97_5': float(np.percentile(v, 97.5))}


def cv(df, feats):
    X, y, g = mat(df, feats), df['label'].values, df['apex'].values
    X[:, np.isnan(X).all(axis=0)] = 0.0
    r = {k: [] for k in ('auc', 'f1', 'pr_auc', 'fpr')}
    ntr, nte = [], []
    for tr, te in StratifiedGroupKFold(n_splits=5).split(X, y, g):
        p = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        m = metrics(y[te], p)
        for k in r:
            r[k].append(m[k])
        ntr.append(len(tr)); nte.append(len(te))
    out = {f'{k}_mean': float(np.mean(v)) for k, v in r.items()}
    out.update({'fold_auc': r['auc'], 'fold_f1': r['f1'], 'n_tr': float(np.mean(ntr)), 'n_te': float(np.mean(nte)),
                'auc_sd': float(np.std(r['auc'], ddof=1)), 'f1_sd': float(np.std(r['f1'], ddof=1))})
    return out


def cohorts(ref):
    return {'Full': np.ones(len(ref), bool),
            'Rotating': (ref['total_unique_ips'] >= 2).values,
            'Non_rotating': (ref['total_unique_ips'] < 2).values}


def within(W2T, Tmax, log):
    ref = W2T[Tmax]
    coh = cohorts(ref)
    res = {'cohort_sizes': {c: {'n': int(m.sum()), 'malicious': int(ref['label'].values[m].sum())} for c, m in coh.items()},
           'by_T': {}}
    for T in sorted(W2T):
        res['by_T'][T] = {}
        for c, m in coh.items():
            df = W2T[T][m]
            r = {s: cv(df, f) for s, f in SETS.items()}
            tests = {}
            for key, a_, b_ in CONTRASTS:
                for met in ('auc', 'f1'):
                    tests[f'{key}_{met}'] = nb(np.subtract(r[a_][f'fold_{met}'], r[b_][f'fold_{met}']),
                                               r[a_]['n_tr'], r[a_]['n_te'])
            res['by_T'][T][c] = {'sets': r, 'tests': tests}
            log(f'  T={T:2d} {c:12s} ' + ' '.join(f"{s.split('_')[0]}{'c' if 'cert' in s else ''}="
                                               f"{r[s]['auc_mean']:.3f}/{r[s]['f1_mean']:.3f}" for s in SETS))
    prim = res['by_T'][Tmax]
    adj = holm({c: prim[c]['tests']['FP19_minus_PASSVM_auc']['p'] for c in coh})
    for c in coh:
        prim[c]['tests']['FP19_minus_PASSVM_auc']['p_holm'] = adj[c]
    obs = {}
    for c in coh:
        for s in SETS:
            for met in ('auc', 'f1'):
                ref_r = res['by_T'][Tmax][c]['sets'][s]
                ps, tt = {}, {}
                for T in sorted(W2T):
                    if T == Tmax:
                        continue
                    t = nb(np.subtract(res['by_T'][T][c]['sets'][s][f'fold_{met}'], ref_r[f'fold_{met}']),
                           ref_r['n_tr'], ref_r['n_te'])
                    tt[T], ps[T] = t, t['p']
                for T, v in holm(ps).items():
                    tt[T]['p_holm'] = v
                obs[f'{c}|{s}|{met}'] = tt
    res['time_vs_Tmax'] = obs
    return res


def boot(groups, fn, n_boot, seed=42):
    rng = np.random.RandomState(seed)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n_boot):
        ix = np.concatenate([idx[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        v = fn(ix)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def _auc(y, p, ix):
    return roc_auc_score(y[ix], p[ix]) if len(np.unique(y[ix])) == 2 else None


def _f1(y, p, ix):
    return f1_score(y[ix], (p[ix] >= 0.5).astype(int), zero_division=0)


def transfer(A, B, n_boot, drop=(), extra=None):
    y, g = B['label'].values, B['apex'].values
    probs, out = {}, {}
    for s, f in SETS.items():
        f = [x for x in f if x not in drop]
        m = fit(mat(A, f), A['label'].values)
        p = m.predict_proba(mat(B, f))[:, 1]
        probs[s] = p
        r = metrics(y, p)
        r['auc_ci'] = boot(g, lambda ix, p=p: _auc(y, p, ix), n_boot)
        r['f1_ci'] = boot(g, lambda ix, p=p: _f1(y, p, ix), n_boot)
        if extra is not None:
            r['vt90_tpr'] = float(100 * (m.predict_proba(mat(extra, f))[:, 1] >= 0.5).mean())
        out[s] = r
    for key, a_, b_ in CONTRASTS:
        pa, pb = probs[a_], probs[b_]
        out[key] = {'auc': float(_auc(y, pa, np.arange(len(y))) - _auc(y, pb, np.arange(len(y)))),
                    'auc_ci': boot(g, lambda ix, pa=pa, pb=pb: (_auc(y, pa, ix) - _auc(y, pb, ix))
                                   if len(np.unique(y[ix])) == 2 else None, n_boot),
                    'f1': float(_f1(y, pa, np.arange(len(y))) - _f1(y, pb, np.arange(len(y)))),
                    'f1_ci': boot(g, lambda ix, pa=pa, pb=pb: _f1(y, pa, ix) - _f1(y, pb, ix), n_boot)}
    return out


def splits(B, repeats):
    ap = np.array(sorted(B['apex'].unique()))
    n_ap = len(ap)
    out = []
    for r in range(repeats):
        rng = np.random.RandomState(1000 + r)
        perm = rng.permutation(ap)
        pool, test = perm[: n_ap // 2], perm[n_ap // 2:]
        order = rng.permutation(pool)
        draws = {k: set(order[: int(round(k / 100 * n_ap))]) for k in FRACS}
        out.append({'test': set(test), 'draws': draws})
    return out


def mondrian(pc, yc, pt, alpha):
    s0, s1 = pc[yc == 0], 1.0 - pc[yc == 1]
    q0 = np.quantile(s0, min(1.0, (1 - alpha) * (1 + 1 / len(s0))), method='higher')
    q1 = np.quantile(s1, min(1.0, (1 - alpha) * (1 + 1 / len(s1))), method='higher')
    return pt <= q0, (1.0 - pt) <= q1


def gate_stats(in0, in1, y):
    single = (in0.astype(int) + in1.astype(int)) == 1
    return {'decided_pct': float(100 * single.mean()),
            'acc_pct': float(100 * (np.where(in1[single], 1, 0) == y[single]).mean()) if single.any() else None,
            'cov_benign_pct': float(100 * in0[y == 0].mean()), 'cov_malicious_pct': float(100 * in1[y == 1].mean())}


def fewshot_and_gate(A, B, repeats, log):
    sp = splits(B, repeats)
    yA = A['label'].values
    base_models = {s: fit(mat(A, f), yA) for s, f in SETS.items()}
    XB = {s: mat(B, f) for s, f in SETS.items()}
    XA = {s: mat(A, f) for s, f in SETS.items()}
    yB, apB = B['label'].values, B['apex'].values
    fs = {w: {k: {s: [] for s in SETS} for k in FRACS} for w in (1, 5)}
    tr, cal = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(A, yA, A['apex']))
    Xs1A = mat(A, STAGE1)
    g_a = fit(Xs1A[tr], yA[tr])
    pc_a = g_a.predict_proba(Xs1A[cal])[:, 1]
    g_full = fit(Xs1A, yA)
    Xs1B = mat(B, STAGE1)
    gate = {f'{v}_{k}_{al}': [] for al in ALPHAS for v, ks in (('a_run1_cal', (0,)), ('b_recal', FRACS[1:]),
                                                                  ('c_half_split', FRACS[1:])) for k in ks}
    t0 = time.time()
    for r, s_ in enumerate(sp):
        te = np.isin(apB, list(s_['test']))
        yt = yB[te]
        for k in FRACS:
            lab = np.isin(apB, list(s_['draws'][k]))
            for w in (1, 5):
                if k == 0 and w == 5:
                    continue
                for s in SETS:
                    if k == 0:
                        m = base_models[s]
                    else:
                        X = np.vstack([XA[s], XB[s][lab]])
                        y = np.concatenate([yA, yB[lab]])
                        wt = np.concatenate([np.ones(len(yA)), np.full(lab.sum(), float(w))])
                        m = fit(X, y, wt)
                    met = metrics(yt, m.predict_proba(XB[s][te])[:, 1])
                    fs[w][k][s].append(met)
            if k == 0:
                for al in ALPHAS:
                    in0, in1 = mondrian(pc_a, yA[cal], g_a.predict_proba(Xs1B[te])[:, 1], al)
                    gate[f'a_run1_cal_0_{al}'].append(gate_stats(in0, in1, yt))
                continue
            pt_full = g_full.predict_proba(Xs1B[te])[:, 1]
            pc_b = g_full.predict_proba(Xs1B[lab])[:, 1]
            for al in ALPHAS:
                in0, in1 = mondrian(pc_b, yB[lab], pt_full, al)
                gate[f'b_recal_{k}_{al}'].append(gate_stats(in0, in1, yt))
            lab_ap = sorted(s_['draws'][k])
            hr = np.random.RandomState(2000 + r).permutation(lab_ap)
            h_tr, h_cal = set(hr[: len(hr) // 2]), set(hr[len(hr) // 2:])
            mtr, mcal = np.isin(apB, list(h_tr)), np.isin(apB, list(h_cal))
            if len(np.unique(yB[mcal])) < 2:
                continue
            g_c = fit(np.vstack([Xs1A, Xs1B[mtr]]), np.concatenate([yA, yB[mtr]]))
            pc_c = g_c.predict_proba(Xs1B[mcal])[:, 1]
            pt_c = g_c.predict_proba(Xs1B[te])[:, 1]
            for al in ALPHAS:
                in0, in1 = mondrian(pc_c, yB[mcal], pt_c, al)
                gate[f'c_half_split_{k}_{al}'].append(gate_stats(in0, in1, yt))
        log(f'  repeat {r + 1}/{repeats} done ({time.time() - t0:.0f}s)')
    few = {}
    for w in (1, 5):
        for k in FRACS:
            if k == 0 and w == 5:
                continue
            for s in SETS:
                rows = fs[w][k][s]
                d = {met: pct([x[met] for x in rows]) for met in ('auc', 'f1', 'fpr', 'pr_auc')}
                if k > 0:
                    d['auc_gain_vs_0'] = pct(np.subtract([x['auc'] for x in rows], [x['auc'] for x in fs[1][0][s]]))
                    d['f1_gain_vs_0'] = pct(np.subtract([x['f1'] for x in rows], [x['f1'] for x in fs[1][0][s]]))
                few[f'w{w}|k{k}|{s}'] = d
    gsum = {}
    for key, rows in gate.items():
        if rows:
            gsum[key] = {m: pct([x[m] for x in rows]) for m in rows[0]}
            gsum[key]['repeats'] = len(rows)
    n_test = [int(np.isin(apB, list(s_['test'])).sum()) for s_ in sp]
    n_lab = {k: [int(np.isin(apB, list(s_['draws'][k])).sum()) for s_ in sp] for k in FRACS}
    return {'fewshot': few, 'gate': gsum, 'n_test_mean': float(np.mean(n_test)),
            'n_labelled_mean': {k: float(np.mean(v)) for k, v in n_lab.items()}, 'n_apex_run2': int(B['apex'].nunique()),
            'gate_a_n_cal_run1': int(len(cal))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--w1', required=True, help='run-1 horizon table (or 48-hour table)')
    ap.add_argument('--w1-T', type=int, default=None, help='run-1 horizon (default: the run-2 longest horizon)')
    ap.add_argument('--w2', required=True, help='run-2 horizon table from build_horizon_features.py')
    ap.add_argument('--vt90', required=True)
    ap.add_argument('--vt-benign', required=True,
                    help='CSV: domain, status (ok / http_400 / error), flagged (0/1) for every run-2 benign control')
    ap.add_argument('--w1-sources', default=None, help='CSV: domain, source for run 1 (optional)')
    ap.add_argument('--w1-old-source', default='2024_corpus',
                    help='source value(s) of the 2024 corpus in --w1-sources; a comma list excludes several sources')
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--skip', default='', help='comma list of analyses to skip (1,2,3,4) for testing')
    ap.add_argument('--round-features', type=int, default=None,
                    help='round every float feature to this many decimals before modelling (correction: 9)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    global ROUND_DIGITS
    ROUND_DIGITS = a.round_features
    skip = set(a.skip.split(',')) if a.skip else set()
    logs = []

    def log(msg):
        print(msg, flush=True)
        logs.append(msg)

    H2 = pd.read_csv(a.w2)
    horizons = sorted(int(t) for t in H2['T'].unique())
    Tmax = max(horizons)
    w1T = a.w1_T or Tmax
    vt90 = set(pd.read_csv(a.vt90)['domain'])
    vb = pd.read_csv(a.vt_benign)
    flagged = set(vb.loc[vb['flagged'] == 1, 'domain'])
    unchecked = set(vb.loc[vb['status'] != 'ok', 'domain'])
    W2 = {T: prep(H2[H2['T'] == T]) for T in horizons}
    ref = W2[Tmax]
    bad_ben = set(ref.loc[(ref['label'] == 1) & ref['domain'].isin(flagged), 'domain'])
    assert not bad_ben, 'VT-flagged list contains malicious-labelled domains'
    keep = ~ref['domain'].isin(vt90 | flagged)
    data = {'run2_domains': int(len(ref)), 'run2_label_counts': {int(k): int(v) for k, v in ref['label'].value_counts().items()},
            'excluded_vt90': int(ref['domain'].isin(vt90).sum()), 'excluded_vt_flagged_benign': int(ref['domain'].isin(flagged).sum()),
            'benign_unchecked_kept': int(ref['domain'].isin(unchecked).sum()), 'Tmax': Tmax, 'horizons': horizons,
            'run1_T': w1T}
    W2k = {T: d[keep.values].reset_index(drop=True) for T, d in W2.items()}
    B = W2k[Tmax]
    data['analysed'] = {'n': int(len(B)), 'malicious': int(B['label'].sum()), 'apexes': int(B['apex'].nunique())}
    A = horizon(a.w1, w1T)
    if 'observed' in A.columns:
        A = A[A['observed'] == 1].reset_index(drop=True)
    data['run1'] = {'n': int(len(A)), 'malicious': int(A['label'].sum())}
    overlap = int(B['apex'].isin(set(A['apex'])).sum())
    data['run2_apexes_seen_in_run1'] = overlap
    log(json.dumps(data))
    res = {'data': data, 'round_features': a.round_features}

    if '1' not in skip:
        log('analyses 1-2: within run 2')
        res['within_run2'] = within(W2k, Tmax, log)
        inc = W2[Tmax][~W2[Tmax]['domain'].isin(flagged)].reset_index(drop=True)
        res['within_run2_with_vt90'] = {s: cv(inc, f) for s, f in SETS.items()}
        drop_u = B[~B['domain'].isin(unchecked)].reset_index(drop=True)
        r = {s: cv(drop_u, f) for s, f in SETS.items()}
        r['FP19_minus_PASSVM_auc'] = nb(np.subtract(r[FP]['fold_auc'], r[PV]['fold_auc']), r[FP]['n_tr'], r[FP]['n_te'])
        res['within_run2_drop_unchecked_benign'] = r
    if '3' not in skip:
        log('analysis 3: zero-shot transfer')
        V = W2[Tmax][W2[Tmax]['domain'].isin(vt90)].reset_index(drop=True)
        z = {'all_run1': transfer(A, B, a.n_boot, extra=V),
             'no_ttl_mean': transfer(A, B, a.n_boot, drop=('ttl_mean',)),
             'drop_unchecked_benign': transfer(A, B[~B['domain'].isin(unchecked)].reset_index(drop=True), a.n_boot)}
        if a.w1_sources:
            src = pd.read_csv(a.w1_sources).set_index('domain')['source']
            old = set(a.w1_old_source.split(','))
            cur = A[(A['label'] == 0) | (~A['domain'].map(src).isin(old))].reset_index(drop=True)
            z['run1_current_feeds_only'] = transfer(cur, B, a.n_boot)
            z['run1_current_feeds_only']['n_train'] = int(len(cur))
            z['run1_current_feeds_only']['n_train_malicious'] = int(cur['label'].sum())
            z['run1_current_feeds_only']['excluded_sources'] = sorted(old)
        else:
            z['run1_current_feeds_only'] = 'not run: --w1-sources not given'
        res['zero_shot'] = z
        for k in ('all_run1', 'no_ttl_mean'):
            log(f'  {k}: ' + ' '.join(f"{s.split('_')[0]}{'c' if 'cert' in s else ''}={z[k][s]['auc']:.3f}/{z[k][s]['f1']:.3f}"
                                      for s in SETS))
    if '4' not in skip:
        log('analyses 4-5: few-shot adaptation and gate')
        res['fewshot_gate'] = fewshot_and_gate(A, B, a.repeats, log)

    res['log'] = logs
    with open(a.out, 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else float(o))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
