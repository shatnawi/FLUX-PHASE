import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_oot_final as R

SETS = ['FLUX_PHASE_19', 'FLUX_PHASE_cert_21', 'PASSVM_HistGB_6', 'Baseline_9']
SETS_A = ['FLUX_PHASE_19', 'PASSVM_HistGB_6', 'Baseline_9']
FRACS = (0, 1, 2, 5, 10, 25, 50)
PROV = {13335: 'Cloudflare', 16509: 'Amazon', 47583: 'Hostinger', 31034: 'Aruba', 15169: 'Google', 63949: 'Linode',
        46844: 'Sharktech', 24940: 'Hetzner', 16276: 'OVH', 54113: 'Fastly', 20940: 'Akamai'}


def log(*a):
    print(*a, flush=True)


def learning_curve(A, B, repeats):
    ap = np.array(sorted(B['apex'].unique()))
    n_ap = len(ap)
    yA, yB, apB = A['label'].values, B['label'].values, B['apex'].values
    XA = {s: R.mat(A, R.SETS[s]) for s in SETS_A}
    XB = {s: R.mat(B, R.SETS[s]) for s in SETS_A}
    base = {s: R.fit(XA[s], yA) for s in SETS_A}
    res = {f'{c}|k{k}|{s}': [] for c in ('run1_plus', 'local_only') for k in FRACS for s in SETS_A}
    nlab = {k: [] for k in FRACS}
    t0 = time.time()
    for r in range(repeats):
        rng = np.random.RandomState(1000 + r)
        perm = rng.permutation(ap)
        pool, test = perm[: n_ap // 2], perm[n_ap // 2:]
        order = rng.permutation(pool)
        te = np.isin(apB, test)
        for k in FRACS:
            lab = np.isin(apB, order[: int(round(k / 100 * n_ap))])
            nlab[k].append(int(lab.sum()))
            for s in SETS_A:
                if k == 0:
                    m = base[s]
                else:
                    m = R.fit(np.vstack([XA[s], XB[s][lab]]), np.concatenate([yA, yB[lab]]))
                res[f'run1_plus|k{k}|{s}'].append(R.metrics(yB[te], m.predict_proba(XB[s][te])[:, 1]))
                if k > 0 and min((yB[lab] == 0).sum(), (yB[lab] == 1).sum()) >= 5:
                    ml = R.fit(XB[s][lab], yB[lab])
                    res[f'local_only|k{k}|{s}'].append(R.metrics(yB[te], ml.predict_proba(XB[s][te])[:, 1]))
        log(f'  A repeat {r + 1}/{repeats} ({time.time() - t0:.0f}s)')
    out = {'n_labelled_mean': {k: float(np.mean(v)) for k, v in nlab.items()}}
    for key, rows in res.items():
        if rows:
            out[key] = {m: R.pct([x[m] for x in rows]) for m in ('auc', 'f1', 'fpr', 'tpr')}
            out[key]['repeats'] = len(rows)
    return out


def rank_norm(df, feats):
    d = df.copy()
    for f in feats:
        d[f] = d[f].rank(pct=True, na_option='keep')
    return d


def zero_shot(A, B, feats, n_boot, wA=None):
    m = R.fit(R.mat(A, feats), A['label'].values, wA)
    p = m.predict_proba(R.mat(B, feats))[:, 1]
    y, g = B['label'].values, B['apex'].values
    r = R.metrics(y, p)
    r['auc_ci'] = R.boot(g, lambda ix: R._auc(y, p, ix), n_boot)
    return r, p


def adaptation(A, B, n_boot):
    out = {}
    allf = sorted(set(sum((R.SETS[s] for s in SETS), [])))
    ks = {f: float(stats.ks_2samp(A[f].dropna(), B[f].dropna()).statistic) for f in allf
          if A[f].notna().sum() > 10 and B[f].notna().sum() > 10}
    out['ks_shift'] = dict(sorted(ks.items(), key=lambda kv: -kv[1]))
    An, Bn = rank_norm(A, allf), rank_norm(B, allf)
    D = pd.concat([A[allf], B[allf]], ignore_index=True)
    dl = np.r_[np.zeros(len(A)), np.ones(len(B))]
    pdom = np.zeros(len(D))
    for tr, te in StratifiedGroupKFold(n_splits=5).split(D, dl, np.r_[A['apex'].values, B['apex'].values]):
        pdom[te] = R.fit(D.values[tr].astype(float), dl[tr]).predict_proba(D.values[te].astype(float))[:, 1]
    from sklearn.metrics import roc_auc_score
    out['domain_classifier_auc'] = float(roc_auc_score(dl, pdom))
    pa = np.clip(pdom[: len(A)], 0.01, 0.99)
    w = (pa / (1 - pa)) * (len(A) / len(B))
    w = np.clip(w / w.mean(), 0.05, 20)
    out['importance_weight_ess'] = float(w.sum() ** 2 / (w ** 2).sum())
    for s in SETS:
        f = R.SETS[s]
        nt = [x for x in f if x != 'ttl_mean']
        v = {'base': zero_shot(A, B, f, n_boot)[0], 'no_ttl': zero_shot(A, B, nt, n_boot)[0],
             'rank_norm': zero_shot(An, Bn, f, n_boot)[0], 'rank_norm_no_ttl': zero_shot(An, Bn, nt, n_boot)[0],
             'importance_weighted': zero_shot(A, B, f, n_boot, w)[0],
             'importance_weighted_no_ttl': zero_shot(A, B, nt, n_boot, w)[0]}
        for thr in (0.2, 0.3, 0.4):
            keep = [x for x in f if ks.get(x, 0) <= thr]
            if keep:
                v[f'drop_ks_gt_{thr}'] = zero_shot(A, B, keep, n_boot)[0]
                v[f'drop_ks_gt_{thr}']['features_kept'] = keep
        out[s] = v
        log(f'  B {s}: ' + ' '.join(f"{k}={x['auc']:.3f}" for k, x in v.items()))
    return out


def dominant_asn(path, patch):
    cnt = defaultdict(Counter)
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            ev = json.loads(line)
            for x in ev['snapshot'].get('ips', []):
                asn = x.get('asn')
                if asn in (0, None) and x['ip'] in patch:
                    asn = patch[x['ip']]['asn']
                if asn not in (0, None):
                    cnt[ev['domain']][asn] += 1
    return {d: c.most_common(1)[0][0] for d, c in cnt.items() if c}


def provider(B, ckpt, patch_path):
    patch = json.load(open(patch_path))['results']
    B = B.copy()
    B['dom_asn'] = B['domain'].map(dominant_asn(ckpt, patch)).fillna(-1).astype(int)
    return provider_tables(B)


def provider_tables(B):
    tab = B.groupby('dom_asn')['label'].agg(['size', 'sum']).sort_values('size', ascending=False).head(12)
    out = {'top_providers': {PROV.get(int(k), str(k)): {'n': int(v['size']), 'malicious': int(v['sum'])}
                             for k, v in tab.iterrows()}}
    for cname, cdf in (('Full', B), ('Rotating', B[B['total_unique_ips'] >= 2])):
        g = cdf.groupby('dom_asn')['label'].agg(['size', 'mean'])
        mal_only = [int(x) for x in g[(g['size'] >= 30) & (g['mean'] >= 0.9)].index]
        variants = {'without_malicious_only_providers': cdf[~cdf['dom_asn'].isin(mal_only)]}
        for asn in (13335, 16509):
            sub = cdf[cdf['dom_asn'] == asn]
            if sub['label'].sum() >= 25 and (sub['label'] == 0).sum() >= 25:
                variants[f'same_provider_{PROV[asn]}'] = sub
        res = {'malicious_only_providers': [PROV.get(x, str(x)) for x in mal_only]}
        for vn, vdf in variants.items():
            vdf = vdf.reset_index(drop=True)
            r = {'n': int(len(vdf)), 'malicious': int(vdf['label'].sum())}
            for s in SETS:
                r[s] = R.cv(vdf, R.SETS[s])
            for met in ('auc', 'f1'):
                r[f'FP19_minus_PASSVM_{met}'] = R.nb(np.subtract(r['FLUX_PHASE_19'][f'fold_{met}'],
                                                                 r['PASSVM_HistGB_6'][f'fold_{met}']),
                                                     r['FLUX_PHASE_19']['n_tr'], r['FLUX_PHASE_19']['n_te'])
            res[vn] = r
            log(f"  C {cname:8s} {vn:34s} n={r['n']:4d} mal={r['malicious']:4d} "
                + ' '.join(f"{s.split('_')[0]}{'c' if 'cert' in s else ''}={r[s]['auc_mean']:.3f}" for s in SETS)
                + f" | FP-PV auc {r['FP19_minus_PASSVM_auc']['mean']:+.3f} p={r['FP19_minus_PASSVM_auc']['p']:.3f}")
        out[cname] = res
    return out


def provider_holdout(B, n_boot=1000, min_n=10, seed=42):
    from sklearn.metrics import roc_auc_score
    B = B.reset_index(drop=True)
    size = B['dom_asn'].value_counts()
    grp = B['dom_asn'].where(B['dom_asn'].map(size) >= min_n, -2).values
    y = B['label'].values
    folds = list(StratifiedGroupKFold(n_splits=5).split(B, y, grp))
    P = {}
    for s in SETS:
        X = R.mat(B, R.SETS[s])
        p = np.zeros(len(B))
        for tr, te in folds:
            p[te] = R.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        P[s] = p
    out = {'n': int(len(B)), 'malicious': int(y.sum()), 'groups': int(len(set(grp))),
           'largest_groups': {PROV.get(int(k), str(k)): int(v) for k, v in pd.Series(grp).value_counts().head(8).items()}}
    rng = np.random.RandomState(seed)
    ug = np.unique(grp)
    idx = {g: np.where(grp == g)[0] for g in ug}
    for s in SETS:
        out[s] = {'auc': float(roc_auc_score(y, P[s]))}
    for key, a_, b_ in (('FP19_minus_PASSVM', 'FLUX_PHASE_19', 'PASSVM_HistGB_6'),
                        ('FP19_minus_B9', 'FLUX_PHASE_19', 'Baseline_9'),
                        ('FPcert21_minus_FP19', 'FLUX_PHASE_cert_21', 'FLUX_PHASE_19')):
        d = []
        for _ in range(n_boot):
            ix = np.concatenate([idx[g] for g in rng.choice(ug, size=len(ug), replace=True)])
            if len(np.unique(y[ix])) == 2:
                d.append(roc_auc_score(y[ix], P[a_][ix]) - roc_auc_score(y[ix], P[b_][ix]))
        out[key] = {'diff': out[a_]['auc'] - out[b_]['auc'],
                    'ci': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    log('  E provider-held-out: ' + ' '.join(f"{s.split('_')[0]}{'c' if 'cert' in s else ''}={out[s]['auc']:.3f}" for s in SETS)
        + f" | FP-PV {out['FP19_minus_PASSVM']['diff']:+.3f} {np.round(out['FP19_minus_PASSVM']['ci'], 3).tolist()}")
    return out


def cert_test(B):
    r = {s: R.cv(B, R.SETS[s]) for s in ('FLUX_PHASE_19', 'FLUX_PHASE_cert_21')}
    out = {s: {'auc': r[s]['auc_mean'], 'f1': r[s]['f1_mean']} for s in r}
    for met in ('auc', 'f1'):
        out[f'cert_minus_FP19_{met}'] = R.nb(np.subtract(r['FLUX_PHASE_cert_21'][f'fold_{met}'],
                                                         r['FLUX_PHASE_19'][f'fold_{met}']),
                                             r['FLUX_PHASE_19']['n_tr'], r['FLUX_PHASE_19']['n_te'])
    log(f"  F cert: FP19 {out['FLUX_PHASE_19']['auc']:.3f}/{out['FLUX_PHASE_19']['f1']:.3f} "
        f"FP21 {out['FLUX_PHASE_cert_21']['auc']:.3f}/{out['FLUX_PHASE_cert_21']['f1']:.3f} "
        f"dAUC {out['cert_minus_FP19_auc']['mean']:+.3f} p={out['cert_minus_FP19_auc']['p']:.3f}")
    return out


def pooled(A, B):
    P = pd.concat([A.assign(coll=1), B.assign(coll=2)], ignore_index=True)
    y, g = P['label'].values, P['apex'].values
    strat = y * 2 + (P['coll'].values - 1)
    out = {}
    folds = list(StratifiedGroupKFold(n_splits=5).split(P, strat, g))
    for s in SETS:
        X = R.mat(P, R.SETS[s])
        rows = {'all': [], 'run1': [], 'run2': []}
        for tr, te in folds:
            p = R.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            rows['all'].append(R.metrics(y[te], p))
            for c in (1, 2):
                mk = P['coll'].values[te] == c
                rows[f'run{c}'].append(R.metrics(y[te][mk], p[mk]))
        out[s] = {k: {'auc': [x['auc'] for x in v], 'f1': [x['f1'] for x in v]} for k, v in rows.items()}
        out[s]['n_tr'] = float(np.mean([len(t) for t, _ in folds]))
        out[s]['n_te'] = float(np.mean([len(t) for _, t in folds]))
    for part in ('all', 'run1', 'run2'):
        for met in ('auc', 'f1'):
            out[f'FP19_minus_PASSVM_{part}_{met}'] = R.nb(
                np.subtract(out['FLUX_PHASE_19'][part][met], out['PASSVM_HistGB_6'][part][met]),
                out['FLUX_PHASE_19']['n_tr'], out['FLUX_PHASE_19']['n_te'])
    log('  D pooled: ' + ' '.join(f"{s.split('_')[0]}{'c' if 'cert' in s else ''} all={np.mean(out[s]['all']['auc']):.3f} "
                                  f"run2={np.mean(out[s]['run2']['auc']):.3f}" for s in SETS))
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ('--w1', '--w2', '--vt90', '--vt-benign', '--checkpoints', '--ip-patch', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--w1-checkpoints', default=None, help='run-1 checkpoints, for C/E/F on run 1')
    ap.add_argument('--w1-ip-patch', default=None)
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--only', default='ABCD')
    a = ap.parse_args()
    vt90 = set(pd.read_csv(a.vt90)['domain'])
    vb = pd.read_csv(a.vt_benign)
    drop = vt90 | set(vb.loc[vb['flagged'] == 1, 'domain'])
    A = R.horizon(a.w1, 48)
    B = R.horizon(a.w2, 48)
    B = B[~B['domain'].isin(drop)].reset_index(drop=True)
    log(f'run1 {len(A)} run2 {len(B)} ({int(B.label.sum())} malicious)')
    res = {'note': 'exploratory, not pre-registered'}
    if 'A' in a.only:
        res['learning_curve'] = learning_curve(A, B, a.repeats)
    if 'B' in a.only:
        res['adaptation'] = adaptation(A, B, a.n_boot)
    if any(x in a.only for x in 'CEF'):
        patch2 = json.load(open(a.ip_patch))['results']
        B2 = B.copy()
        B2['dom_asn'] = B2['domain'].map(dominant_asn(a.checkpoints, patch2)).fillna(-1).astype(int)
        A2 = None
        if a.w1_checkpoints:
            patch1 = json.load(open(a.w1_ip_patch))['results']
            A2 = A.copy()
            A2['dom_asn'] = A2['domain'].map(dominant_asn(a.w1_checkpoints, patch1)).fillna(-1).astype(int)
        for tag, T_ in (('run2', B2), ('run1', A2)):
            if T_ is None:
                continue
            log(f' collection {tag}')
            if 'C' in a.only:
                res.setdefault('provider', {})[tag] = provider_tables(T_)
            if 'E' in a.only:
                res.setdefault('provider_holdout', {})[tag] = provider_holdout(T_, a.n_boot)
            if 'F' in a.only:
                res.setdefault('cert', {})[tag] = cert_test(T_)
    if 'D' in a.only:
        res['pooled'] = pooled(A, B)
    with open(a.out, 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else float(o))
    log('wrote', a.out)


if __name__ == '__main__':
    main()
