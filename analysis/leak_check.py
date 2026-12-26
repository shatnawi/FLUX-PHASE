import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SKIP = {'domain', 'label', 'T', 'observed', 'rounds_with_answers'}


def load(path, T):
    d = pd.read_csv(path)
    if T is not None and 'T' in d.columns:
        d = d[d['T'] == T]
    return d.reset_index(drop=True)


def residue(x, digits):
    x = x[np.isfinite(x)]
    r = np.round(x, digits)
    m = (x != r) & (np.abs(x - r) < 1e-12)
    return int(m.sum()), sorted({float(v) for v in x[m]})[:10]


def domain_auc(A, B, feats, digits=None):
    X = pd.concat([A[feats], B[feats]], ignore_index=True).astype(float)
    if digits is not None:
        X = X.round(digits)
    X = X.values
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    g = np.r_[A['domain'].map(lambda s: '.'.join(str(s).split('.')[-2:])).values,
              B['domain'].map(lambda s: '.'.join(str(s).split('.')[-2:])).values]
    p = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(n_splits=5).split(X, y, g):
        p[te] = HistGradientBoostingClassifier(random_state=42).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--a-T', type=int, default=None)
    ap.add_argument('--b-T', type=int, default=None)
    ap.add_argument('--digits', type=int, default=9)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    A, B = load(a.a, a.a_T), load(a.b, a.b_T)
    feats = [c for c in A.columns if c in B.columns and c not in SKIP and A[c].dtype.kind in 'fi']
    res = {'n_a': len(A), 'n_b': len(B), 'features': feats, 'residue': {}, 'ks': {}}
    for f in feats:
        ra, va = residue(A[f].values.astype(float), a.digits)
        rb, vb = residue(B[f].values.astype(float), a.digits)
        if ra or rb:
            res['residue'][f] = {'a_count': ra, 'a_values': va, 'b_count': rb, 'b_values': vb}
        xa, xb = A[f].dropna(), B[f].dropna()
        if len(xa) > 10 and len(xb) > 10:
            res['ks'][f] = float(stats.ks_2samp(xa, xb).statistic)
    res['ks'] = dict(sorted(res['ks'].items(), key=lambda kv: -kv[1]))
    res['collection_auc'] = domain_auc(A, B, feats)
    res['collection_auc_rounded'] = domain_auc(A, B, feats, a.digits)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(f"collection classifier ROC-AUC {res['collection_auc']:.3f}, after rounding to {a.digits} decimals "
          f"{res['collection_auc_rounded']:.3f}")
    for f, v in res['residue'].items():
        print(f"  residue in {f}: A {v['a_count']} values {v['a_values'][:3]}, B {v['b_count']} values {v['b_values'][:3]}")
    print('  largest KS shifts:', {k: round(v, 2) for k, v in list(res['ks'].items())[:6]})


if __name__ == '__main__':
    main()
