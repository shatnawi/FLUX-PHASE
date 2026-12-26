import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

PKG = sys.argv[1]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import run_oot_final as R

SLD = {'co', 'com', 'org', 'net', 'gov', 'edu', 'ac', 'or', 'ne', 'go', 'mil', 'nic', 'gob', 'gv', 'mp', 'police'}


def apex(d):
    p = str(d).lower().strip('.').split('.')
    if len(p) >= 3 and len(p[-1]) == 2 and p[-2] in SLD:
        return '.'.join(p[-3:])
    return '.'.join(p[-2:])


R.apex = apex
R.ROUND_DIGITS = 9
SETS = R.SETS
HZ = (1, 2, 3, 6, 12)
FEATS19 = R.SETS['FLUX_PHASE_19']
CMP_FEATS = list(dict.fromkeys(FEATS19 + R.CERT + R.PASSVM))
B = 2000


def matched_cohort():
    res = os.path.join(PKG, 'results')
    dat = os.path.join(PKG, 'data')
    H = pd.read_csv(os.path.join(res, 'matched_horizon_features.csv.gz'))
    seed = pd.read_csv(os.path.join(dat, 'matched_seed_48h.csv'))
    pair = dict(zip(seed['domain'], seed['pair_id'].astype(int)))
    vs = pd.read_csv(os.path.join(dat, 'matched_vt_screen_results.csv'))
    flagged = set(vs.loc[vs['flagged'] == 1, 'pair_id'].astype(int))
    r1 = pd.read_csv(os.path.join(res, 'horizon_features_corrected.csv.gz'), usecols=['domain'])
    r2 = pd.read_csv(os.path.join(res, 'oot_horizon_features_corrected.csv.gz'), usecols=['domain'])
    earlier = set(r1['domain'].map(apex)) | set(r2['domain'].map(apex))
    ref = R.prep(H[H['T'] == 48])
    drop = set(ref.loc[ref['domain'].map(pair).isin(flagged), 'domain'])
    drop |= set(ref.loc[ref['apex'].isin(earlier), 'domain'])
    drop |= set(ref.loc[ref['total_unique_ips'] == 0, 'domain'])
    W = {T: R.prep(H[H['T'] == T]) for T in HZ + (48,)}
    W = {T: d[~d['domain'].isin(drop)].reset_index(drop=True) for T, d in W.items()}
    return W, drop


def boot_auc(y, px, py, groups, seed=0):
    rng = np.random.RandomState(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    ax, ay, dd = [], [], []
    for _ in range(B):
        take = np.concatenate([idx_by_g[g] for g in rng.choice(ug, len(ug), replace=True)])
        yy = y[take]
        if yy.min() == yy.max():
            continue
        a1, a2 = roc_auc_score(yy, px[take]), roc_auc_score(yy, py[take])
        ax.append(a1); ay.append(a2); dd.append(a1 - a2)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return q(ax), q(ay), q(dd), float(np.mean(np.array(dd) > 0))


def main():
    fx, fy, X, Y, out_path = sys.argv[2:7]
    HX, HY = pd.read_csv(fx), pd.read_csv(fy)
    VX = {T: R.prep(HX[HX['T'] == T]) for T in HZ}
    VY = {T: R.prep(HY[HY['T'] == T]) for T in HZ}
    for T in HZ:
        assert (VX[T]['domain'].values == VY[T]['domain'].values).all()
    out = {'views': [X, Y], 'agreement': {}, 'transfer': {}, 'within_pilot': {}}

    for T in HZ:
        a, b = VX[T], VY[T]
        both = (a['observed'] == 1).values & (b['observed'] == 1).values
        rows = {}
        for f in CMP_FEATS:
            x, y = a.loc[both, f].astype(float).values, b.loc[both, f].astype(float).values
            ok = ~(np.isnan(x) | np.isnan(y))
            x, y = x[ok], y[ok]
            iqr = np.subtract(*np.percentile(np.concatenate([x, y]), [75, 25])) if len(x) else np.nan
            rho = stats.spearmanr(x, y).statistic if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else np.nan
            rows[f] = {'n': int(len(x)), 'spearman': None if np.isnan(rho) else float(rho),
                       'pct_identical': float(100 * np.mean(np.abs(x - y) < 1e-9)) if len(x) else None,
                       'median_abs_diff_over_iqr': (float(np.median(np.abs(x - y)) / iqr) if iqr and iqr > 0 else None),
                       'mean_diff_Y_minus_X': float(np.mean(y - x)) if len(x) else None}
        out['agreement'][f'T{T}'] = {'domains_observed_in_both': int(both.sum()), 'features': rows}

    W, drop = matched_cohort()
    pilot = set(VX[12]['domain'])
    pilot_apex = set(VX[12]['apex'])
    out['pilot_domains_excluded_in_paper'] = sorted(pilot & drop)
    for T in HZ:
        tr = W[T][~W[T]['domain'].isin(pilot) & ~W[T]['apex'].isin(pilot_apex)]
        res = {'n_train': int(len(tr)), 'sets': {}}
        y = VX[T]['label'].values
        g = VX[T]['apex'].values
        for s, feats in SETS.items():
            m = R.fit(R.mat(tr, feats), tr['label'].values)
            px = m.predict_proba(R.mat(VX[T], feats))[:, 1]
            py = m.predict_proba(R.mat(VY[T], feats))[:, 1]
            cx, cy, cd, pgt = boot_auc(y, px, py, g)
            res['sets'][s] = {f'auc_{X}': float(roc_auc_score(y, px)), f'auc_{Y}': float(roc_auc_score(y, py)),
                              f'ci_{X}': cx, f'ci_{Y}': cy, 'diff_X_minus_Y': float(roc_auc_score(y, px) - roc_auc_score(y, py)),
                              'diff_ci': cd, 'score_spearman': float(stats.spearmanr(px, py).statistic),
                              'pct_verdict_flips_at_0.5': float(100 * np.mean((px >= 0.5) != (py >= 0.5))),
                              'mean_abs_score_diff': float(np.mean(np.abs(px - py)))}
        out['transfer'][f'T{T}'] = res

    sgk = StratifiedGroupKFold(n_splits=5)
    for T in (6, 12):
        a, b = VX[T], VY[T]
        y, g = a['label'].values, a['apex'].values
        res = {}
        for s, feats in SETS.items():
            Xa, Xb = R.mat(a, feats), R.mat(b, feats)
            pa, pb, pab, pba = (np.zeros(len(y)) for _ in range(4))
            for tr, te in sgk.split(Xa, y, g):
                ma = R.fit(Xa[tr], y[tr]); mb = R.fit(Xb[tr], y[tr])
                pa[te] = ma.predict_proba(Xa[te])[:, 1]
                pb[te] = mb.predict_proba(Xb[te])[:, 1]
                pab[te] = ma.predict_proba(Xb[te])[:, 1]
                pba[te] = mb.predict_proba(Xa[te])[:, 1]
            res[s] = {f'cv_{X}': float(roc_auc_score(y, pa)), f'cv_{Y}': float(roc_auc_score(y, pb)),
                      f'train_{X}_test_{Y}': float(roc_auc_score(y, pab)),
                      f'train_{Y}_test_{X}': float(roc_auc_score(y, pba))}
        out['within_pilot'][f'T{T}'] = res
    json.dump(out, open(out_path, 'w'), indent=1)

    print('pilot domains excluded from the paper cohort:', len(out['pilot_domains_excluded_in_paper']))
    for T in HZ:
        ag = out['agreement'][f'T{T}']['features']
        worst = sorted(((f, v['spearman']) for f, v in ag.items() if v['spearman'] is not None), key=lambda t: t[1])[:5]
        print(f'T{T} lowest Spearman:', ', '.join(f'{f} {r:.2f}' for f, r in worst))
    for T in HZ:
        t = out['transfer'][f'T{T}']
        print(f'T{T} transfer (n_train {t["n_train"]}): ' + '; '.join(
            f'{s.split("_")[0][:4]}{len(SETS[s])} {v[f"auc_{X}"]:.3f}/{v[f"auc_{Y}"]:.3f} flips {v["pct_verdict_flips_at_0.5"]:.1f}%'
            for s, v in t['sets'].items()))
    for T in (6, 12):
        print(f'T{T} within-pilot CV:', '; '.join(f'{s.split("_")[0][:4]}{len(SETS[s])} {v[f"cv_{X}"]:.3f}/{v[f"cv_{Y}"]:.3f}'
                                               for s, v in out['within_pilot'][f'T{T}'].items()))


if __name__ == '__main__':
    main()
