import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feature_and_model_compare as F
R = F.R
pkg, fa, fc, f1, f2 = sys.argv[1:6]
YN = sys.argv[6] if len(sys.argv) > 6 else 'C'
W, _ = F.matched_cohort()
V = {k: pd.read_csv(p) for k, p in (('A', fa), ('C', fc), ('D1', f1), ('D2', f2))}
rng = np.random.RandomState(1)
for T in (6, 12):
    S = {k: R.prep(v[v['T'] == T]) for k, v in V.items()}
    common = set(S['A']['domain']) & set(S['C']['domain']) & set(S['D1']['domain']) & set(S['D2']['domain'])
    S = {k: v[v['domain'].isin(common)].reset_index(drop=True) for k, v in S.items()}
    for k in S:
        assert (S[k]['domain'].values == S['A']['domain'].values).all()
    tr = W[T][~W[T]['domain'].isin(set(S['A']['domain'])) & ~W[T]['apex'].isin(set(S['A']['apex']))]
    for s in ('FLUX_PHASE_19', 'PASSVM_HistGB_6'):
        m = R.fit(R.mat(tr, R.SETS[s]), tr['label'].values)
        p = {k: m.predict_proba(R.mat(S[k], R.SETS[s]))[:, 1] for k in S}
        fac = ((p['A'] >= .5) != (p['C'] >= .5)).astype(float)
        fdd = ((p['D1'] >= .5) != (p['D2'] >= .5)).astype(float)
        diffs = [fac[i].mean() - fdd[i].mean() for i in (rng.randint(0, len(fac), len(fac)) for _ in range(5000))]
        print(f'T{T} {s:16} flips A/{YN} {100*fac.mean():.1f}%  day1/day2 {100*fdd.mean():.1f}%  '
              f'difference {100*(fac.mean()-fdd.mean()):+.1f} pts [{100*np.percentile(diffs,2.5):+.1f}, {100*np.percentile(diffs,97.5):+.1f}]')
