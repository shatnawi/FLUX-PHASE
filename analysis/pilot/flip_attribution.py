import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feature_and_model_compare as F
R = F.R
pkg, fx, fy, T = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
W, _ = F.matched_cohort()
hx, hy = pd.read_csv(fx), pd.read_csv(fy)
X, Y = R.prep(hx[hx['T'] == T]), R.prep(hy[hy['T'] == T])
common = set(X['domain']) & set(Y['domain'])
X = X[X['domain'].isin(common)].reset_index(drop=True); Y = Y[Y['domain'].isin(common)].reset_index(drop=True)
feats = R.SETS['FLUX_PHASE_19']
tr = W[T][~W[T]['domain'].isin(common) & ~W[T]['apex'].isin(set(X['apex']))]
m = R.fit(R.mat(tr, feats), tr['label'].values)
px = m.predict_proba(R.mat(X, feats))[:, 1]
base = np.mean((px >= .5) != (m.predict_proba(R.mat(Y, feats))[:, 1] >= .5))
print(f'T{T}: flips {100*base:.1f}% of {len(X)} domains; with one feature taken from the first view:')
rows = []
for f in feats:
    Z = Y.copy(); Z[f] = X[f].values
    fl = np.mean((px >= .5) != (m.predict_proba(R.mat(Z, feats))[:, 1] >= .5))
    rows.append((100 * (base - fl), f, 100 * fl))
for d, f, fl in sorted(rows, reverse=True)[:8]:
    print(f'  {f:26} flips {fl:5.1f}%  ({d:+.1f} pts)')
