import hashlib, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_matched_final as MF
h, seed, vt, ck, out = sys.argv[1:6]
H = pd.read_csv(h); s = pd.read_csv(seed).set_index('domain'); v = pd.read_csv(vt)
fl = set(v.loc[v['flagged'] == 1, 'pair_id'].astype(int))
D = MF.R.prep(H[H['T'] == 48]); D = D[~D['domain'].map(s['pair_id']).astype(int).isin(fl)].reset_index(drop=True)
asn = MF.dominant_asn(ck)
a = D['domain'].map(lambda d: asn.get(d, 'unknown')).astype(str)
prov = a.where(a.map(a.value_counts()) >= 10, 'other')
f1, f2 = np.zeros(len(D), int), np.zeros(len(D), int)
for i, (_, te) in enumerate(StratifiedGroupKFold(n_splits=5).split(D, D['label'], D['apex'])): f1[te] = i
for i, (_, te) in enumerate(GroupKFold(n_splits=5).split(D, D['label'], prov.values)): f2[te] = i
pd.DataFrame({'domain': D['domain'], 'label': D['label'], 'apex': D['apex'], 'm1_fold': f1, 'm2_group': prov, 'm2_fold': f2}).to_csv(out, index=False)
print(out, hashlib.sha256(open(out, 'rb').read()).hexdigest())
