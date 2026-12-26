import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_oot_final as R


def main():
    ap = argparse.ArgumentParser()
    for k in ('--w1', '--w2', '--vt90', '--vt-benign', '--w1-sources', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--repeats', type=int, default=20)
    a = ap.parse_args()

    src = pd.read_csv(a.w1_sources).set_index('domain')['source']
    A = R.horizon(a.w1, 48)
    A['source'] = A['domain'].map(src)
    assert A['source'].notna().all(), 'seed list does not cover every first-collection domain'

    H2 = pd.read_csv(a.w2)
    B = R.prep(H2[H2['T'] == H2['T'].max()])
    vt90 = set(pd.read_csv(a.vt90)['domain'])
    vb = pd.read_csv(a.vt_benign)
    flagged = set(vb.loc[vb['flagged'] == 1, 'domain'])
    B = B[~B['domain'].isin(vt90 | flagged)].reset_index(drop=True)

    out = {'note': 'exploratory, not pre-registered', 'by_source': {}}
    for s, d in A.groupby('source'):
        out['by_source'][s] = {'n': int(len(d)), 'label': int(d['label'].iloc[0]),
                               'ttl_ge_3000_pct': float(100 * (d['ttl_mean'] >= 3000).mean()),
                               'ttl_median': float(d['ttl_mean'].median()),
                               'multi_address_pct': float(100 * (d['total_unique_ips'] >= 2).mean())}
    out['second_collection'] = {
        lab: {'n': int((B['label'] == lab).sum()),
              'ttl_ge_3000_pct': float(100 * (B.loc[B['label'] == lab, 'ttl_mean'] >= 3000).mean()),
              'multi_address_pct': float(100 * (B.loc[B['label'] == lab, 'total_unique_ips'] >= 2).mean())}
        for lab in (0, 1)}

    for name, old in [('current_feeds', {'2024_Drive_corpus'}),
                      ('phishing_database_only', {'2024_Drive_corpus', 'ReverseIP_Pivot'})]:
        cur = A[(A['label'] == 0) | (~A['source'].isin(old))].reset_index(drop=True)
        z = R.transfer(cur, B, a.n_boot, drop=('ttl_mean',))
        z['n_train'], z['n_train_malicious'] = int(len(cur)), int(cur['label'].sum())
        out[f'{name}_no_ttl_mean'] = z
        print(name, 'no ttl:', ' '.join(f"{s.split('_')[0]}={z[s]['auc']:.3f}" for s in R.SETS), flush=True)
    cur = A[(A['label'] == 0) | (A['source'] != '2024_Drive_corpus')].reset_index(drop=True)
    ap_ = np.array(sorted(B['apex'].unique()))
    n_ap = len(ap_)
    yA, yB, apB = cur['label'].values, B['label'].values, B['apex'].values
    sets = ['FLUX_PHASE_19', 'PASSVM_HistGB_6', 'Baseline_9']
    res = {}
    for drop in ((), ('ttl_mean',)):
        tag = 'no_ttl' if drop else 'with_ttl'
        feats = {s_: [f for f in R.SETS[s_] if f not in drop] for s_ in sets}
        XA = {s_: R.mat(cur, feats[s_]) for s_ in sets}
        XB = {s_: R.mat(B, feats[s_]) for s_ in sets}
        base = {s_: R.fit(XA[s_], yA) for s_ in sets}
        rows = {}
        for r in range(a.repeats):
            rng = np.random.RandomState(1000 + r)
            perm = rng.permutation(ap_)
            pool, test = perm[: n_ap // 2], perm[n_ap // 2:]
            order = rng.permutation(pool)
            te = np.isin(apB, test)
            for k in (0, 5, 10, 25, 50):
                lab = np.isin(apB, order[: int(round(k / 100 * n_ap))])
                for s_ in sets:
                    m = base[s_] if k == 0 else R.fit(np.vstack([XA[s_], XB[s_][lab]]), np.concatenate([yA, yB[lab]]))
                    rows.setdefault(f'k{k}|{s_}', []).append(R.metrics(yB[te], m.predict_proba(XB[s_][te])[:, 1])['auc'])
        res[tag] = {key: {'mean': float(np.mean(v)), 'p2_5': float(np.percentile(v, 2.5)),
                          'p97_5': float(np.percentile(v, 97.5))} for key, v in rows.items()}
        print('learning curve', tag, ' '.join(f"{key}={v['mean']:.3f}" for key, v in res[tag].items()), flush=True)
    out['learning_curve_current_feeds'] = res
    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
