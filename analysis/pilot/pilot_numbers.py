import gzip, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feature_and_model_compare as F
R = F.R
out_path = sys.argv[2]
FEAT = {'A': 'results/pilot/pilot_A_horizon.csv.gz', 'C': 'results/pilot/pilot_C_horizon.csv.gz',
        'D': 'results/pilot/pilot_D_horizon.csv.gz', 'M1': 'results/pilot/matched_day1_horizon.csv.gz',
        'M2': 'results/pilot/matched_day2_horizon.csv.gz'}
PAIRS = {'A_C': ('A', 'C'), 'A_D': ('A', 'D'), 'M1_M2': ('M1', 'M2')}
W, _ = F.matched_cohort()
H = {k: pd.read_csv(v) for k, v in FEAT.items()}
res = {'models': {}, 'raw': {}}
fp = R.SETS['FLUX_PHASE_19']
sets = {'FP19': fp, 'FP21': R.SETS['FLUX_PHASE_cert_21'], 'PASSVM': R.SETS['PASSVM_HistGB_6'],
        'FP18_no_timing': [f for f in fp if f != 'proxy_hop_inflation_iqr']}
for T in (1, 2, 3, 6, 12):
    S = {k: R.prep(h[h['T'] == T]) for k, h in H.items()}
    common = set.intersection(*(set(v['domain']) for v in S.values()))
    S = {k: v[v['domain'].isin(common)].sort_values('domain').reset_index(drop=True) for k, v in S.items()}
    y = S['A']['label'].values
    for k in S:
        assert (S[k]['domain'].values == S['A']['domain'].values).all()
    tr = W[T][~W[T]['domain'].isin(common) & ~W[T]['apex'].isin(set(S['A']['apex']))]
    r = {'n_domains': len(common), 'n_malicious': int(y.sum()), 'n_train': len(tr)}
    for name, feats in sets.items():
        m = R.fit(R.mat(tr, feats), tr['label'].values)
        p = {k: m.predict_proba(R.mat(v, feats))[:, 1] for k, v in S.items()}
        r[name] = {'auc': {k: round(float(roc_auc_score(y, p[k])), 3) for k in p},
                   'flips_pct': {pn: round(float(100 * np.mean((p[a] >= .5) != (p[b] >= .5))), 1) for pn, (a, b) in PAIRS.items()}}
    res['models'][f'T{T}'] = r

lab = {d: l for d, l in zip(S['A']['domain'], S['A']['label'])}
def snaps(path, rounds):
    d = {}
    for line in (gzip.open(path, 'rt') if path.endswith('.gz') else open(path)):
        e = json.loads(line)
        if e['domain'] in lab and e['round'] in rounds:
            d[(e['domain'], e['round'] % 24 if 'matched' in path else e['round'])] = e['snapshot']
    return d
MCK = 'data/matched_checkpoints.jsonl.gz'
V = {'A': snaps('data/pilot/vantage_A.jsonl', range(12)), 'C': snaps('data/pilot/vantage_C.jsonl', range(12)),
     'D': snaps('data/pilot/vantage_D.jsonl', range(12)),
     'M1': snaps(MCK, range(12)), 'M2': snaps(MCK, range(24, 36))}
for k, v in V.items():
    ans = [s for s in v.values() if s['ips']]
    res['raw'][f'tls_completed_pct_{k}'] = round(100 * np.mean([s['ips'][0].get('ttfb_ms') is not None for s in ans]), 1)
    mx = {}
    for (dom, _), s in v.items():
        if s['ips'] and s.get('ttl') is not None:
            mx[dom] = max(mx.get(dom, 0.0), float(s['ttl']))
    res['raw'][f'ttl_max_s_{k}'] = max(mx.values())
    res['raw'][f'domains_ttl_above_21600_{k}'] = sum(1 for x in mx.values() if x > 21600)
for pn, (a, b) in PAIRS.items():
    both = [key for key in V[a] if key in V[b] and V[a][key]['ips'] and V[b][key]['ips']]
    same = [{x['ip'] for x in V[a][k]['ips']} == {x['ip'] for x in V[b][k]['ips']} for k in both]
    sasn = [{x.get('asn') for x in V[a][k]['ips']} == {x.get('asn') for x in V[b][k]['ips']} for k in both]
    res['raw'][f'identical_addresses_pct_{pn}'] = round(100 * np.mean(same), 1)
    res['raw'][f'same_asns_pct_{pn}'] = round(100 * np.mean(sasn), 1)
    res['raw'][f'rounds_compared_{pn}'] = len(both)
json.dump(res, open(out_path, 'w'), indent=1)
print(json.dumps(res['raw'], indent=1))
for T in ('T1', 'T3', 'T6', 'T12'):
    r = res['models'][T]
    print(T, 'n', r['n_domains'], r['n_malicious'], '| FP19', r['FP19']['auc'], r['FP19']['flips_pct'], '| PASSVM', r['PASSVM']['auc'], r['PASSVM']['flips_pct'])
    print('    FP21', r['FP21']['auc'], '| no-timing', r['FP18_no_timing']['auc'], r['FP18_no_timing']['flips_pct'])
