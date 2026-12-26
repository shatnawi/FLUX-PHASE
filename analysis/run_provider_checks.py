import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_horizon_eval import BASE_9, HOLZ, PASSVM, TRACK_A, TRACK_B, eval_cv, nb, prep

SETS = [('Baseline_9', BASE_9), ('Stage1_15', BASE_9 + TRACK_A),
        ('Stage1_plus_FlagOnly_18', BASE_9 + TRACK_A + ['ns_a_as_decoupling', 'has_ns_asn', 'has_tls']),
        ('FLUX_PHASE_19', BASE_9 + TRACK_A + TRACK_B), ('PASSVM_HistGB_6', PASSVM), ('Holz_HistGB_3', HOLZ)]
CONTRASTS = [('FP19_minus_PASSVM', 'FLUX_PHASE_19', 'PASSVM_HistGB_6'), ('FP19_minus_B9', 'FLUX_PHASE_19', 'Baseline_9'),
             ('S15_minus_B9', 'Stage1_15', 'Baseline_9'), ('S18_minus_S15', 'Stage1_plus_FlagOnly_18', 'Stage1_15'),
             ('FP19_minus_S18', 'FLUX_PHASE_19', 'Stage1_plus_FlagOnly_18')]

PROVIDERS = {13335: 'Cloudflare', 16509: 'Amazon', 47583: 'Hostinger', 31034: 'Aruba', 15169: 'Google',
             396982: 'Google Cloud', 14618: 'Amazon AES', 54113: 'Fastly', 20940: 'Akamai'}


def dominant_asn(path, patch):
    cnt = defaultdict(Counter)
    with open(path, encoding='utf-8') as f:
        for line in f:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--checkpoints', required=True)
    ap.add_argument('--ip-patch', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-n', type=int, default=50)
    ap.add_argument('--min-share', type=float, default=0.9)
    a = ap.parse_args()
    patch = json.load(open(a.ip_patch))['results']
    base = prep(pd.read_csv(a.csv))
    dom = dominant_asn(a.checkpoints, patch)
    base['dom_asn'] = base['domain'].map(dom).fillna(-1).astype(int)
    cohorts = {'Rotating_Cohort': base[base['total_unique_ips'] >= 2],
               'Hard_CDN_Mimicry': base[(base['ttl_mean'] <= 600) & (base['ip_count_mean'] >= 2)]}
    out = {}
    for cname, cdf in cohorts.items():
        g = cdf.groupby('dom_asn')['label'].agg(['size', 'mean'])
        mal_only = [int(x) for x in g[(g['size'] >= a.min_n) & (g['mean'] >= a.min_share)].index]
        top = cdf[cdf.label == 1]['dom_asn'].value_counts().head(5)
        res = {'malicious_dominant_providers': {PROVIDERS.get(int(k), str(k)): int(v) for k, v in top.items()},
               'malicious_only_providers': {PROVIDERS.get(x, str(x)): {'n': int(g.loc[x, 'size']),
                                                                       'malicious_share': float(g.loc[x, 'mean'])}
                                            for x in mal_only}}
        variants = {'all': cdf, 'without_malicious_only_providers': cdf[~cdf['dom_asn'].isin(mal_only)]}
        for asn in (13335, 16509):
            sub = cdf[cdf['dom_asn'] == asn]
            if sub['label'].sum() >= 25 and (sub['label'] == 0).sum() >= 25:
                variants[f'same_provider_{PROVIDERS[asn]}'] = sub
        for vname, vdf in variants.items():
            vdf = vdf.reset_index(drop=True)
            r = {'n': int(len(vdf)), 'malicious': int(vdf['label'].sum())}
            for sname, feats in SETS:
                r[sname] = eval_cv(vdf, feats)
            for key, x, y in CONTRASTS:
                r[key] = nb(r[x]['fold_f1s'], r[y]['fold_f1s'], r[x]['n_tr'], r[x]['n_te'])
            res[vname] = r
            print(f"{cname:17s} {vname:34s} n={r['n']:5d} mal={r['malicious']:4d} | "
                  + ' '.join(f"{s[:6]}={r[s]['f1_mean']:.3f}/{r[s]['auc_mean']:.3f}" for s, _ in SETS)
                  + ' | ' + ' '.join(f"{k.replace('_minus_', '-')} {r[k]['mean']:+.3f} (p={r[k]['p']:.3f})" for k, _, _ in CONTRASTS), flush=True)
        out[cname] = res
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
