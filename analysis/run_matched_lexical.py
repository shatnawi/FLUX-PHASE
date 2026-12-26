import argparse
import json
import os
import sys

import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_matched_final as MF
import run_matched_mechanism as MM

R = MF.R
VT = MM.VT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('h', 'seed', 'checkpoints', 'vt_screen', 'vt_features', 'out'):
        ap.add_argument('--' + k.replace('_', '-'), required=True)
    a = ap.parse_args()
    seed = pd.read_csv(a.seed).set_index('domain')
    vs = pd.read_csv(a.vt_screen)
    flagged = set(vs.loc[vs['flagged'] == 1, 'pair_id'].astype(int))
    H = pd.read_csv(a.h)
    D = R.prep(H[H['T'] == 48]).merge(pd.read_csv(a.vt_features), on='domain', how='left')
    D['pair'] = D['domain'].map(seed['pair_id']).astype(int)
    D = D[~D['pair'].isin(flagged)].reset_index(drop=True)
    FP, PV, B9 = R.SETS[R.FP], R.SETS[R.PV], R.SETS[R.B9]
    nolex = lambda f: [x for x in f if x not in ('domain_lex_entropy', 'domain_length')]
    SETS = {'flux_phase_19': FP, 'flux_phase_no_name': nolex(FP), 'passvm_6': PV, 'passvm_no_name': nolex(PV),
            'baseline_9': B9, 'baseline_no_name': nolex(B9), 'flux_phase_19_vt4': FP + VT,
            'flux_phase_no_name_vt_no_age': nolex(FP) + [v for v in VT if v != 'vt_domain_age']}
    dom_asn = MF.dominant_asn(a.checkpoints)
    mal_apex = set(D.loc[(D['label'] == 1) & (D['domain'] == D['apex']), 'pair'])
    res = {'apex_pairs': len(mal_apex)}
    for cname, sub in (('all_pairs', D), ('apex_pairs', D[D['pair'].isin(mal_apex)].reset_index(drop=True))):
        S1 = list(StratifiedGroupKFold(n_splits=5).split(sub, sub['label'], sub['apex']))
        asn = sub['domain'].map(lambda x: dom_asn.get(x, 'unknown')).astype(str)
        prov = asn.where(asn.map(asn.value_counts()) >= 10, 'other').values
        S2 = list(GroupKFold(n_splits=5).split(sub, sub['label'], prov))
        out = {'pairs': int(len(sub) // 2)}
        for sname, sp in (('M1', S1), ('M2', S2)):
            r = {k: MM.cv(sub, f, sp) for k, f in SETS.items()}
            out[sname] = {'sets': {k: MM.strip(v) for k, v in r.items()},
                          'tests': {'fp_minus_passvm': MM.nbt(r['flux_phase_19'], r['passvm_6']),
                                    'fp_no_name_minus_passvm_no_name': MM.nbt(r['flux_phase_no_name'], r['passvm_no_name']),
                                    'fp_no_name_minus_baseline_no_name': MM.nbt(r['flux_phase_no_name'], r['baseline_no_name'])}}
            print('%s %s: ' % (cname, sname) + ', '.join('%s %.3f' % (k, v['auc_mean']) for k, v in r.items()), flush=True)
            print('    ' + json.dumps({k: (round(v['mean'], 3), round(v['lo'], 3), round(v['hi'], 3), round(v['p'], 3)) for k, v in out[sname]['tests'].items()}), flush=True)
        res[cname] = out
    json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
