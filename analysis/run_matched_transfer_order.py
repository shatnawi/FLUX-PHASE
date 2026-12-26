import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_matched_final as MF
import run_matched_mechanism as MM

R = MF.R
HERE = os.path.dirname(os.path.abspath(__file__))
ORDER_FEATS = ['ip_growth_ratio', 'atme', 'tsd_centroid', 'tsd_hf_ratio', 'transition_spectral_gap', 'diurnal_phase_coherence']


def permuted_features(ckpt, csv, patch, seed, tmp, tag):
    snaps = defaultdict(dict)
    for line in MF._open(ckpt):
        r = json.loads(line)
        snaps[r['domain']][int(r['round'])] = r['snapshot']
    rng = np.random.RandomState(seed)
    ck = os.path.join(tmp, tag + '.jsonl')
    with open(ck, 'w') as f:
        for d in sorted(snaps):
            rounds = sorted(snaps[d])
            for k, src in zip(rounds, rng.permutation(rounds)):
                new = dict(snaps[d][src]); new['utc_hour'] = snaps[d][k]['utc_hour']
                f.write(json.dumps({'round': k, 'domain': d, 'snapshot': new}) + '\n')
    out = os.path.join(tmp, tag + '.csv.gz')
    subprocess.run([sys.executable, os.path.join(HERE, 'build_horizon_features.py'), '--csv', csv, '--checkpoints', ck,
                    '--out', out, '--report', os.path.join(tmp, tag + '.json'), '--repair-enrichment', '--ip-patch', patch,
                    '--exact-eig', '--round-entropy', '--round-features', '9', '--horizons', '48'], check=True, capture_output=True)
    return pd.read_csv(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('matched_h', 'matched_csv', 'matched_ckpt', 'matched_patch', 'seed', 'vt_screen', 'run2_h', 'run2_csv',
              'run2_ckpt', 'run2_patch', 'run2_vt90', 'run2_vt_benign', 'out'):
        ap.add_argument('--' + k.replace('_', '-'), required=True)
    ap.add_argument('--permutations', type=int, default=5)
    ap.add_argument('--n-boot', type=int, default=1000)
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)
    B9, FP = R.SETS[R.B9], R.SETS[R.FP]
    FP13 = [f for f in FP if f not in ORDER_FEATS]
    SETS = {'baseline_9': B9, 'flux_phase_13_order_free': FP13, 'flux_phase_19': FP}

    seed = pd.read_csv(a.seed).set_index('domain')
    vs = pd.read_csv(a.vt_screen)
    flagged = set(vs.loc[vs['flagged'] == 1, 'pair_id'].astype(int))
    vt90 = set(pd.read_csv(a.run2_vt90)['domain'])
    vb = pd.read_csv(a.run2_vt_benign)
    fl2 = set(vb.loc[vb['flagged'] == 1, 'domain'])

    def matched(H):
        d = R.prep(H[H['T'] == 48])
        return d[~d['domain'].map(seed['pair_id']).astype(int).isin(flagged)].reset_index(drop=True)

    def run2(H):
        d = R.prep(H[H['T'] == 48])
        return d[~d['domain'].isin(vt90 | fl2)].reset_index(drop=True)

    D, A = matched(pd.read_csv(a.matched_h)), run2(pd.read_csv(a.run2_h))
    res = {'order_sensitive_features_removed': ORDER_FEATS}

    dom_asn = MF.dominant_asn(a.matched_ckpt)
    S1 = list(StratifiedGroupKFold(n_splits=5).split(D, D['label'], D['apex']))
    asn = D['domain'].map(lambda x: dom_asn.get(x, 'unknown')).astype(str)
    prov = asn.where(asn.map(asn.value_counts()) >= 10, 'other').values
    S2 = list(GroupKFold(n_splits=5).split(D, D['label'], prov))
    J = {}
    for name, sp in (('M1', S1), ('M2', S2)):
        r = {k: MM.cv(D, f, sp) for k, f in SETS.items()}
        J[name] = {'sets': {k: MM.strip(v) for k, v in r.items()},
                   'tests': {'fp19_minus_fp13': MM.nbt(r['flux_phase_19'], r['flux_phase_13_order_free']),
                             'fp13_minus_b9': MM.nbt(r['flux_phase_13_order_free'], r['baseline_9'])}}
        log('J %s: ' % name + ', '.join('%s %.3f' % (k, v['auc_mean']) for k, v in r.items()) + ' | ' +
            json.dumps({k: (round(v['mean'], 3), round(v['p'], 3)) for k, v in J[name]['tests'].items()}))
    res['J_within'] = J

    def transfer(A_, B_):
        y, g = B_['label'].values, B_['apex'].values
        p = {}
        for k, f in SETS.items():
            p[k] = R.fit(R.mat(A_, f), A_['label'].values).predict_proba(R.mat(B_, f))[:, 1]
        out = {k: float(roc_auc_score(y, v)) for k, v in p.items()}
        for x, z in (('flux_phase_19', 'baseline_9'), ('flux_phase_19', 'flux_phase_13_order_free'),
                     ('flux_phase_13_order_free', 'baseline_9')):
            out[x + '_minus_' + z] = {'auc': out[x] - out[z],
                                      'ci': R.boot(g, lambda ix, px=p[x], pz=p[z]: (R._auc(y, px, ix) - R._auc(y, pz, ix))
                                                   if len(np.unique(y[ix])) == 2 else None, a.n_boot)}
        return out

    K = {'ordered': transfer(A, D), 'order_destroyed': []}
    log('K ordered: ' + json.dumps({k: (round(v, 3) if isinstance(v, float) else (round(v['auc'], 3), [round(c, 3) for c in v['ci']])) for k, v in K['ordered'].items()}))
    with tempfile.TemporaryDirectory() as tmp:
        for s in range(a.permutations):
            Ap = run2(permuted_features(a.run2_ckpt, a.run2_csv, a.run2_patch, 500 + s, tmp, 'r2'))
            Dp = matched(permuted_features(a.matched_ckpt, a.matched_csv, a.matched_patch, 700 + s, tmp, 'm'))
            assert (Dp['domain'].values == D['domain'].values).all()
            r = transfer(Ap, Dp)
            K['order_destroyed'].append(r)
            log('K destroyed %d: ' % s + json.dumps({k: (round(v, 3) if isinstance(v, float) else (round(v['auc'], 3), [round(c, 3) for c in v['ci']])) for k, v in r.items()}))
    K['order_destroyed_mean'] = {k: float(np.mean([r[k] for r in K['order_destroyed']])) for k in SETS}
    K['order_destroyed_mean_diff'] = {k: float(np.mean([r[k]['auc'] for r in K['order_destroyed']]))
                                      for k in K['ordered'] if isinstance(K['ordered'][k], dict)}
    res['K_transfer_run2_to_matched'] = K
    json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    log('wrote ' + a.out)


if __name__ == '__main__':
    main()
