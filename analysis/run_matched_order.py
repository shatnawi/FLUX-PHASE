import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_matched_final as MF
import run_matched_mechanism as MM

R = MF.R
VT = MM.VT
HERE = os.path.dirname(os.path.abspath(__file__))
ORDER_FEATS = ['ip_growth_ratio', 'atme', 'tsd_centroid', 'tsd_hf_ratio', 'transition_spectral_gap', 'diurnal_phase_coherence']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('h', 'csv', 'seed', 'checkpoints', 'ip_patch', 'vt_screen', 'vt_features', 'out'):
        ap.add_argument('--' + k.replace('_', '-'), required=True)
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--shuffles', type=int, default=5)
    ap.add_argument('--margin', type=float, default=0.01)
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)

    H = pd.read_csv(a.h)
    seed = pd.read_csv(a.seed).set_index('domain')
    vs = pd.read_csv(a.vt_screen)
    flagged = set(vs.loc[vs['flagged'] == 1, 'pair_id'].astype(int))
    vf = pd.read_csv(a.vt_features)

    def load(T):
        d = R.prep(H[H['T'] == T]).merge(vf, on='domain', how='left')
        d = d[~d['domain'].map(seed['pair_id']).astype(int).isin(flagged)].reset_index(drop=True)
        return d

    D = load(48)
    B9, FP, PV = R.SETS[R.B9], R.SETS[R.FP], R.SETS[R.PV]
    dom_asn = MF.dominant_asn(a.checkpoints)
    S1 = list(StratifiedGroupKFold(n_splits=5).split(D, D['label'], D['apex']))
    asn = D['domain'].map(lambda x: dom_asn.get(x, 'unknown')).astype(str)
    prov = asn.where(asn.map(asn.value_counts()) >= 10, 'other').values
    S2 = list(GroupKFold(n_splits=5).split(D, D['label'], prov))
    res = {}

    sets = {'baseline_9': B9, 'baseline_9_vt4': B9 + VT, 'flux_phase_19': FP, 'flux_phase_19_vt4': FP + VT,
            'passvm_6_vt4': PV + VT, 'vt4_only': VT}
    Hres = {}
    for name, sp in (('M1', S1), ('M2', S2)):
        r = {k: MM.cv(D, f, sp) for k, f in sets.items()}
        tests = {'fp19_vt4_minus_b9_vt4': MM.nbt(r['flux_phase_19_vt4'], r['baseline_9_vt4']),
                 'fp19_minus_b9': MM.nbt(r['flux_phase_19'], r['baseline_9']),
                 'b9_vt4_minus_vt4': MM.nbt(r['baseline_9_vt4'], r['vt4_only'])}
        Hres[name] = {'sets': {k: MM.strip(v) for k, v in r.items()}, 'tests': tests}
        log('H %s: ' % name + ', '.join('%s %.3f' % (k, v['auc_mean']) for k, v in r.items()))
        log('   ' + json.dumps({k: (round(v['mean'], 3), round(v['lo'], 3), round(v['hi'], 3), round(v['p'], 4)) for k, v in tests.items()}))
    rep = defaultdict(list)
    pairs = {'fp19_vt4_minus_b9_vt4': ('flux_phase_19_vt4', 'baseline_9_vt4'),
             'fp19_vt4_minus_passvm6_vt4': ('flux_phase_19_vt4', 'passvm_6_vt4'),
             'fp19_vt4_minus_vt4': ('flux_phase_19_vt4', 'vt4_only'), 'fp19_minus_b9': ('flux_phase_19', 'baseline_9')}
    for s in range(a.repeats):
        sp = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s).split(D, D['label'], D['apex']))
        r = {k: MM.cv(D, sets[k], sp) for k in {x for p in pairs.values() for x in p}}
        for key, (x, y) in pairs.items():
            t = MM.nbt(r[x], r[y])
            rep[key].append({'diff': t['mean'], 'p': t['p'], 'folds_pos': t['folds_pos']})
    Hres['repeated_splits'] = {k: {'diff_mean': float(np.mean([x['diff'] for x in v])), 'diff_min': float(np.min([x['diff'] for x in v])),
                                   'diff_max': float(np.max([x['diff'] for x in v])), 'share_p_below_05': float(np.mean([x['p'] < 0.05 for x in v])),
                                   'folds_pos': int(sum(x['folds_pos'] for x in v)), 'folds': 5 * a.repeats} for k, v in rep.items()}
    log('H repeated: ' + json.dumps({k: (round(v['diff_mean'], 3), round(v['diff_min'], 3), round(v['diff_max'], 3), v['share_p_below_05'], v['folds_pos'])
                                     for k, v in Hres['repeated_splits'].items()}))
    res['H_static_vs_fluxphase_with_vt'] = Hres

    snaps = defaultdict(dict)
    for line in MF._open(a.checkpoints):
        r = json.loads(line)
        snaps[r['domain']][int(r['round'])] = r['snapshot']
    Ires = {}
    with tempfile.TemporaryDirectory() as tmp:
        for T in (1, 2, 3, 6, 12, 24, 48):
            O = load(T)
            assert (O['domain'].values == D['domain'].values).all()
            o_fp, o_b9 = MM.cv(O, FP, S1), MM.cv(O, B9, S1)
            entry = {'ordered_fp19': o_fp['auc_mean'], 'ordered_b9': o_b9['auc_mean'], 'shuffles': []}
            if T > 1:
                for s in range(a.shuffles):
                    rng = np.random.RandomState(1000 * T + s)
                    ck = os.path.join(tmp, 'p.jsonl')
                    with open(ck, 'w') as f:
                        for d in sorted(snaps):
                            win = [k for k in sorted(snaps[d]) if k < T]
                            perm = dict(zip(win, rng.permutation(win)))
                            for k in sorted(snaps[d]):
                                new = dict(snaps[d][perm.get(k, k)]); new['utc_hour'] = snaps[d][k]['utc_hour']
                                f.write(json.dumps({'round': k, 'domain': d, 'snapshot': new}) + '\n')
                    out = os.path.join(tmp, 'p.csv.gz')
                    subprocess.run([sys.executable, os.path.join(HERE, 'build_horizon_features.py'), '--csv', a.csv,
                                    '--checkpoints', ck, '--out', out, '--report', os.path.join(tmp, 'r.json'),
                                    '--repair-enrichment', '--ip-patch', a.ip_patch, '--exact-eig', '--round-entropy',
                                    '--round-features', '9', '--horizons', str(T)], check=True, capture_output=True)
                    P = R.prep(pd.read_csv(out).query('T == %d' % T)).set_index('domain').loc[D['domain']].reset_index()
                    P['label'] = D['label'].values; P['apex'] = D['apex'].values
                    ch = {}
                    for c in ORDER_FEATS + [x for x in FP if x not in ORDER_FEATS]:
                        dlt = np.abs(P[c].values.astype(float) - O[c].values.astype(float))
                        sd = float(np.nanstd(O[c].values.astype(float)))
                        ch[c] = {'share_changed': float(np.nanmean(dlt > 1e-9)), 'mean_abs_change_sd': float(np.nanmean(dlt) / sd) if sd > 0 else 0.0}
                    u = MM.cv(P, FP, S1)
                    t = MM.nbt(o_fp, u)
                    entry['shuffles'].append({'unordered_fp19': u['auc_mean'], 'ordered_minus_unordered': t, 'changes': ch})
                d = [x['ordered_minus_unordered']['mean'] for x in entry['shuffles']]
                lo = [x['ordered_minus_unordered']['lo'] for x in entry['shuffles']]
                hi = [x['ordered_minus_unordered']['hi'] for x in entry['shuffles']]
                entry['summary'] = {'unordered_fp19_mean': float(np.mean([x['unordered_fp19'] for x in entry['shuffles']])),
                                    'diff_mean': float(np.mean(d)), 'diff_min': float(np.min(d)), 'diff_max': float(np.max(d)),
                                    'ci_lo_min': float(np.min(lo)), 'ci_hi_max': float(np.max(hi)),
                                    'all_ci_within_margin': bool(np.min(lo) > -a.margin and np.max(hi) < a.margin),
                                    'changed_share_order_feats': {c: float(np.mean([x['changes'][c]['share_changed'] for x in entry['shuffles']])) for c in ORDER_FEATS},
                                    'changed_size_order_feats_sd': {c: float(np.mean([x['changes'][c]['mean_abs_change_sd'] for x in entry['shuffles']])) for c in ORDER_FEATS},
                                    'other_feats_changed': float(max(np.mean([x['changes'][c]['share_changed'] for x in entry['shuffles']])
                                                                     for c in FP if c not in ORDER_FEATS))}
                log('I T=%d: ordered %.3f, unordered %.3f, diff %+.4f (range %+.4f..%+.4f), CI [%+.3f, %+.3f]; B9 %.3f' % (
                    T, o_fp['auc_mean'], entry['summary']['unordered_fp19_mean'], entry['summary']['diff_mean'],
                    entry['summary']['diff_min'], entry['summary']['diff_max'], entry['summary']['ci_lo_min'],
                    entry['summary']['ci_hi_max'], o_b9['auc_mean']))
            else:
                log('I T=1 (single snapshot): FP19 %.3f, B9 %.3f' % (o_fp['auc_mean'], o_b9['auc_mean']))
            Ires[str(T)] = entry
    res['I_snapshot_unordered_ordered'] = Ires
    res['margin'] = a.margin
    json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    log('wrote ' + a.out)


if __name__ == '__main__':
    main()
