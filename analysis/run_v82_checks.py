import argparse
import gzip
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_matched_final as MF
import run_matched_mechanism as MM

BASE = ['ttl_mean', 'ip_count_mean', 'total_unique_ips', 'asn_count', 'country_count', 'ip_growth_ratio',
        'domain_lex_entropy', 'cname_chain_depth', 'eyeball_asn_ratio']
TRACK_A = ['idf_cidr', 'atme', 'tsd_centroid', 'tsd_hf_ratio', 'transition_spectral_gap', 'diurnal_phase_coherence']
TRACK_B = ['ns_a_as_decoupling', 'proxy_hop_inflation_iqr']


def answer_stats(path, domains):
    op = gzip.open(path, 'rt') if path.endswith('.gz') else open(path)
    S = defaultdict(dict)
    for line in op:
        r = json.loads(line)
        if r['domain'] in domains:
            S[r['domain']][int(r['round'])] = frozenset(x['ip'] for x in r['snapshot'].get('ips', []))
    out = {}
    for d, rr in S.items():
        sets = [rr[k] for k in sorted(rr)]
        ne = [s for s in sets if s]
        out[d] = (len(set().union(*sets)) >= 2, any(a != b for a, b in zip(ne, ne[1:])))
    return out


def shares(stats, lab):
    res = {}
    for c in (0, 1):
        ds = [d for d, l in lab.items() if l == c and d in stats]
        res[c] = {'n': len(ds), 'multi_address': float(np.mean([stats[d][0] for d in ds])),
                  'changing': float(np.mean([stats[d][1] for d in ds])),
                  'changing_among_multi': float(np.mean([stats[d][1] for d in ds if stats[d][0]]))}
    return res


def exact_q(s, alpha):
    n = len(s)
    if n == 0:
        return math.inf
    m = math.ceil((n + 1) * (1 - alpha))
    return math.inf if m > n else float(np.sort(s)[m - 1])


def interp_q(s, alpha):
    return float(np.quantile(s, min(1.0, (1 - alpha) * (1 + 1 / max(len(s), 1))))) if len(s) else math.inf


def gate(df, alpha, qfun):
    X1, X2, y, g = df[BASE + TRACK_A].values, df[BASE + TRACK_A + TRACK_B].values, df['label'].values, df['apex'].values
    res = defaultdict(list)
    oof1, oof2, esc_all = np.zeros(len(df)), np.zeros(len(df)), np.zeros(len(df), bool)
    for tr, te in StratifiedGroupKFold(n_splits=5).split(X1, y, g):
        perm = np.random.RandomState(42).permutation(len(tr)); cut = int(0.8 * len(tr))
        tri, cal = tr[perm[:cut]], tr[perm[cut:]]
        m1 = HistGradientBoostingClassifier(random_state=42).fit(X1[tri], y[tri])
        pc, pt = m1.predict_proba(X1[cal])[:, 1], m1.predict_proba(X1[te])[:, 1]
        q0, q1 = qfun(pc[y[cal] == 0], alpha), qfun(1 - pc[y[cal] == 1], alpha)
        in0, in1 = pt <= q0, (1 - pt) <= q1
        esc = (in0.astype(int) + in1.astype(int)) != 1
        p2 = HistGradientBoostingClassifier(random_state=42).fit(X2[tr], y[tr]).predict_proba(X2[te])[:, 1]
        oof1[te], oof2[te], esc_all[te] = pt, p2, esc
        res['resolved'].append(100 * (~esc).mean())
        res['s1_acc'].append(100 * (np.where(in1[~esc], 1, 0) == y[te][~esc]).mean())
        res['cov0'].append(100 * in0[y[te] == 0].mean()); res['cov1'].append(100 * in1[y[te] == 1].mean())
    out = {k: float(np.mean(v)) for k, v in res.items()}
    yb = y[esc_all]
    for name, p in (('stage1_at_0_5', oof1), ('stage2', oof2)):
        pr = (p[esc_all] >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yb, pr, labels=[0, 1]).ravel()
        out['escalated_' + name] = {'n': int(esc_all.sum()), 'accuracy': float(100 * (pr == yb).mean()), 'f1': float(f1_score(yb, pr, zero_division=0)),
                                    'fpr': float(100 * fp / max(fp + tn, 1)), 'tpr': float(100 * tp / max(tp + fn, 1)),
                                    'auc': float(roc_auc_score(yb, p[esc_all])) if len(np.unique(yb)) == 2 else None}
    final = np.where(esc_all, oof2, oof1)
    out['pipeline_f1'] = float(f1_score(y, (final >= 0.5).astype(int)))
    out['stage1_only_f1'] = float(f1_score(y, (oof1 >= 0.5).astype(int)))
    out['stage2_all_f1'] = float(f1_score(y, (oof2 >= 0.5).astype(int)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('run1_csv', 'run1_ckpt', 'run2_ckpt', 'run2_csv', 'run2_vt90', 'run2_vt_benign', 'matched_ckpt', 'matched_seed',
              'matched_vt_screen', 'matched_h', 'out'):
        ap.add_argument('--' + k.replace('_', '-'), required=True)
    a = ap.parse_args()
    res = {}
    r1 = pd.read_csv(a.run1_csv)
    lab1 = dict(zip(r1['domain'], r1['label']))
    r2 = pd.read_csv(a.run2_csv)
    ex2 = set(pd.read_csv(a.run2_vt90)['domain']) | set(pd.read_csv(a.run2_vt_benign).query('flagged == 1')['domain'])
    lab2 = {d: l for d, l in zip(r2['domain'], r2['label']) if d not in ex2}
    seed = pd.read_csv(a.matched_seed)
    fl = set(pd.read_csv(a.matched_vt_screen).query('flagged == 1')['pair_id'])
    lab3 = {d: l for d, l, p in zip(seed['domain'], seed['label'], seed['pair_id']) if p not in fl}
    res['rotation'] = {'first': shares(answer_stats(a.run1_ckpt, set(lab1)), lab1),
                       'second': shares(answer_stats(a.run2_ckpt, set(lab2)), lab2),
                       'matched': shares(answer_stats(a.matched_ckpt, set(lab3)), lab3)}
    for k, v in res['rotation'].items():
        print('rotation %s: ' % k + json.dumps({c: {kk: round(vv, 3) for kk, vv in x.items()} for c, x in v.items()}), flush=True)
    R = MF.R
    H = pd.read_csv(a.matched_h)
    D = R.prep(H[H['T'] == 48])
    D = D[~D['domain'].map(seed.set_index('domain')['pair_id']).isin(fl)].reset_index(drop=True)
    res['ns_indicator_share'] = {int(k): float(v) for k, v in D.groupby('label')['has_ns_asn'].mean().items()}
    FP = R.SETS[R.FP]; FPnoNS = [f for f in FP if f not in ('ns_a_as_decoupling', 'has_ns_asn')]
    dom_asn = MF.dominant_asn(a.matched_ckpt)
    S1 = list(StratifiedGroupKFold(n_splits=5).split(D, D['label'], D['apex']))
    asn = D['domain'].map(lambda x: dom_asn.get(x, 'unknown')).astype(str)
    S2 = list(GroupKFold(n_splits=5).split(D, D['label'], asn.where(asn.map(asn.value_counts()) >= 10, 'other').values))
    ns = {}
    for nm, sp in (('M1', S1), ('M2', S2)):
        f, fn = MM.cv(D, FP, sp), MM.cv(D, FPnoNS, sp)
        ns[nm] = {'fp19': f['auc_mean'], 'fp_without_ns': fn['auc_mean'], 'diff': MM.nbt(f, fn)}
    res['ns_check_matched'] = ns
    print('NS: share ' + json.dumps(res['ns_indicator_share']) + ' ' + json.dumps({k: (round(v['fp19'], 3), round(v['fp_without_ns'], 3), round(v['diff']['mean'], 3), round(v['diff']['p'], 3)) for k, v in ns.items()}), flush=True)
    df = r1.copy()
    df['apex'] = df['domain'].astype(str).apply(lambda d: '.'.join(d.split('.')[-2:]))
    cohorts = {'Full_48h': df, 'Rotating': df[df['total_unique_ips'] >= 2].reset_index(drop=True)}
    G = {}
    for cn, cdf in cohorts.items():
        for alpha in (0.05, 0.10):
            G['%s_a%s' % (cn, alpha)] = {'interpolated': gate(cdf, alpha, interp_q), 'exact': gate(cdf, alpha, exact_q)}
            e, i = G['%s_a%s' % (cn, alpha)]['exact'], G['%s_a%s' % (cn, alpha)]['interpolated']
            print('gate %s a=%s: resolved %.2f -> %.2f, acc %.2f -> %.2f, cov0 %.1f -> %.1f, cov1 %.1f -> %.1f | escalated n=%d: S1@0.5 acc %.1f F1 %.3f vs S2 acc %.1f F1 %.3f | pipeline F1 %.3f, S1 only %.3f, S2 all %.3f' % (
                cn, alpha, i['resolved'], e['resolved'], i['s1_acc'], e['s1_acc'], i['cov0'], e['cov0'], i['cov1'], e['cov1'],
                e['escalated_stage1_at_0_5']['n'], e['escalated_stage1_at_0_5']['accuracy'], e['escalated_stage1_at_0_5']['f1'],
                e['escalated_stage2']['accuracy'], e['escalated_stage2']['f1'], e['pipeline_f1'], e['stage1_only_f1'], e['stage2_all_f1']), flush=True)
    res['gate_first_collection'] = G
    json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
