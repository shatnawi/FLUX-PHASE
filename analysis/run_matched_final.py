import argparse
import gzip
import ipaddress
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_oot_final as R

def _open(path):
    return gzip.open(path, 'rt', encoding='utf-8') if str(path).endswith('.gz') else open(path, encoding='utf-8')


SLD = {'co', 'com', 'org', 'net', 'gov', 'edu', 'ac', 'or', 'ne', 'go', 'mil', 'nic', 'gob', 'gv', 'mp', 'police'}


def apex(d):
    p = str(d).lower().strip('.').split('.')
    if len(p) >= 3 and len(p[-1]) == 2 and p[-2] in SLD:
        return '.'.join(p[-3:])
    return '.'.join(p[-2:])


R.apex = apex
R.ROUND_DIGITS = 9
SETS, FP, PV = R.SETS, R.FP, R.PV
HORIZONS = (1, 2, 3, 6, 12, 24, 48)


def cv_split(df, feats, splitter, groups):
    X, y = R.mat(df, feats), df['label'].values
    X[:, np.isnan(X).all(axis=0)] = 0.0
    out = {'fold_auc': [], 'fold_f1': [], 'fold_pr_auc': [], 'fold_fpr': [], 'fold_tpr': [], 'fold_n': [], 'fold_mal': []}
    ntr, nte = [], []
    for tr, te in splitter.split(X, y, groups):
        p = R.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        m = R.metrics(y[te], p)
        for k in ('auc', 'f1', 'pr_auc', 'fpr', 'tpr'):
            out['fold_' + k].append(m[k])
        out['fold_n'].append(int(len(te))); out['fold_mal'].append(int(y[te].sum()))
        ntr.append(len(tr)); nte.append(len(te))
    for k in ('auc', 'f1', 'pr_auc', 'fpr', 'tpr'):
        v = [x for x in out['fold_' + k] if x is not None]
        out[k + '_mean'] = float(np.mean(v)) if v else None
    out['auc_sd'] = float(np.std(out['fold_auc'], ddof=1))
    out['n_tr'], out['n_te'] = float(np.mean(ntr)), float(np.mean(nte))
    return out


def within(df, groups, splitter):
    sets = {s: cv_split(df, f, splitter, groups) for s, f in SETS.items()}
    tests = {k: R.nb(np.subtract(sets[a]['fold_auc'], sets[b]['fold_auc']), sets[a]['n_tr'], sets[a]['n_te'])
             for k, a, b in R.CONTRASTS}
    return {'n': int(len(df)), 'malicious': int(df['label'].sum()), 'apexes': int(df['apex'].nunique()),
            'sets': sets, 'tests': tests}


def dominant_asn(path):
    obs = defaultdict(Counter)
    for line in _open(path):
        r = json.loads(line)
        for x in r['snapshot'].get('ips', []):
            a = x.get('asn')
            if a not in (0, None):
                obs[r['domain']][int(a)] += 1
    return {d: c.most_common(1)[0][0] for d, c in obs.items()}


def reserved_only(path):
    ans, res = Counter(), Counter()
    for line in _open(path):
        r = json.loads(line)
        ips = [x['ip'] for x in r['snapshot'].get('ips', [])]
        if not ips:
            continue
        ans[r['domain']] += 1
        if all(ipaddress.ip_address(i).is_private or ipaddress.ip_address(i).is_reserved
               or ipaddress.ip_address(i).is_loopback or ipaddress.ip_address(i).is_unspecified for i in ips):
            res[r['domain']] += 1
    return {d for d in ans if res[d] == ans[d]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--h', required=True, help='matched horizon table')
    ap.add_argument('--seed', required=True, help='matched_seed_48h.csv (pair_id, match_level)')
    ap.add_argument('--checkpoints', required=True)
    ap.add_argument('--vt-screen', default=None, help='vt_screen_results.csv from apply_vt_screen.py')
    ap.add_argument('--run1', required=True)
    ap.add_argument('--run2', required=True)
    ap.add_argument('--run2-vt90', required=True)
    ap.add_argument('--run2-vt-benign', required=True)
    ap.add_argument('--run2-results', required=True, help='oot_final.json, for PM4')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--permute-labels', type=int, default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.vt_screen is None and a.permute_labels is None:
        sys.exit('The VirusTotal screen results are required for the real analysis (--vt-screen).')

    log_lines = []

    def log(m):
        print(m, flush=True)
        log_lines.append(m)

    H = pd.read_csv(a.h)
    seed = pd.read_csv(a.seed)
    pair = dict(zip(seed['domain'], seed['pair_id'].astype(int)))
    level = dict(zip(seed['domain'], seed['match_level']))
    W = {T: R.prep(H[H['T'] == T]) for T in HORIZONS}
    ref = W[48]
    assert all((W[T]['domain'].values == ref['domain'].values).all() for T in HORIZONS)
    labels = ref['label'].values.copy()
    if a.permute_labels is not None:
        labels = np.random.RandomState(a.permute_labels).permutation(labels)
        for T in HORIZONS:
            W[T]['label'] = labels
        log('DRY RUN: labels permuted with seed %d; no result below is real' % a.permute_labels)

    ex = {}
    flagged_pairs = set()
    if a.vt_screen:
        vs = pd.read_csv(a.vt_screen)
        assert set(vs['benign_domain']) == set(seed.loc[seed['label'] == 0, 'domain']), 'screen does not cover every control'
        flagged_pairs = set(vs.loc[vs['flagged'] == 1, 'pair_id'].astype(int))
        ex['vt_screen'] = {'controls_screened': int(len(vs)), 'not_found': int((vs['status'] == 'not_found').sum()),
                           'error_status': int((~vs['status'].isin(['ok', 'not_found'])).sum()),
                           'flagged_pairs_deleted': len(flagged_pairs)}
    run1_all = pd.read_csv(a.run1)
    run2_all = pd.read_csv(a.run2)
    earlier = set(run1_all['domain'].map(apex)) | set(run2_all['domain'].map(apex))
    seen_before = set(ref.loc[ref['apex'].isin(earlier), 'domain'])
    never = set(ref.loc[ref['total_unique_ips'] == 0, 'domain'])
    drop = set(ref.loc[ref['domain'].map(pair).isin(flagged_pairs), 'domain']) | seen_before | never
    ex.update({'apex_in_earlier_collections': len(seen_before), 'never_resolved': len(never),
               'domains_dropped_total': len(drop)})
    keep = ~ref['domain'].isin(drop).values
    W = {T: d[keep].reset_index(drop=True) for T, d in W.items()}
    D = W[48]
    ex['analysed'] = {'n': int(len(D)), 'malicious': int(D['label'].sum()), 'apexes': int(D['apex'].nunique()),
                      'pairs_complete': int(pd.Series(D['domain'].map(pair)).value_counts().eq(2).sum())}
    log('exclusions: ' + json.dumps(ex))
    res = {'plan': 'analysis_plan_matched.txt', 'dry_run_permute_seed': a.permute_labels, 'exclusions': ex}
    sgk = StratifiedGroupKFold(n_splits=5)

    m1 = within(D, D['apex'].values, sgk)
    t = m1['tests']['FP19_minus_PASSVM']
    res['M1'] = m1
    log('M-1  ' + ', '.join('%s %.3f' % (s, m1['sets'][s]['auc_mean']) for s in SETS)
        + ' | FP19-PASSVM %+.3f [%.3f, %.3f] p=%.4f' % (t['mean'], t['lo'], t['hi'], t['p']))

    dom = dominant_asn(a.checkpoints)
    asn = D['domain'].map(lambda d: dom.get(d, 'unknown')).astype(str)
    cnt = asn.value_counts()
    prov = asn.where(asn.map(cnt) >= 10, 'other').values
    m2 = within(D, prov, GroupKFold(n_splits=5))
    m2['groups'] = {'networks_with_10_or_more': int((cnt >= 10).sum() - (1 if 'unknown' in cnt.index and cnt['unknown'] >= 10 else 0)),
                    'other_size': int((prov == 'other').sum()), 'unknown_size': int((asn == 'unknown').sum()),
                    'largest': {k: int(v) for k, v in cnt.head(8).items()}}
    fp_f, pv_f = m2['sets'][FP]['fold_auc'], m2['sets'][PV]['fold_auc']
    m2['fp_wins_folds'] = int(sum(x > y for x, y in zip(fp_f, pv_f)))
    res['M2'] = m2
    t2 = m2['tests']['FP19_minus_PASSVM']
    log('M-2  ' + ', '.join('%s %.3f' % (s, m2['sets'][s]['auc_mean']) for s in SETS)
        + ' | FP19-PASSVM %+.3f, FP wins %d/5 folds' % (t2['mean'], m2['fp_wins_folds']))

    m3 = {'by_T': {}, 'vs_48': {}}
    for T in HORIZONS:
        m3['by_T'][T] = {s: cv_split(W[T], f, sgk, W[T]['apex'].values) for s, f in SETS.items()}
    for s in SETS:
        tests = {T: R.nb(np.subtract(m3['by_T'][T][s]['fold_auc'], m3['by_T'][48][s]['fold_auc']),
                         m3['by_T'][48][s]['n_tr'], m3['by_T'][48][s]['n_te']) for T in HORIZONS[:-1]}
        adj = R.holm({T: v['p'] for T, v in tests.items()})
        for T in tests:
            tests[T]['p_holm'] = adj[T]
        m3['vs_48'][s] = tests
    res['M3'] = m3
    log('M-3  FLUX-PHASE AUC by horizon: ' + ', '.join('%dh %.3f' % (T, m3['by_T'][T][FP]['auc_mean']) for T in HORIZONS))

    run2_ref = json.load(open(a.run2_results))['within_run2']['by_T']['48']['Full']['sets']
    m4 = {'within_vs_run2': {s: {'matched': m1['sets'][s]['auc_mean'], 'run2': run2_ref[s]['auc_mean'],
                                 'change': m1['sets'][s]['auc_mean'] - run2_ref[s]['auc_mean']} for s in SETS}}
    rot = {}
    for lab in (0, 1):
        x = D[D['label'] == lab]
        rot[lab] = {'n': int(len(x)), 'two_plus_addresses': float((x['total_unique_ips'] >= 2).mean()),
                    'two_plus_asns': float((x['asn_count'] >= 2).mean()),
                    'median_unique_addresses': float(x['total_unique_ips'].median())}
    m4['rotation'] = rot
    A1 = R.prep(run1_all[run1_all['T'] == 48])
    if 'observed' in A1.columns:
        A1 = A1[A1['observed'] == 1].reset_index(drop=True)
    vt90 = set(pd.read_csv(a.run2_vt90)['domain'])
    vb = pd.read_csv(a.run2_vt_benign)
    fl2 = set(vb.loc[vb['flagged'] == 1, 'domain'])
    A2 = R.prep(run2_all[run2_all['T'] == 48])
    A2 = A2[~A2['domain'].isin(vt90 | fl2)].reset_index(drop=True)
    m4['transfer'] = {}
    for name, A in (('from_run1', A1), ('from_run2', A2),
                    ('from_both', pd.concat([A1, A2], ignore_index=True))):
        m4['transfer'][name] = R.transfer(A, D, a.n_boot)
        m4['transfer'][name]['n_train'] = int(len(A))
        log('M-4  transfer %s: ' % name + ', '.join('%s %.3f' % (s, m4['transfer'][name][s]['auc']) for s in SETS))
    res['M4'] = m4

    l13 = D['domain'].map(level).astype(str).isin(['1', '2', '3']).values
    sub = D[l13].reset_index(drop=True)
    npairs = int(pd.Series(sub['domain'].map(pair)).value_counts().eq(2).sum())
    if npairs >= 100:
        res['secondary_levels_1_3'] = within(sub, sub['apex'].values, sgk)
        res['secondary_levels_1_3']['pairs'] = npairs
        ts = res['secondary_levels_1_3']['tests']['FP19_minus_PASSVM']
        log('Levels 1-3 (%d pairs): FP19 %.3f, PASSVM %.3f, diff %+.3f p=%.4f' % (
            npairs, res['secondary_levels_1_3']['sets'][FP]['auc_mean'],
            res['secondary_levels_1_3']['sets'][PV]['auc_mean'], ts['mean'], ts['p']))

    rsv = reserved_only(a.checkpoints)
    E = D[~D['domain'].isin(rsv)].reset_index(drop=True)
    Ea = asn[~D['domain'].isin(rsv).values]
    Ep = Ea.where(Ea.map(Ea.value_counts()) >= 10, 'other').values
    res['exploratory_drop_reserved_only'] = {
        'dropped': int(D['domain'].isin(rsv).sum()),
        'dropped_by_label': {int(k): int(v) for k, v in D.loc[D['domain'].isin(rsv), 'label'].value_counts().items()},
        'M1': within(E, E['apex'].values, sgk), 'M2': within(E, Ep, GroupKFold(n_splits=5))}

    t3 = m3['vs_48'][FP]
    res['predictions'] = {
        'PM1': {'statement': 'FLUX-PHASE ROC-AUC > PASSVM-style in M-1, corrected p < 0.05',
                'diff': t['mean'], 'ci': [t['lo'], t['hi']], 'p': t['p'], 'holds': bool(t['mean'] > 0 and t['p'] < 0.05)},
        'PM2': {'statement': 'FLUX-PHASE advantage in M-2 positive and FLUX-PHASE wins >= 4 of 5 folds',
                'diff': t2['mean'], 'fp_wins_folds': m2['fp_wins_folds'],
                'holds': bool(t2['mean'] > 0 and m2['fp_wins_folds'] >= 4)},
        'PM3': {'statement': 'no horizon from 6 h on differs significantly from 48 h for FLUX-PHASE (Holm)',
                'p_holm': {T: t3[T]['p_holm'] for T in (6, 12, 24)},
                'holds': bool(all(t3[T]['p_holm'] >= 0.05 for T in (6, 12, 24)))},
        'PM4': {'statement': 'matching lowers every feature set\'s within-collection ROC-AUC vs the second collection; '
                             'PASSVM-style loses the most',
                'changes': {s: m4['within_vs_run2'][s]['change'] for s in SETS},
                'holds_all_lower': bool(all(m4['within_vs_run2'][s]['change'] < 0 for s in SETS)),
                'passvm_loses_most': bool(min(SETS, key=lambda s: m4['within_vs_run2'][s]['change']) == PV)}}
    for k, v in res['predictions'].items():
        log('%s holds: %s' % (k, v.get('holds', v.get('holds_all_lower'))))
    res['log'] = log_lines
    json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    log('wrote ' + a.out)


if __name__ == '__main__':
    main()
