import argparse
import ipaddress
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_matched_final as MF
import run_matched_mechanism as MM
import run_v82_checks as V2

R = MF.R
HERE = os.path.dirname(os.path.abspath(__file__))


def load_snaps(path):
    S = defaultdict(dict)
    for line in MF._open(path):
        r = json.loads(line)
        S[r['domain']][int(r['round'])] = r['snapshot']
    return S


def build(snaps, csv, patch, T, tmp, tag):
    ck = os.path.join(tmp, tag + '.jsonl')
    with open(ck, 'w') as f:
        for d in sorted(snaps):
            for k in sorted(snaps[d]):
                f.write(json.dumps({'round': k, 'domain': d, 'snapshot': snaps[d][k]}) + '\n')
    out = os.path.join(tmp, tag + '.csv.gz')
    subprocess.run([sys.executable, os.path.join(HERE, 'build_horizon_features.py'), '--csv', csv, '--checkpoints', ck,
                    '--out', out, '--report', os.path.join(tmp, tag + '.json'), '--repair-enrichment', '--ip-patch', patch,
                    '--exact-eig', '--round-entropy', '--round-features', '9', '--horizons', str(T)], check=True, capture_output=True)
    return pd.read_csv(out)


def prefix(ip, n):
    try:
        a = ipaddress.ip_address(ip)
        return str(ipaddress.ip_network('%s/%d' % (ip, n), strict=False)) if a.version == 4 else None
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('h', 'csv', 'seed', 'ckpt', 'patch', 'vt_screen', 'vt_features', 'run1_csv', 'out'):
        ap.add_argument('--' + k.replace('_', '-'), required=True)
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)
    seed = pd.read_csv(a.seed).set_index('domain')
    fl = set(pd.read_csv(a.vt_screen).query('flagged == 1')['pair_id'])
    H = pd.read_csv(a.h)
    D = R.prep(H[H['T'] == 48])
    D['pair'] = D['domain'].map(seed['pair_id']).astype(int)
    D = D[~D['pair'].isin(fl)].reset_index(drop=True)
    keep = set(D['domain'])
    FP, PV, B9 = R.SETS[R.FP], R.SETS[R.PV], R.SETS[R.B9]
    S1 = list(StratifiedGroupKFold(n_splits=5).split(D, D['label'], D['apex']))
    dom_asn = MF.dominant_asn(a.ckpt)
    asn = D['domain'].map(lambda x: dom_asn.get(x, 'unknown')).astype(str)
    S2 = list(GroupKFold(n_splits=5).split(D, D['label'], asn.where(asn.map(asn.value_counts()) >= 10, 'other').values))
    snaps = load_snaps(a.ckpt)
    y = D['label'].values
    res = {}

    addrs = {d: set(x['ip'] for s in snaps[d].values() for x in s.get('ips', [])) for d in keep}
    cv1 = {k: MM.cv(D, f, S1) for k, f in (('fp', FP), ('pv', PV))}
    cv2 = {k: MM.cv(D, f, S2) for k, f in (('fp', FP), ('pv', PV))}
    pairs = D.groupby('pair')['domain'].apply(list)
    lab = dict(zip(D['domain'], y))
    strat = {}
    for p, ds in pairs.items():
        m = [d for d in ds if lab[d] == 1][0]; b = [d for d in ds if lab[d] == 0][0]
        s24 = bool({prefix(i, 24) for i in addrs[m]} & {prefix(i, 24) for i in addrs[b]} - {None})
        s20 = bool({prefix(i, 20) for i in addrs[m]} & {prefix(i, 20) for i in addrs[b]} - {None})
        strat[p] = 'same_24' if s24 else ('same_20' if s20 else 'different_20')
    D['stratum'] = D['pair'].map(strat)
    A = {'pairs_by_stratum': {k: int(v) for k, v in pd.Series(strat).value_counts().items()}}
    for st in ('same_24', 'same_20', 'different_20'):
        mk = (D['stratum'] == st).values
        if mk.sum() > 20 and len(np.unique(y[mk])) == 2:
            A[st] = {k: float(roc_auc_score(y[mk], v['oof'][mk])) for k, v in cv1.items()}
            wins = {}
            for k, v in cv1.items():
                sc = pd.Series(v['oof'], index=D['domain'])
                w = [float(sc[[d for d in pairs[p] if lab[d] == 1][0]] > sc[[d for d in pairs[p] if lab[d] == 0][0]]) for p in pairs.index if strat[p] == st]
                wins[k] = float(np.mean(w))
            A[st]['ranking_rate'] = wins
    cnt = asn.value_counts(); single = (asn.map(cnt) == 1).values
    A['singleton_asn'] = {'n': int(single.sum()), 'malicious': int(y[single].sum())}
    if len(np.unique(y[single])) == 2:
        A['singleton_asn'].update({k: float(roc_auc_score(y[single], v['oof'][single])) for k, v in cv2.items()})
    res['A_address_space'] = A
    log('A ' + json.dumps(A))

    r1 = R.prep(pd.read_csv(a.run1_csv))
    S1r = list(StratifiedGroupKFold(n_splits=5).split(r1, r1['label'], r1['apex']))
    cvr = {k: MM.cv(r1, f, S1r) for k, f in (('fp', FP), ('pv', PV), ('b9', B9))}
    mal = r1['label'] == 1
    groups = {'static': mal & (r1['total_unique_ips'] < 2),
              'rotating_hosting_only': mal & (r1['total_unique_ips'] >= 2) & (r1['eyeball_asn_ratio'] <= 0),
              'rotating_with_non_hosting': mal & (r1['total_unique_ips'] >= 2) & (r1['eyeball_asn_ratio'] > 0)}
    B = {}
    for g, m in groups.items():
        sel = (m | ~mal).values
        B[g] = {'n_malicious': int(m.sum()), **{k: float(roc_auc_score(r1['label'].values[sel], v['oof'][sel])) for k, v in cvr.items()}}
    res['B_three_groups_first'] = B
    log('B ' + json.dumps(B))

    ben = D[D['label'] == 0]['domain']
    ben_ttl = float(np.median([s['ttl'] for d in ben for s in snaps[d].values() if s.get('ttl') is not None]))
    mal_ds = set(D.loc[D['label'] == 1, 'domain'])

    def strat_i(rr):
        out, order = {}, []
        for k in sorted(rr):
            for x in rr[k].get('ips', []):
                if x['ip'] not in [o['ip'] for o in order]:
                    order.append(x)
        for j, k in enumerate(sorted(rr)):
            s = dict(rr[k]); s['ttl'] = ben_ttl
            s['ips'] = [order[j % len(order)]] if order else []
            out[k] = s
        return out

    def strat_ii(rr, every):
        pool = []
        for k in sorted(rr):
            for x in rr[k].get('ips', []):
                if x['ip'] not in [o['ip'] for o in pool] and len(pool) < 4:
                    pool.append(x)
        out = {}
        for k in sorted(rr):
            s = dict(rr[k])
            if pool:
                j = (k // every) % max(1, len(pool))
                s['ips'] = [pool[j], pool[(j + 1) % len(pool)]] if len(pool) > 1 else [pool[0]]
            out[k] = s
        return out

    C = {'benign_median_ttl': ben_ttl}
    base = {k: MM.cv(D, f, S1) for k, f in (('fp', FP), ('pv', PV), ('b9', B9))}
    C['unmodified'] = {k: v['auc_mean'] for k, v in base.items()}
    with tempfile.TemporaryDirectory() as tmp:
        variants = {'i_benign_ttl_one_address': lambda rr: strat_i(rr)}
        for e in (1, 6, 24):
            variants['ii_pool4_swap_%dh' % e] = (lambda e: (lambda rr: strat_ii(rr, e)))(e)
        for name, fn in variants.items():
            mod = {d: (fn(snaps[d]) if d in mal_ds else snaps[d]) for d in keep}
            M = R.prep(build(mod, a.csv, a.patch, 48, tmp, 'adv').query('T == 48')).set_index('domain').loc[D['domain']].reset_index()
            M['label'] = y; M['apex'] = D['apex'].values
            C[name] = {}
            for k, f in (('fp', FP), ('pv', PV), ('b9', B9)):
                X, Xm = R.mat(D, f), R.mat(M, f)
                aucs = []
                for tr, te in S1:
                    p = R.fit(X[tr], y[tr]).predict_proba(Xm[te])[:, 1]
                    aucs.append(roc_auc_score(y[te], p))
                C[name][k] = float(np.mean(aucs))
            log('C %s: %s' % (name, json.dumps({k: round(v, 3) for k, v in C[name].items()})))
        M = D.copy()
        M.loc[M['label'] == 1, 'ns_a_as_decoupling'] = 0.0
        M.loc[M['label'] == 1, 'has_ns_asn'] = 0
        C['iii_ns_coupled'] = {}
        for k, f in (('fp', FP), ('pv', PV), ('b9', B9)):
            X, Xm = R.mat(D, f), R.mat(M, f)
            C['iii_ns_coupled'][k] = float(np.mean([roc_auc_score(y[te], R.fit(X[tr], y[tr]).predict_proba(Xm[te])[:, 1]) for tr, te in S1]))
        log('C iii: ' + json.dumps(C['iii_ns_coupled']))

        E = {}
        for k in (1, 2, 3, 6, 12, 24):
            first = R.prep(H[H['T'] == k]).set_index('domain').loc[D['domain']].reset_index()
            first['label'] = y; first['apex'] = D['apex'].values
            E[k] = {'first_k': MM.cv(first, FP, S1)['auc_mean'], 'random_k': []}
            for s in range(5):
                rng = np.random.RandomState(9000 + 10 * k + s)
                sub = {}
                for d in keep:
                    rr = snaps[d]; ks = sorted(rng.choice(sorted(rr), size=k, replace=False))
                    sub[d] = {j: rr[kk] for j, kk in enumerate(ks)}
                M = R.prep(build(sub, a.csv, a.patch, k, tmp, 'sub').query('T == %d' % k)).set_index('domain').loc[D['domain']].reset_index()
                M['label'] = y; M['apex'] = D['apex'].values
                E[k]['random_k'].append(MM.cv(M, FP, S1)['auc_mean'])
            log('E k=%d: first %.3f, random %s' % (k, E[k]['first_k'], [round(x, 3) for x in E[k]['random_k']]))
        res['E_random_rounds'] = E
    res['C_adversarial'] = C

    r1c = pd.read_csv(a.run1_csv)
    r1c['apex'] = r1c['domain'].astype(str).apply(lambda d: '.'.join(d.split('.')[-2:]))
    Dg = {}
    for cn, cdf in (('Full', r1c), ('Rotating', r1c[r1c['total_unique_ips'] >= 2].reset_index(drop=True))):
        X1, X2 = cdf[V2.BASE + V2.TRACK_A].values, cdf[V2.BASE + V2.TRACK_A + V2.TRACK_B].values
        yy, g = cdf['label'].values, cdf['apex'].values
        esc, fin = np.zeros(len(cdf), bool), np.zeros(len(cdf))
        for tr, te in StratifiedGroupKFold(n_splits=5).split(X1, yy, g):
            perm = np.random.RandomState(42).permutation(len(tr)); cut = int(0.8 * len(tr))
            tri, cal = tr[perm[:cut]], tr[perm[cut:]]
            m1 = HistGradientBoostingClassifier(random_state=42).fit(X1[tri], yy[tri])
            pc, pt = m1.predict_proba(X1[cal])[:, 1], m1.predict_proba(X1[te])[:, 1]
            q0, q1 = V2.exact_q(pc[yy[cal] == 0], 0.05), V2.exact_q(1 - pc[yy[cal] == 1], 0.05)
            e = ((pt <= q0).astype(int) + ((1 - pt) <= q1).astype(int)) != 1
            p2 = HistGradientBoostingClassifier(random_state=42).fit(X2[tr], yy[tr]).predict_proba(X2[te])[:, 1]
            esc[te] = e; fin[te] = np.where(e, p2, pt)
        e0, e1 = esc[yy == 0].mean(), esc[yy == 1].mean()
        pr = fin >= 0.5
        tpr, fpr = pr[yy == 1].mean(), pr[yy == 0].mean()
        Dg[cn] = {'escalated_benign': float(e0), 'escalated_malicious': float(e1), 'tpr': float(tpr), 'fpr': float(fpr),
                  'at_prevalence': {str(pi): {'probe_rate_pct': float(100 * (pi * e1 + (1 - pi) * e0)),
                                              'precision_pct': float(100 * pi * tpr / (pi * tpr + (1 - pi) * fpr))}
                                    for pi in (0.01, 0.001, 0.0001)}}
    res['D_gate_prevalence'] = Dg
    log('D ' + json.dumps(Dg))

    vf = pd.read_csv(a.vt_features).set_index('domain')
    ch = V2.answer_stats(a.ckpt, keep)
    F = {}
    for c in (0, 1):
        for nm, sel in (('changing', True), ('not_changing', False)):
            ds = [d for d in keep if lab[d] == c and ch[d][1] == sel]
            v = vf.loc[ds, 'vt_dns_overlap']
            F['%d_%s' % (c, nm)] = {'n': len(ds), 'snapshot_available': float(v.notna().mean()), 'mean_overlap': float(v.mean())}
    res['F_passive_crosscheck'] = F
    log('F ' + json.dumps(F))

    rot = Dg['Rotating']; full = Dg['Full']
    res['G_cost_per_10000_per_day'] = {
        'doh_queries_hourly': 10000 * 24, 'ns_lookups_once': 10000,
        'handshakes_all_domains_hourly': 10000 * 24,
        'handshakes_gate_full_cohort_like': float(10000 * 24 * (0.5 * full['escalated_benign'] + 0.5 * full['escalated_malicious'])),
        'handshakes_gate_at_1pct': float(10000 * 24 * full['at_prevalence']['0.01']['probe_rate_pct'] / 100)}
    log('G ' + json.dumps(res['G_cost_per_10000_per_day']))
    json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    log('wrote ' + a.out)


if __name__ == '__main__':
    main()
