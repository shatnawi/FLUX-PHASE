import argparse
import json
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

R = MF.R
VT = ['vt_jarm_match', 'vt_dns_overlap', 'vt_domain_age', 'vt_cert_age']
AVAIL = ['has_jarm', 'dns_before_start', 'has_creation', 'has_cert']
TRACK_A = ['idf_cidr', 'atme', 'tsd_centroid', 'tsd_hf_ratio', 'transition_spectral_gap', 'diurnal_phase_coherence']
TRACK_B = ['ns_a_as_decoupling', 'proxy_hop_inflation_iqr', 'has_ns_asn', 'has_tls']
MATCH = ['m_asn', 'm_ttl_band', 'm_multi', 'm_hosting']
HERE = os.path.dirname(os.path.abspath(__file__))


def fit_pred(Xtr, ytr, Xte, cat=None):
    Xtr = Xtr.copy()
    Xtr[:, np.isnan(Xtr).all(axis=0)] = 0.0
    m = HistGradientBoostingClassifier(random_state=42, categorical_features=cat).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def cv(df, feats, splits, cat=None):
    X, y = df[feats].values.astype(float), df['label'].values
    oof = np.full(len(df), np.nan)
    aucs, ntr, nte = [], [], []
    for tr, te in splits:
        p = fit_pred(X[tr], y[tr], X[te], cat)
        oof[te] = p
        aucs.append(float(roc_auc_score(y[te], p)))
        ntr.append(len(tr)); nte.append(len(te))
    return {'auc_mean': float(np.mean(aucs)), 'fold_auc': aucs, 'n_tr': float(np.mean(ntr)),
            'n_te': float(np.mean(nte)), 'oof': oof}


def nbt(a, b):
    return R.nb(np.subtract(a['fold_auc'], b['fold_auc']), b['n_tr'], b['n_te'])


def strip(d):
    return {k: v for k, v in d.items() if k != 'oof'}


def smd(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    s = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return float((x.mean() - y.mean()) / s) if s > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('h', 'csv', 'seed', 'checkpoints', 'ip_patch', 'vt_screen', 'vt_features', 'out'):
        ap.add_argument('--' + k.replace('_', '-'), required=True)
    ap.add_argument('--permutations', type=int, default=5)
    ap.add_argument('--n-boot', type=int, default=1000)
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)

    H = pd.read_csv(a.h)
    seed = pd.read_csv(a.seed)
    meta = seed.set_index('domain')
    vs = pd.read_csv(a.vt_screen)
    vf = pd.read_csv(a.vt_features)
    ALL = R.prep(H[H['T'] == 48]).merge(vf, on='domain', how='left')
    ALL['pair'] = ALL['domain'].map(meta['pair_id']).astype(int)
    ALL['level'] = ALL['domain'].map(meta['match_level']).astype(int)
    ALL['m_asn'] = pd.factorize(ALL['domain'].map(meta['asn']))[0].astype(float)
    ALL['m_ttl_band'] = ALL['domain'].map(meta['ttl_band']).map({'<=60': 0, '61-300': 1, '301-3600': 2, '>3600': 3}).astype(float)
    ALL['m_multi'] = ALL['domain'].map(meta['multi_address']).astype(float)
    ALL['m_hosting'] = ALL['domain'].map(meta['hosting']).astype(float)
    for c in AVAIL:
        ALL[c] = ALL[c].astype(float)
    flagged = set(vs.loc[vs['flagged'] == 1, 'pair_id'].astype(int))
    D = ALL[~ALL['pair'].isin(flagged)].reset_index(drop=True)
    FP, PV = R.SETS[R.FP], R.SETS[R.PV]
    dom_asn = MF.dominant_asn(a.checkpoints)
    asn_sets = defaultdict(set)
    for line in MF._open(a.checkpoints):
        r = json.loads(line)
        for x in r['snapshot'].get('ips', []):
            if x.get('asn') not in (0, None):
                asn_sets[r['domain']].add(int(x['asn']))

    def splits_for(df):
        s1 = list(StratifiedGroupKFold(n_splits=5).split(df, df['label'], df['apex']))
        asn = df['domain'].map(lambda d: dom_asn.get(d, 'unknown')).astype(str)
        prov = asn.where(asn.map(asn.value_counts()) >= 10, 'other').values
        s2 = list(GroupKFold(n_splits=5).split(df, df['label'], prov))
        return s1, s2, prov

    S1, S2, PROV = splits_for(D)
    res = {'n': int(len(D))}

    sets = {'matching_attributes': MATCH, 'age_only': ['vt_domain_age', 'vt_cert_age'], 'vt4_only': VT,
            'baseline_9': R.SETS[R.B9], 'trackA_only': TRACK_A, 'trackB_only': TRACK_B,
            'flux_phase_19': FP, 'flux_phase_19_vt4': FP + VT, 'passvm_6': PV, 'passvm_6_vt4': PV + VT}
    A = {}
    oofs = {}
    for sname, sp in (('M1', S1), ('M2', S2)):
        r = {}
        for k, f in sets.items():
            cat = [True, False, False, False] if k == 'matching_attributes' else None
            r[k] = cv(D, f, sp, cat)
        if sname == 'M1':
            oofs = {k: r[k]['oof'] for k in r}
        tests = {'fp19_vt4_minus_vt4': nbt(r['flux_phase_19_vt4'], r['vt4_only']),
                 'fp19_vt4_minus_passvm6_vt4': nbt(r['flux_phase_19_vt4'], r['passvm_6_vt4']),
                 'trackA_minus_trackB': nbt(r['trackA_only'], r['trackB_only'])}
        A[sname] = {'sets': {k: strip(v) for k, v in r.items()}, 'tests': tests}
        log('A %s: ' % sname + ', '.join('%s %.3f' % (k, v['auc_mean']) for k, v in r.items()))
        log('   tests ' + json.dumps({k: (round(v['mean'], 3), round(v['p'], 4)) for k, v in tests.items()}))
    res['A_ablation'] = A

    snaps = defaultdict(dict)
    for line in MF._open(a.checkpoints):
        r = json.loads(line)
        snaps[r['domain']][int(r['round'])] = r['snapshot']
    base = cv(D, FP, S1); baseA = cv(D, TRACK_A, S1)
    perm_res = []
    with tempfile.TemporaryDirectory() as tmp:
        for s in range(a.permutations):
            rng = np.random.RandomState(100 + s)
            ck = os.path.join(tmp, 'perm.jsonl')
            with open(ck, 'w') as f:
                for d in sorted(snaps):
                    rounds = sorted(snaps[d])
                    perm = rng.permutation(rounds)
                    for k, src in zip(rounds, perm):
                        new = dict(snaps[d][src]); new['utc_hour'] = snaps[d][k]['utc_hour']
                        f.write(json.dumps({'round': k, 'domain': d, 'snapshot': new}) + '\n')
            out = os.path.join(tmp, 'perm.csv.gz')
            subprocess.run([sys.executable, os.path.join(HERE, 'build_horizon_features.py'), '--csv', a.csv,
                            '--checkpoints', ck, '--out', out, '--report', os.path.join(tmp, 'r.json'),
                            '--repair-enrichment', '--ip-patch', a.ip_patch, '--exact-eig', '--round-entropy',
                            '--round-features', '9', '--horizons', '48'], check=True, capture_output=True)
            P = R.prep(pd.read_csv(out).query('T == 48'))
            P = P.set_index('domain').loc[D['domain']].reset_index()
            P['label'] = D['label'].values; P['apex'] = D['apex'].values
            changed = {c: float(np.mean(np.abs(P[c].values - D[c].values) > 1e-9)) for c in FP}
            fp = cv(P, FP, S1); ta = cv(P, TRACK_A, S1)
            t = nbt(base, fp)
            perm_res.append({'seed': 100 + s, 'fp19': fp['auc_mean'], 'trackA': ta['auc_mean'],
                             'fp19_original_minus_permuted': t, 'share_changed': changed})
            log('B perm %d: FP19 %.3f (original %.3f), Track A %.3f (original %.3f)' % (
                s, fp['auc_mean'], base['auc_mean'], ta['auc_mean'], baseA['auc_mean']))
    res['B_time_permutation'] = {'original_fp19': base['auc_mean'], 'original_trackA': baseA['auc_mean'],
                                 'runs': perm_res,
                                 'mean_fp19': float(np.mean([x['fp19'] for x in perm_res])),
                                 'mean_trackA': float(np.mean([x['trackA'] for x in perm_res]))}

    C = {}
    for name, lv in (('level_1', [1]), ('levels_1_2', [1, 2]), ('levels_1_3', [1, 2, 3]), ('all', [1, 2, 3, 4])):
        sub = D[D['level'].isin(lv)].reset_index(drop=True)
        sp = list(StratifiedGroupKFold(n_splits=5).split(sub, sub['label'], sub['apex']))
        f, p, b = cv(sub, FP, sp), cv(sub, PV, sp), cv(sub, R.SETS[R.B9], sp)
        C[name] = {'pairs': int(len(sub) // 2), 'fp19': f['auc_mean'], 'passvm': p['auc_mean'], 'baseline_9': b['auc_mean'],
                   'fp19_minus_passvm': nbt(f, p)}
        log('C %s (%d pairs): FP %.3f PASSVM %.3f diff %+.3f p %.3f' % (name, len(sub) // 2, f['auc_mean'], p['auc_mean'],
                                                                       C[name]['fp19_minus_passvm']['mean'], C[name]['fp19_minus_passvm']['p']))
    rounds_resolved = defaultdict(int)
    for d in snaps:
        rounds_resolved[d] = sum(1 for s in snaps[d].values() if s.get('ips'))
    D['rounds_resolved'] = D['domain'].map(rounds_resolved)
    D['subdomain'] = (D['domain'] != D['apex']).astype(float)
    D['multi_asn'] = D['domain'].map(lambda d: len(asn_sets.get(d, ())) >= 2).astype(float)
    bal_vars = {'same_asn_as_partner_by_design': None, 'm_ttl_band': 'TTL band at seeding',
                'm_multi': 'multi-address at seeding', 'm_hosting': 'hosting flag at seeding',
                'ttl_mean': 'mean TTL, 48 h', 'total_unique_ips': 'unique addresses, 48 h',
                'multi_asn': 'two or more ASNs, 48 h', 'rounds_resolved': 'rounds with an answer',
                'has_tls': 'TLS measurement', 'subdomain': 'name below its apex',
                'vt_domain_age': 'domain age (VirusTotal)', 'vt_cert_age': 'certificate age (VirusTotal)'}
    bal = {}
    for v, lab in bal_vars.items():
        if lab is None:
            continue
        x1, x0 = D.loc[D['label'] == 1, v], D.loc[D['label'] == 0, v]
        bal[v] = {'label': lab, 'mean_malicious': float(np.nanmean(x1)), 'mean_benign': float(np.nanmean(x0)), 'smd': smd(x1, x0)}
    C['balance'] = bal
    log('C balance: ' + ', '.join('%s %.2f' % (k, v['smd']) for k, v in bal.items()))
    res['C_matching'] = C

    pol = {'none': np.zeros(len(vs), bool), 'two_malicious': (vs['malicious'] >= 2).values,
           'canonical': (vs['flagged'] == 1).values, 'strict_any': ((vs['malicious'] >= 1) | (vs['suspicious'] >= 1)).values}
    Dd = {}
    for name, mask in pol.items():
        drop = set(vs.loc[mask, 'pair_id'].astype(int))
        sub = ALL[~ALL['pair'].isin(drop)].reset_index(drop=True)
        sp = list(StratifiedGroupKFold(n_splits=5).split(sub, sub['label'], sub['apex']))
        f, p = cv(sub, FP, sp), cv(sub, PV, sp)
        Dd[name] = {'pairs_deleted': len(drop), 'pairs_kept': int(len(sub) // 2), 'fp19': f['auc_mean'],
                    'passvm': p['auc_mean'], 'fp19_minus_passvm': nbt(f, p)}
        log('D %s: deleted %d, FP %.3f PASSVM %.3f diff %+.3f p %.3f' % (name, len(drop), f['auc_mean'], p['auc_mean'],
                                                                         Dd[name]['fp19_minus_passvm']['mean'], Dd[name]['fp19_minus_passvm']['p']))
    res['D_screening'] = Dd

    ind = cv(D, AVAIL, S1)
    complete = D[VT].notna().all(axis=1).values
    y = D['label'].values
    o_fp, o_fv = oofs['flux_phase_19'], oofs['flux_phase_19_vt4']
    E = {'indicators_only_auc': ind['auc_mean'],
         'complete_share_by_class': {int(k): float(v) for k, v in pd.Series(complete).groupby(y).mean().items()},
         'oof_auc_complete': {'fp19': float(roc_auc_score(y[complete], o_fp[complete])),
                              'fp19_vt4': float(roc_auc_score(y[complete], o_fv[complete])), 'n': int(complete.sum())},
         'oof_auc_incomplete': {'fp19': float(roc_auc_score(y[~complete], o_fp[~complete])),
                                'fp19_vt4': float(roc_auc_score(y[~complete], o_fv[~complete])), 'n': int((~complete).sum())}}
    sub = D[complete].reset_index(drop=True)
    sp = list(StratifiedGroupKFold(n_splits=5).split(sub, sub['label'], sub['apex']))
    f, fv = cv(sub, FP, sp), cv(sub, FP + VT, sp)
    E['cv_complete_only'] = {'n': int(len(sub)), 'fp19': f['auc_mean'], 'fp19_vt4': fv['auc_mean'], 'diff': nbt(fv, f)}
    log('E availability: indicators %.3f; complete n=%d FP %.3f +VT %.3f; incomplete OOF FP %.3f +VT %.3f' % (
        ind['auc_mean'], len(sub), f['auc_mean'], fv['auc_mean'], E['oof_auc_incomplete']['fp19'], E['oof_auc_incomplete']['fp19_vt4']))
    res['E_availability'] = E

    piv = pd.DataFrame({'pair': D['pair'], 'label': y, 'apex': D['apex'], 'level': D['level']})
    Fres = {}
    for k in ('flux_phase_19', 'passvm_6', 'vt4_only', 'flux_phase_19_vt4'):
        piv['s'] = oofs[k]
        w = piv.pivot_table(index='pair', columns='label', values='s')
        ap_m = piv[piv['label'] == 1].set_index('pair')['apex']
        lv = piv[piv['label'] == 1].set_index('pair')['level']
        win = (w[1] > w[0]).astype(float) + 0.5 * (w[1] == w[0])
        clusters = ap_m.loc[w.index].values
        uniq = np.unique(clusters); idx = {c: np.where(clusters == c)[0] for c in uniq}
        rng = np.random.RandomState(42); bs = []
        for _ in range(a.n_boot):
            ii = np.concatenate([idx[c] for c in rng.choice(uniq, len(uniq))])
            bs.append(win.values[ii].mean())
        Fres[k] = {'malicious_higher': float(win.mean()), 'ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                   'levels_1_3': float(win[lv.loc[w.index].values <= 3].mean()), 'level_4': float(win[lv.loc[w.index].values == 4].mean())}
    log('F pairs: ' + ', '.join('%s %.3f [%.3f, %.3f]' % (k, v['malicious_higher'], *v['ci']) for k, v in Fres.items()))
    res['F_pairs'] = Fres

    G = {}
    r2 = {k: cv(D, f, S2) for k, f in (('fp19', FP), ('passvm', PV), ('fp19_vt4', FP + VT))}
    groups = {}
    for g in np.unique(PROV):
        m = PROV == g
        if m.sum() >= 20 and len(np.unique(y[m])) == 2:
            groups[str(g)] = {'n': int(m.sum()), 'malicious': int(y[m].sum()),
                              **{k: float(roc_auc_score(y[m], v['oof'][m])) for k, v in r2.items()}}
    G['per_group'] = groups
    strict_keep = np.ones(len(D), bool)
    for tr, te in S2:
        train_asns = set().union(*[asn_sets.get(d, set()) for d in D['domain'].values[tr]])
        for i in te:
            if asn_sets.get(D['domain'].values[i], set()) & train_asns:
                strict_keep[i] = False
    G['strict_unseen'] = {'kept': int(strict_keep.sum()), 'dropped': int((~strict_keep).sum()),
                          **{k: float(roc_auc_score(y[strict_keep], v['oof'][strict_keep])) for k, v in r2.items()}}
    ops = {}
    for k, v in r2.items():
        pred = v['oof'] >= 0.5
        tp = int((pred & (y == 1)).sum()); fp_ = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
        ops[k] = {'recall': tp / (tp + fn), 'precision': tp / max(tp + fp_, 1), 'fpr': fp_ / (fp_ + tn),
                  'benign_alerts_per_10000_benign': 10000 * fp_ / (fp_ + tn), 'pooled_oof_auc': float(roc_auc_score(y, v['oof']))}
    G['operating_point_0_5'] = ops
    G['vt_incomplete_oof_auc'] = {k: float(roc_auc_score(y[~complete], v['oof'][~complete])) for k, v in r2.items()}
    log('G groups: ' + json.dumps({g: (v['n'], round(v['fp19'], 2), round(v['passvm'], 2), round(v['fp19_vt4'], 2)) for g, v in groups.items()}))
    log('G strict unseen: ' + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in G['strict_unseen'].items()}))
    log('G operating points: ' + json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in ops.items()}))
    res['G_unseen'] = G
    json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    log('wrote ' + a.out)


if __name__ == '__main__':
    main()
