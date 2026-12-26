import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_matched_final as M

R = M.R
START = datetime(2026, 12, 3, 21, 53, tzinfo=timezone.utc).timestamp()
VT = ['vt_jarm_match', 'vt_dns_overlap', 'vt_domain_age', 'vt_cert_age']


def ts(s):
    try:
        return datetime.strptime(s, '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()
    except Exception:
        return None


def vt_features(raw_paths, domains, dom_asn, addr48):
    rec = {}
    for p in raw_paths:
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            rec[r['query']] = r.get('data', {}).get('attributes', {}) if r['status'] == 'ok' else {}
    jarm = {d: rec.get(d, {}).get('jarm') or None for d in domains}
    by_asn = defaultdict(Counter)
    for d in domains:
        if jarm[d] and d in dom_asn:
            by_asn[dom_asn[d]][jarm[d]] += 1
    rows, presence = [], []
    for d in domains:
        a = rec.get(d, {})
        f = {'domain': d}
        if jarm[d] and d in dom_asn:
            c = by_asn[dom_asn[d]].copy()
            c[jarm[d]] -= 1
            c = +c
            f['vt_jarm_match'] = float(c.most_common(1)[0][0] == jarm[d]) if c else np.nan
        else:
            f['vt_jarm_match'] = np.nan
        dd = a.get('last_dns_records_date')
        vals = {x.get('value') for x in (a.get('last_dns_records') or []) if x.get('type') in ('A', 'AAAA')}
        if dd and dd < START and vals and addr48.get(d):
            f['vt_dns_overlap'] = len(addr48[d] & vals) / len(addr48[d])
        else:
            f['vt_dns_overlap'] = np.nan
        cd = a.get('creation_date')
        f['vt_domain_age'] = (START - cd) / 86400 if cd and 0 < cd <= START else np.nan
        nb = ts(((a.get('last_https_certificate') or {}).get('validity') or {}).get('not_before', ''))
        f['vt_cert_age'] = (START - nb) / 86400 if nb and nb <= START else np.nan
        rows.append(f)
        presence.append({'domain': d, 'has_jarm': bool(jarm[d]), 'has_dns': bool(vals),
                         'dns_before_start': bool(dd and dd < START), 'has_creation': bool(cd),
                         'has_cert': bool(a.get('last_https_certificate'))})
    return pd.DataFrame(rows), pd.DataFrame(presence)


def cvx(df, feats, splitter, groups):
    X, y = R.mat(df, feats), df['label'].values
    aucs, ntr, nte = [], [], []
    for tr, te in splitter.split(X, y, groups):
        p = R.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(float(roc_auc_score(y[te], p)))
        ntr.append(len(tr)); nte.append(len(te))
    return {'auc_mean': float(np.mean(aucs)), 'fold_auc': aucs, 'n_tr': float(np.mean(ntr)), 'n_te': float(np.mean(nte))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--h', required=True)
    ap.add_argument('--seed', required=True)
    ap.add_argument('--checkpoints', required=True)
    ap.add_argument('--vt-screen', required=True)
    ap.add_argument('--vt-raw', nargs='+', default=None, help='stored VirusTotal reports (vt_raw_*.jsonl); not redistributed')
    ap.add_argument('--vt-features', default=None, help='per-domain VT features written by --write-vt-features')
    ap.add_argument('--write-vt-features', default=None, help='write the per-domain VT features to this CSV')
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    H = pd.read_csv(a.h)
    seed = pd.read_csv(a.seed)
    pair = dict(zip(seed['domain'], seed['pair_id'].astype(int)))
    level = dict(zip(seed['domain'], seed['match_level'].astype(str)))
    vs = pd.read_csv(a.vt_screen)
    flagged = set(vs.loc[vs['flagged'] == 1, 'pair_id'].astype(int))
    D = R.prep(H[H['T'] == 48])
    D = D[~D['domain'].map(pair).isin(flagged)].reset_index(drop=True)
    res = {'n': int(len(D)), 'malicious': int(D['label'].sum())}
    FP, PV, FC = R.FP, R.PV, R.FC

    sens = {}
    for name, sub in (('all_pairs', D), ('levels_1_3', D[D['domain'].map(level).isin(['1', '2', '3'])].reset_index(drop=True))):
        reps = []
        for r in range(a.repeats):
            sp = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r)
            f = cvx(sub, R.SETS[FP], sp, sub['apex'].values)
            p = cvx(sub, R.SETS[PV], sp, sub['apex'].values)
            t = R.nb(np.subtract(f['fold_auc'], p['fold_auc']), f['n_tr'], f['n_te'])
            reps.append({'seed': r, 'fp': f['auc_mean'], 'passvm': p['auc_mean'], 'diff': t['mean'], 'p': t['p'],
                         'folds_fp_ahead': t['folds_pos']})
        d = [x['diff'] for x in reps]
        sens[name] = {'repeats': reps, 'diff_mean': float(np.mean(d)), 'diff_min': float(np.min(d)),
                      'diff_max': float(np.max(d)), 'share_p_below_05': float(np.mean([x['p'] < 0.05 for x in reps])),
                      'folds_fp_ahead_total': int(sum(x['folds_fp_ahead'] for x in reps)),
                      'folds_total': 5 * a.repeats}
        print('split sensitivity %s: diff mean %+.3f (range %+.3f to %+.3f), p<0.05 in %.0f%% of splits, FP ahead in %d/%d folds'
              % (name, sens[name]['diff_mean'], sens[name]['diff_min'], sens[name]['diff_max'],
                 100 * sens[name]['share_p_below_05'], sens[name]['folds_fp_ahead_total'], 5 * a.repeats), flush=True)
    res['split_sensitivity'] = sens

    dom_asn = M.dominant_asn(a.checkpoints)
    addr48 = defaultdict(set)
    for line in M._open(a.checkpoints):
        r = json.loads(line)
        addr48[r['domain']].update(x['ip'] for x in r['snapshot'].get('ips', []))
    all_domains = sorted(seed['domain'])
    if a.vt_raw:
        F, P = vt_features(a.vt_raw, all_domains, dom_asn, addr48)
        if a.write_vt_features:
            F.merge(P, on='domain').to_csv(a.write_vt_features, index=False)
    elif a.vt_features:
        FP_ = pd.read_csv(a.vt_features)
        F, P = FP_[['domain'] + VT], FP_[['domain', 'has_jarm', 'has_dns', 'dns_before_start', 'has_creation', 'has_cert']]
    else:
        sys.exit('give --vt-raw or --vt-features')
    D = D.merge(F, on='domain', how='left')
    Pd = P[P['domain'].isin(set(D['domain']))].merge(D[['domain', 'label']], on='domain')
    res['vt_field_presence_by_class'] = {c: {int(k): float(v) for k, v in Pd.groupby('label')[c].mean().items()}
                                         for c in ('has_jarm', 'has_dns', 'dns_before_start', 'has_creation', 'has_cert')}
    res['vt_feature_missing_by_class'] = {f: {int(k): float(v) for k, v in D.groupby('label')[f].apply(lambda s: s.isna().mean()).items()}
                                          for f in VT}
    res['vt_feature_median_by_class'] = {f: {int(k): (None if np.isnan(v) else float(v)) for k, v in D.groupby('label')[f].median().items()}
                                         for f in VT}
    uni = {}
    for f in VT:
        x = D[[f, 'label']].dropna()
        uni[f] = {'n': int(len(x)), 'auc_alone_where_present': float(roc_auc_score(x['label'], x[f])) if x['label'].nunique() == 2 else None}
    res['vt_univariate'] = uni
    print('VT missing by class:', {f: {k: round(v, 2) for k, v in m.items()} for f, m in res['vt_feature_missing_by_class'].items()}, flush=True)
    print('VT univariate AUC where present:', {f: round(v['auc_alone_where_present'], 3) for f, v in uni.items()}, flush=True)

    fp = R.SETS[FP]
    variants = {'FP19': fp, 'FP19+VT4': fp + VT, 'FPcert21': R.SETS[FC], 'FPcert21+VT4': R.SETS[FC] + VT,
                'VT4_only': VT, 'FP19+VT_noage': fp + ['vt_jarm_match', 'vt_dns_overlap', 'vt_cert_age']}
    for f in VT:
        variants['FP19+' + f] = fp + [f]
    asn = D['domain'].map(lambda d: dom_asn.get(d, 'unknown')).astype(str)
    prov = asn.where(asn.map(asn.value_counts()) >= 10, 'other').values
    out = {}
    for split_name, sp, g in (('M1_apex', StratifiedGroupKFold(n_splits=5), D['apex'].values),
                              ('M2_provider', GroupKFold(n_splits=5), prov)):
        r = {k: cvx(D, v, sp, g) for k, v in variants.items()}
        tests = {}
        for k in variants:
            base = 'FPcert21' if k.startswith('FPcert21+') else 'FP19'
            if k in ('FP19', 'FPcert21', 'VT4_only'):
                continue
            tests[k + '_minus_' + base] = R.nb(np.subtract(r[k]['fold_auc'], r[base]['fold_auc']), r[base]['n_tr'], r[base]['n_te'])
        out[split_name] = {'sets': r, 'tests': tests}
        print(split_name, {k: round(v['auc_mean'], 3) for k, v in r.items()}, flush=True)
        print('   ', {k: (round(v['mean'], 3), round(v['p'], 3)) for k, v in tests.items()}, flush=True)
    res['vt_models'] = out
    json.dump(res, open(a.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
