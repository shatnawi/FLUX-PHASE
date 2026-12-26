import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_9 = ['ttl_mean', 'ip_count_mean', 'total_unique_ips', 'asn_count', 'country_count',
          'ip_growth_ratio', 'domain_lex_entropy', 'eyeball_asn_ratio', 'cname_chain_depth']
TRACK_A = ['idf_cidr', 'atme', 'tsd_centroid', 'tsd_hf_ratio', 'transition_spectral_gap', 'diurnal_phase_coherence']
TRACK_B = ['ns_a_as_decoupling', 'proxy_hop_inflation_iqr', 'has_ns_asn', 'has_tls']
TRACK_B_NO_TIMING = ['ns_a_as_decoupling', 'has_ns_asn', 'has_tls']
SETS = [('Baseline_9', BASE_9), ('Stage1_15', BASE_9 + TRACK_A),
        ('Stage1_plus_FlagOnly_18', BASE_9 + TRACK_A + TRACK_B_NO_TIMING), ('Combined_19', BASE_9 + TRACK_A + TRACK_B)]


def lex_entropy(s):
    s = str(s).strip().lower()
    if not s:
        return 0.0
    p = np.array([s.count(c) / len(s) for c in sorted(set(s))])
    return round(float(-(p * np.log2(p)).sum()), 10)


def apex(d):
    return '.'.join(str(d).split('.')[-2:])


def nb_test(a, b, n_tr, n_te):
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    se = np.sqrt((1.0 / k + n_te / n_tr) * np.var(d, ddof=1))
    if se == 0:
        return {'mean': float(d.mean()), 't': 0.0, 'p': 1.0}
    t = d.mean() / se
    return {'mean': float(d.mean()), 't': float(t), 'p': float(2 * (1 - stats.t.cdf(abs(t), df=k - 1)))}


def eval_cv(df, feats, model_fn):
    X, y, g = df[feats].values, df['label'].values, df['apex'].values
    out = {k: [] for k in ('f1', 'auc', 'pr', 'fpr', 'ntr', 'nte')}
    for tr, te in StratifiedGroupKFold(n_splits=5).split(X, y, g):
        clf = model_fn().fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
        out['f1'].append(f1_score(y[te], pred, zero_division=0)); out['auc'].append(roc_auc_score(y[te], p))
        out['pr'].append(average_precision_score(y[te], p)); out['fpr'].append(100.0 * fp / max(fp + tn, 1))
        out['ntr'].append(len(tr)); out['nte'].append(len(te))
    return {'f1_mean': float(np.mean(out['f1'])), 'f1_sd': float(np.std(out['f1'], ddof=1)),
            'auc_mean': float(np.mean(out['auc'])), 'auc_sd': float(np.std(out['auc'], ddof=1)),
            'pr_auc_mean': float(np.mean(out['pr'])), 'fpr_mean': float(np.mean(out['fpr'])),
            'fpr_sd': float(np.std(out['fpr'], ddof=1)), 'fold_f1s': [float(x) for x in out['f1']],
            'n_tr': float(np.mean(out['ntr'])), 'n_te': float(np.mean(out['nte']))}


def load_48h(path):
    df = pd.read_csv(path)
    df['apex'] = df['domain'].map(apex)
    df['has_ns_asn'] = (df['ns_a_as_decoupling'] > 0).astype(int)
    df['has_tls'] = (df['proxy_hop_inflation_iqr'] > 0).astype(int)
    df.loc[df['has_tls'] == 0, 'proxy_hop_inflation_iqr'] = np.nan
    return df


def cohorts(df):
    return {'Full_48h': df,
            'Rotating_Cohort': df[df['total_unique_ips'] >= 2].copy(),
            'Hard_CDN_Mimicry': df[(df['ttl_mean'] <= 600) & (df['ip_count_mean'] >= 2)].copy(),
            'MultiASN_Flux': df[df['asn_count'] >= 2].copy()}


def part_a(C):
    hgb = lambda: HistGradientBoostingClassifier(random_state=42)
    res = {'cohorts': {}, 'sota': {}}
    for cname, cdf in C.items():
        r = {s: eval_cv(cdf, f, hgb) for s, f in SETS}
        n_tr, n_te = r['Combined_19']['n_tr'], r['Combined_19']['n_te']
        r['nb_p_comb_vs_base'] = nb_test(r['Combined_19']['fold_f1s'], r['Baseline_9']['fold_f1s'], n_tr, n_te)['p']
        r['nb_p_comb_vs_s1'] = nb_test(r['Combined_19']['fold_f1s'], r['Stage1_15']['fold_f1s'], n_tr, n_te)['p']
        res['cohorts'][cname] = r
        print(f"[A] {cname}: " + ", ".join(f"{s}={r[s]['f1_mean']:.4f}" for s, _ in SETS))
    models = {'HistGradientBoosting': hgb,
              'RandomForest': lambda: make_pipeline(SimpleImputer(strategy='median'),
                                                    RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1)),
              'Neural_MLP': lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                                  MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42))}
    try:
        import lightgbm as lgb
        models['LightGBM'] = lambda: lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=1)
    except ImportError:
        print('[A] lightgbm not installed; skipped')
    try:
        import xgboost as xgb
        models['XGBoost'] = lambda: xgb.XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=6, random_state=42,
                                                      eval_metric='logloss', n_jobs=1)
    except ImportError:
        print('[A] xgboost not installed; skipped')
    allf = SETS[-1][1]
    for cname in ['Full_48h', 'Rotating_Cohort', 'Hard_CDN_Mimicry']:
        res['sota'][cname] = {m: eval_cv(C[cname], allf, fn) for m, fn in models.items()}
    return res


def part_b(C, alphas=(0.05, 0.10)):
    s1f, s2f = SETS[1][1], SETS[-1][1]
    out = {}
    for cname in ['Full_48h', 'Rotating_Cohort']:
        df = C[cname]
        X1, X2, y, g = df[s1f].values, df[s2f].values, df['label'].values, df['apex'].values
        for alpha in alphas:
            acc = {k: [] for k in ('esc', 'single', 'both', 'empty', 'size', 'acc', 'cov0', 'cov1')}
            final = np.zeros(len(df))
            for tr, te in StratifiedGroupKFold(n_splits=5).split(X1, y, g):
                ptr, cal = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X1[tr], y[tr], g[tr]))
                ptr, cal = tr[ptr], tr[cal]
                m1 = HistGradientBoostingClassifier(random_state=42).fit(X1[ptr], y[ptr])
                pc, pt = m1.predict_proba(X1[cal])[:, 1], m1.predict_proba(X1[te])[:, 1]
                s0, s1 = pc[y[cal] == 0], 1.0 - pc[y[cal] == 1]
                q0 = np.quantile(s0, min(1.0, (1 - alpha) * (1 + 1 / len(s0))))
                q1 = np.quantile(s1, min(1.0, (1 - alpha) * (1 + 1 / len(s1))))
                in0, in1 = pt <= q0, (1.0 - pt) <= q1
                size = in0.astype(int) + in1.astype(int)
                amb = size != 1
                m2 = HistGradientBoostingClassifier(random_state=42).fit(X2[tr], y[tr])
                final[te] = np.where(amb, m2.predict_proba(X2[te])[:, 1], pt)
                acc['esc'].append(100 * amb.mean()); acc['single'].append(100 * (size == 1).mean())
                acc['both'].append(100 * (size == 2).mean()); acc['empty'].append(100 * (size == 0).mean())
                acc['size'].append(size.mean())
                if (~amb).any():
                    acc['acc'].append(100 * (in1[~amb].astype(int) == y[te][~amb]).mean())
                acc['cov0'].append(100 * in0[y[te] == 0].mean()); acc['cov1'].append(100 * in1[y[te] == 1].mean())
            pred = (final >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
            key = f"{cname}_a{alpha}"
            out[key] = {'alpha': alpha, 'escalation_pct': float(np.mean(acc['esc'])), 'singleton_pct': float(np.mean(acc['single'])),
                        'both_pct': float(np.mean(acc['both'])), 'empty_pct': float(np.mean(acc['empty'])),
                        'avg_set_size': float(np.mean(acc['size'])), 'stage1_acc_pct': float(np.mean(acc['acc'])),
                        'cov_benign_pct': float(np.mean(acc['cov0'])), 'cov_malicious_pct': float(np.mean(acc['cov1'])),
                        'overall_f1': float(f1_score(y, pred)), 'overall_auc': float(roc_auc_score(y, final)),
                        'overall_fpr_pct': float(100 * fp / (fp + tn))}
            print(f"[B] {key}: resolved {out[key]['singleton_pct']:.2f}%, acc {out[key]['stage1_acc_pct']:.2f}%, "
                  f"cov {out[key]['cov_benign_pct']:.1f}/{out[key]['cov_malicious_pct']:.1f}")
    return out


def two_round_features(ckpt_path, domains, rounds=(0, 1)):
    want = set(domains)
    snaps = {}
    with open(ckpt_path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev['round'] in rounds and ev['domain'] in want:
                snaps.setdefault(ev['domain'], {})[ev['round']] = ev['snapshot']
    rows = []
    for d, by_r in snaps.items():
        s = [by_r.get(r) for r in rounds]
        ipsets = [{x['ip'] for x in (sn or {}).get('ips', [])} for sn in s]
        if not any(ipsets):
            continue
        ttls = [sn['ttl'] for sn in s if sn and sn.get('ttl') is not None]
        asns = {x.get('asn') for sn in s if sn for x in sn.get('ips', [])}
        rows.append({'domain': d, 'ttl_mean': float(np.mean(ttls)) if ttls else 0.0,
                     'total_unique_ips': len(set().union(*ipsets)), 'asn_count': len(asns),
                     'rotated': int(bool(ipsets[0]) and bool(ipsets[1]) and ipsets[0] != ipsets[1]),
                     'domain_lex_entropy': lex_entropy(d)})
    return pd.DataFrame(rows)


def part_c(C, ckpt, vt_path, pool_path):
    rot = C['Rotating_Cohort']
    tr = two_round_features(ckpt, rot['domain']).merge(rot[['domain', 'label']], on='domain')
    pool = pd.read_csv(pool_path)
    pool['domain_lex_entropy'] = pool['domain'].map(lex_entropy)
    pool['rotated'] = pool['rotated'].astype(int)
    vt = set(pd.read_csv(vt_path)['domain'].astype(str).str.lower())
    y_pool = pool['domain'].str.lower().isin(vt).astype(int).values
    out = {'n_train': int(len(tr)), 'n_pool': int(len(pool)), 'n_vt': int(y_pool.sum())}
    for name, feats in [('two_round_4', ['ttl_mean', 'total_unique_ips', 'asn_count', 'domain_lex_entropy']),
                        ('two_round_4_plus_rotated', ['ttl_mean', 'total_unique_ips', 'asn_count', 'domain_lex_entropy', 'rotated'])]:
        m = HistGradientBoostingClassifier(random_state=42).fit(tr[feats].values, tr['label'].values)
        p = m.predict_proba(pool[feats].values)[:, 1]
        out[name] = {'vt_recall_at_05': float(100 * (p[y_pool == 1] >= 0.5).mean()),
                     'non_vt_flagged_at_05': float(100 * (p[y_pool == 0] >= 0.5).mean()),
                     'vt_mean_prob': float(p[y_pool == 1].mean()), 'non_vt_mean_prob': float(p[y_pool == 0].mean()),
                     'pool_roc_auc_vt_vs_unconfirmed': float(roc_auc_score(y_pool, p)) if 0 < y_pool.sum() < len(y_pool) else None}
        print(f"[C] {name}: VT recall {out[name]['vt_recall_at_05']:.1f}% vs unconfirmed {out[name]['non_vt_flagged_at_05']:.1f}%, "
              f"pool AUC {out[name]['pool_roc_auc_vt_vs_unconfirmed']}")
    out['train_rotated_share'] = {'malicious': float(tr.loc[tr.label == 1, 'rotated'].mean()),
                                  'benign': float(tr.loc[tr.label == 0, 'rotated'].mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--checkpoints')
    ap.add_argument('--vt')
    ap.add_argument('--pool', default='data/verified_pivoted_fastflux_balanced.csv')
    ap.add_argument('--out', default='results/round3_open_items.json')
    ap.add_argument('--skip', default='')
    a = ap.parse_args()
    skip = set(x.strip().upper() for x in a.skip.split(',') if x.strip())
    C = cohorts(load_48h(a.csv))
    res = {'config': {'baseline': BASE_9, 'track_a': TRACK_A, 'track_b': TRACK_B}}
    if 'A' not in skip:
        res['A_base9'] = part_a(C)
    if 'B' not in skip:
        res['B_conformal_grouped_calibration'] = part_b(C)
    if 'C' not in skip:
        if not (a.checkpoints and a.vt):
            raise SystemExit('Part C needs --checkpoints and --vt (or pass --skip C)')
        res['C_transfer_two_round'] = part_c(C, a.checkpoints, a.vt, a.pool)
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
