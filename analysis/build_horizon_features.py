import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'collector'))
import fastflux_multisource_collector as collector
from fastflux_multisource_collector import extract_extended_features

FEATS = ['ttl_mean', 'ip_count_mean', 'total_unique_ips', 'asn_count', 'country_count',
         'ip_growth_ratio', 'domain_lex_entropy', 'idf_cidr', 'atme', 'tsd_centroid', 'tsd_hf_ratio',
         'transition_spectral_gap', 'ns_a_as_decoupling', 'diurnal_phase_coherence',
         'proxy_hop_inflation_iqr', 'cert_validity_days_mean', 'san_count_mean', 'eyeball_asn_ratio']
KEEP_IP = ('ip', 'asn', 'country', 'tz_hours', 'is_hosting', 'rtt_tcp_ms', 'ttfb_ms',
           'cert_validity_days', 'san_count')


def load_snapshots(path, domains):
    want = set(domains)
    snaps = {d: {} for d in want}
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            ev = json.loads(line)
            d = ev['domain']
            if d not in want:
                continue
            s = ev['snapshot']
            snaps[d][int(ev['round'])] = {'utc_hour': s['utc_hour'], 'ttl': s.get('ttl'),
                                          'ips': [{k: x.get(k) for k in KEEP_IP} for x in s.get('ips', [])]}
    return snaps


ASN_FEATS = ['asn_count', 'country_count', 'atme', 'eyeball_asn_ratio', 'diurnal_phase_coherence']
ENRICH_KEYS = ('asn', 'country', 'tz_hours', 'is_hosting')


def build_ip_map(snaps):
    votes = {}
    for by_r in snaps.values():
        for s in by_r.values():
            for x in s['ips']:
                if x.get('asn') not in (0, None):
                    key = tuple(x.get(k) for k in ENRICH_KEYS)
                    votes.setdefault(x['ip'], Counter())[key] += 1
    return {ip: dict(zip(ENRICH_KEYS, c.most_common(1)[0][0])) for ip, c in votes.items()}


def repair_snapshots(snap_list, ip_map):
    full, known = [], []
    for s in snap_list:
        ips_full, ips_known = [], []
        for x in s['ips']:
            y = dict(x)
            if y.get('asn') in (0, None):
                if y['ip'] in ip_map:
                    y.update(ip_map[y['ip']])
                else:
                    y['asn'] = None
            ips_full.append(y)
            if y['asn'] is not None:
                ips_known.append(y)
        full.append({**s, 'ips': ips_full})
        known.append({**s, 'ips': ips_known})
    return full, known


def recover_ns(d48, asn_counts):
    A = set(asn_counts)
    a = len(A)
    if d48 >= 1.0 - 1e-9:
        return set(), 'exact_disjoint'
    if d48 <= 1e-9:
        return set(A), 'exact_equal'
    cands = []
    for n in (1, 2):
        for k in range(1, min(n, a) + 1):
            if abs((1.0 - k / (a + n - k)) - d48) < 1e-6:
                cands.append((n, k))
    if not cands:
        return None, 'inconsistent'
    n, k = cands[0]
    ranked = [asn for asn, _ in sorted(asn_counts.items(), key=lambda t: (-t[1], str(t[0])))]
    N = set(ranked[:k])
    N |= {('__ns_only__', i) for i in range(n - k)}
    return N, 'assumed_overlap' if len(cands) == 1 else 'assumed_overlap_multi'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--checkpoints', required=True)
    ap.add_argument('--out', default='results/horizon_features.csv.gz')
    ap.add_argument('--report', default='results/horizon_features_report.json')
    ap.add_argument('--horizons', default='1,2,3,6,12,24,48')
    ap.add_argument('--repair-enrichment', action='store_true',
                    help='backfill failed ip-api lookups from other rounds; unknown otherwise')
    ap.add_argument('--ip-patch', default=None,
                    help='JSON from reenrich_failed_ips.py (or ip_patch_from_trace.py) for addresses never enriched '
                         'during the run; several files may be given, comma-separated')
    ap.add_argument('--write-table', default=None,
                    help='also write the longest horizon in the 23-column schema of the 48-hour table')
    ap.add_argument('--start-round', type=int, default=0,
                    help='first round of the window (e.g. 24 with --horizons 24 gives the second day)')
    ap.add_argument('--round-entropy', action='store_true',
                    help='round domain_lex_entropy to 10 decimals (removes hash-order noise)')
    ap.add_argument('--round-features', type=int, default=None,
                    help='round every feature to this many decimals (9 removes floating-point residue such as '
                         '5.7e-17 for an exact zero, which otherwise differs between collections)')
    ap.add_argument('--exact-eig', action='store_true',
                    help='use numpy eigenvalues (the 48-hour table used the pure-Python estimate)')
    a = ap.parse_args()
    collector.HAS_NUMPY = bool(a.exact_eig)
    H = [int(x) for x in a.horizons.split(',')]

    base = pd.read_csv(a.csv)
    snaps = load_snapshots(a.checkpoints, base['domain'])
    rows, status_by_dom, report = [], {}, {'horizons': H, 'ns_status': {}, 'missing_rounds': {},
                                           'repair_enrichment': bool(a.repair_enrichment)}
    ip_map = build_ip_map(snaps) if a.repair_enrichment else {}
    n_trace_backfill = len(ip_map)
    if a.repair_enrichment and a.ip_patch:
        report['ip_patch'] = []
        for pf in a.ip_patch.split(','):
            n0 = len(ip_map)
            patch = json.load(open(pf))
            for ip, v in patch['results'].items():
                if ip not in ip_map and v.get('asn') not in (0, None):
                    ip_map[ip] = {k: v[k] for k in ENRICH_KEYS}
            report['ip_patch'].append({'file': os.path.basename(pf), 'queried_utc': patch.get('queried_utc'),
                                       'source': patch.get('source', 'ip-api'), 'added': len(ip_map) - n0})
        if len(report['ip_patch']) == 1:
            report['ip_patch'] = report['ip_patch'][0]
    if a.repair_enrichment:
        obs = [x for by_r in snaps.values() for s in by_r.values() for x in s['ips']]
        failed = [x for x in obs if x.get('asn') in (0, None)]
        report['enrichment'] = {
            'address_observations': len(obs), 'failed_observations': len(failed),
            'failed_ips': len({x['ip'] for x in failed}),
            'failed_ips_repaired': len({x['ip'] for x in failed if x['ip'] in ip_map}),
            'failed_observations_still_unknown': sum(1 for x in failed if x['ip'] not in ip_map),
            'domains_with_failed_obs': sum(1 for by_r in snaps.values()
                                           if any(x.get('asn') in (0, None) for s in by_r.values() for x in s['ips']))}

    for _, r in base.iterrows():
        d = r['domain']
        by_r = snaps.get(d, {})
        a48 = Counter(x['asn'] for rr in sorted(by_r) for x in by_r[rr]['ips'])
        N, status = recover_ns(float(r['ns_a_as_decoupling']), a48)
        status_by_dom[d] = status
        for T in H:
            rec = {'domain': d, 'label': int(r['label']), 'cname_depth': int(r['cname_chain_depth']),
                   'ns_asns': list(N) if N is not None else [],
                   'snapshots': [by_r[t] for t in range(a.start_round, a.start_round + T) if t in by_r]}
            if not any(s['ips'] for s in rec['snapshots']):
                feats = {k: np.nan for k in FEATS}
                feats['observed'] = 0
            else:
                feats = extract_extended_features(rec)
                if N is None:
                    feats['ns_a_as_decoupling'] = float(r['ns_a_as_decoupling'])
                feats['observed'] = 1
                if a.repair_enrichment:
                    _, known = repair_snapshots(rec["snapshots"], ip_map)
                    fk = extract_extended_features({**rec, 'snapshots': known})
                    for k in ASN_FEATS:
                        feats[k] = fk[k]
            row = {'domain': d, 'label': int(r['label']), 'T': T,
                   'cname_chain_depth': float(r['cname_chain_depth']), 'ns_status': status,
                   'rounds_with_answers': sum(1 for s in rec['snapshots'] if s['ips'])}
            if a.round_entropy and feats.get('domain_lex_entropy') == feats.get('domain_lex_entropy'):
                feats['domain_lex_entropy'] = round(float(feats['domain_lex_entropy']), 10)
            row.update({k: feats[k] for k in FEATS})
            row['observed'] = feats['observed']
            rows.append(row)

    out = pd.DataFrame(rows)
    if a.round_features is not None:
        out[FEATS] = out[FEATS].astype(float).round(a.round_features)
        report['round_features'] = a.round_features
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    out.to_csv(a.out, index=False)

    st = pd.Series(status_by_dom)
    report['ns_status'] = {k: int(v) for k, v in st.value_counts().items()}
    amb = set(st[st.str.startswith('assumed')].index)
    for T in H:
        sub = out[(out['T'] == T) & out['domain'].isin(amb)]
        full = out[(out['T'] == max(H)) & out['domain'].isin(amb)].set_index('domain')
        changed = (sub.set_index('domain')['asn_count'] != full['asn_count']).sum()
        report['ns_status'][f'assumed_and_asn_set_differs_T{T}'] = int(changed)
        report['missing_rounds'][f'T{T}_unobserved_domains'] = int((out[out['T'] == T]['observed'] == 0).sum())

    if a.write_table:
        cols = list(base.columns)
        t = out[out['T'] == max(H)].set_index('domain').loc[base['domain']].reset_index()
        tab = base.copy()
        for k in FEATS:
            tab[k] = t[k].values
        tab[cols].to_csv(a.write_table, index=False)
        print('wrote', a.write_table)

    Tm = max(H)
    if a.start_round != 0:
        report['start_round'] = a.start_round
        with open(a.report, 'w') as f:
            json.dump(report, f, indent=1)
        print('wrote', a.out, a.report)
        return
    chk = out[out['T'] == Tm].set_index('domain')
    b = base.set_index('domain')
    val = {}
    for k in FEATS:
        x, y = chk[k].astype(float), b.loc[chk.index, k].astype(float)
        diff = np.abs(x - y)
        val[k] = {'max_abs_diff': float(np.nanmax(diff.values)) if len(diff) else None,
                  'n_mismatch_gt_1e-6': int((diff > 1e-6).sum())}
    report['validation_vs_48h_table'] = val
    with open(a.report, 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report['ns_status'], indent=1))
    print(json.dumps(report['missing_rounds'], indent=1))
    bad = {k: v for k, v in val.items() if v['n_mismatch_gt_1e-6']}
    print('validation mismatches at T=%d:' % Tm, bad if bad else 'none')
    print('wrote', a.out, a.report)


if __name__ == '__main__':
    main()
