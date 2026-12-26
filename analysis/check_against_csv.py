import argparse
import json
import re
import statistics

import numpy as np
import pandas as pd


def apex(d):
    return '.'.join(str(d).split('.')[-2:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--checkpoints')
    ap.add_argument('--log')
    ap.add_argument('--vt')
    ap.add_argument('--pool')
    ap.add_argument('--out', default='results/data_checks.json')
    a = ap.parse_args()

    d = pd.read_csv(a.csv)
    mal, ben = d[d.label == 1], d[d.label == 0]
    rc = d[d.total_unique_ips >= 2]
    hc = d[(d.ttl_mean <= 600) & (d.ip_count_mean >= 2)]
    ma = d[d.asn_count >= 2]
    out = {
        'n_domains': len(d), 'n_malicious': len(mal), 'n_benign': len(ben),
        'mal_single_ip': int((mal.total_unique_ips == 1).sum()),
        'mal_single_ip_pct': 100 * float((mal.total_unique_ips == 1).mean()),
        'mal_rotating': int((mal.total_unique_ips >= 2).sum()), 'mal_ge3': int((mal.total_unique_ips >= 3).sum()),
        'mal_rot_ttl600': int(((mal.total_unique_ips >= 2) & (mal.ttl_mean <= 600)).sum()),
        'cohorts': {nm: {'n': len(c), 'mal': int((c.label == 1).sum()), 'ben': int((c.label == 0).sum()),
                         'apexes': int(c.domain.map(apex).nunique())}
                    for nm, c in [('Full_48h', d), ('Rotating_Cohort', rc), ('Hard_CDN_Mimicry', hc), ('MultiASN_Flux', ma)]},
        'unique_ips': {
            'full_mean_mal': float(mal.total_unique_ips.mean()), 'full_mean_ben': float(ben.total_unique_ips.mean()),
            'rot_mean_mal': float(rc[rc.label == 1].total_unique_ips.mean()), 'rot_mean_ben': float(rc[rc.label == 0].total_unique_ips.mean()),
            'rot_median_mal': float(rc[rc.label == 1].total_unique_ips.median()), 'rot_median_ben': float(rc[rc.label == 0].total_unique_ips.median()),
            'rot_max_mal': float(rc[rc.label == 1].total_unique_ips.max()), 'rot_max_ben': float(rc[rc.label == 0].total_unique_ips.max())},
        'tls_measured_pct': 100 * float((d.proxy_hop_inflation_iqr > 0).mean()),
        'ns_decoupled_pct': 100 * float((d.ns_a_as_decoupling > 0).mean()),
        'rot_no_tls_pct': {'benign': 100 * float((rc[rc.label == 0].proxy_hop_inflation_iqr <= 0).mean()),
                           'malicious': 100 * float((rc[rc.label == 1].proxy_hop_inflation_iqr <= 0).mean())},
        'cname_chain_depth': {str(k): int(v) for k, v in d.cname_chain_depth.value_counts().items()},
        'cert_validity_populated': int((d.cert_validity_days_mean > 0).sum()),
        'cert_validity_populated_pct': 100 * float((d.cert_validity_days_mean > 0).mean()),
        'rdap_constant': bool(d.rdap_domain_age_days.nunique() == 1), 'ct_constant': bool(d.ct_cert_count.nunique() == 1),
        'diurnal_quantiles': {str(q): float(d.diurnal_phase_coherence.quantile(q)) for q in (0.5, 0.75, 0.9, 0.99)},
    }
    if a.log:
        secs = [float(x) for x in re.findall(r'saved \(\d+ rows .*?\) in ([0-9.]+)s', open(a.log).read())]
        out['round_minutes'] = {'n': len(secs), 'median': statistics.median(secs) / 60, 'min': min(secs) / 60, 'max': max(secs) / 60}
    if a.checkpoints:
        first24 = {}
        rounds = set()
        with open(a.checkpoints, encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                ev = json.loads(line)
                rounds.add(ev['round'])
                if ev['round'] < 24:
                    first24.setdefault(ev['domain'], set()).update(x['ip'] for x in ev['snapshot']['ips'])
        lab = dict(zip(d.domain, d.label))
        out['checkpoint_rounds'] = len(rounds)
        out['mal_rotating_first24'] = int(sum(1 for dom, ips in first24.items() if lab.get(dom) == 1 and len(ips) >= 2))
    if a.vt and a.pool:
        vt = pd.read_csv(a.vt)
        pool = pd.read_csv(a.pool)
        inv = pool.domain.isin(set(vt.domain))
        out['vt'] = {'n': len(vt), 'apexes': int(vt.apex.nunique()), 'in_pool': int(inv.sum()),
                     'rotated': int(pool[inv].rotated.sum()), 'asn2': int((pool[inv].asn_count >= 2).sum()),
                     'pool_in_threat_feed': int(pool.in_threat_feed.sum())}
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
