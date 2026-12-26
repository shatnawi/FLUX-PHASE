import csv
import json
import sys
from collections import Counter, defaultdict

PROVIDERS = {13335: 'Cloudflare', 16509: 'Amazon', 14618: 'Amazon', 15169: 'Google', 396982: 'Google',
             20940: 'Akamai', 16625: 'Akamai', 54113: 'Fastly', 8075: 'Microsoft', 8068: 'Microsoft',
             24940: 'Hetzner', 16276: 'OVH', 14061: 'DigitalOcean', 63949: 'Akamai/Linode', 47583: 'Hostinger',
             46606: 'Unified Layer', 26496: 'GoDaddy', 398101: 'GoDaddy', 209242: 'Cloudflare (Spectrum)',
             22612: 'Namecheap', 19551: 'Incapsula/Imperva', 60068: 'CDN77', 212238: 'CDN77'}


def load(path):
    snaps = {}
    for line in open(path, encoding='utf-8'):
        if line.strip():
            ev = json.loads(line)
            snaps[(ev['domain'], int(ev['round']))] = ev['snapshot']
    return snaps


def main():
    a_path, c_path, seed_path, out_path = sys.argv[1:5]
    A, C = load(a_path), load(c_path)
    labels = {r['domain']: int(r['label']) for r in csv.DictReader(open(seed_path, encoding='utf-8'))}
    rounds = sorted({r for _, r in A} | {r for _, r in C})
    per_round = defaultdict(Counter)
    jacc = defaultdict(list)
    dom_union = {}
    prov_of = {}
    for d, lab in labels.items():
        ua, uc, asn_a, asn_c, asn_votes = set(), set(), set(), set(), Counter()
        for r in rounds:
            sa, sc = A.get((d, r)), C.get((d, r))
            ia = {x['ip'] for x in (sa or {}).get('ips', [])}
            ic = {x['ip'] for x in (sc or {}).get('ips', [])}
            k = per_round[lab]
            k['domain_rounds'] += 1
            if ia and ic:
                k['both'] += 1
            elif ia:
                k['A_only'] += 1
            elif ic:
                k['C_only'] += 1
            else:
                k['neither'] += 1
            for x in (sa or {}).get('ips', []) + (sc or {}).get('ips', []):
                if x.get('asn'):
                    asn_votes[x['asn']] += 1
            if not (ia and ic):
                ua |= ia; uc |= ic
                continue
            ua |= ia; uc |= ic
            j = len(ia & ic) / len(ia | ic)
            jacc[lab].append(j)
            k['same_addresses'] += ia == ic
            k['disjoint_addresses'] += not (ia & ic)
            aa = {x.get('asn') for x in sa['ips']}; ac = {x.get('asn') for x in sc['ips']}
            asn_a |= aa; asn_c |= ac
            k['same_asns'] += aa == ac
            k['same_countries'] += {x.get('country') for x in sa['ips']} == {x.get('country') for x in sc['ips']}
            k['same_ttl'] += sa.get('ttl') == sc.get('ttl')
            k['more_addresses_C'] += len(ic) > len(ia)
            k['more_addresses_A'] += len(ia) > len(ic)
            k['n_addr_A'] += len(ia); k['n_addr_C'] += len(ic)
            ta = sa['ips'][0].get('ttfb_ms') is not None
            tc = sc['ips'][0].get('ttfb_ms') is not None
            k['tls_A'] += ta; k['tls_C'] += tc; k['tls_both'] += ta and tc
        main_asn = asn_votes.most_common(1)[0][0] if asn_votes else None
        prov_of[d] = PROVIDERS.get(main_asn, 'other' if main_asn else 'none')
        dom_union[d] = {'label': lab, 'provider': prov_of[d], 'main_asn': main_asn,
                        'union_jaccard': (len(ua & uc) / len(ua | uc)) if (ua | uc) else None,
                        'same_union': ua == uc, 'n_union_A': len(ua), 'n_union_C': len(uc),
                        'same_asn_union': asn_a == asn_c}

    out = {'rounds': len(rounds), 'by_label': {}, 'by_provider': {}}
    for lab, k in per_round.items():
        both = max(k['both'], 1)
        out['by_label'][{1: 'malicious', 0: 'benign'}[lab]] = {
            'domain_rounds': k['domain_rounds'], 'answered_both': k['both'], 'A_only': k['A_only'],
            'C_only': k['C_only'], 'neither': k['neither'],
            'pct_same_addresses': 100 * k['same_addresses'] / both,
            'pct_disjoint_addresses': 100 * k['disjoint_addresses'] / both,
            'mean_jaccard': sum(jacc[lab]) / max(len(jacc[lab]), 1),
            'pct_same_asns': 100 * k['same_asns'] / both, 'pct_same_countries': 100 * k['same_countries'] / both,
            'pct_same_ttl': 100 * k['same_ttl'] / both,
            'mean_addresses_A': k['n_addr_A'] / both, 'mean_addresses_C': k['n_addr_C'] / both,
            'pct_rounds_more_addresses_C': 100 * k['more_addresses_C'] / both,
            'pct_rounds_more_addresses_A': 100 * k['more_addresses_A'] / both,
            'pct_tls_ok_A': 100 * k['tls_A'] / both, 'pct_tls_ok_C': 100 * k['tls_C'] / both}
    by_prov = defaultdict(list)
    for d, v in dom_union.items():
        by_prov[v['provider']].append(v)
    for p, vs in sorted(by_prov.items(), key=lambda t: -len(t[1])):
        js = [v['union_jaccard'] for v in vs if v['union_jaccard'] is not None]
        out['by_provider'][p] = {'domains': len(vs), 'malicious': sum(v['label'] for v in vs),
                                 'pct_same_union': 100 * sum(v['same_union'] for v in vs) / len(vs),
                                 'mean_union_jaccard': sum(js) / max(len(js), 1),
                                 'pct_same_asn_union': 100 * sum(v['same_asn_union'] for v in vs) / len(vs)}
    lab_split = defaultdict(list)
    for v in dom_union.values():
        lab_split[v['label']].append(v)
    out['per_domain_12h'] = {{1: 'malicious', 0: 'benign'}[lab]: {
        'domains': len(vs), 'pct_same_address_union': 100 * sum(v['same_union'] for v in vs) / len(vs),
        'pct_same_asn_union': 100 * sum(v['same_asn_union'] for v in vs) / len(vs),
        'median_union_jaccard': sorted(v['union_jaccard'] for v in vs if v['union_jaccard'] is not None)[
            len([v for v in vs if v['union_jaccard'] is not None]) // 2]} for lab, vs in lab_split.items()}
    out['domains'] = dom_union
    json.dump(out, open(out_path, 'w'), indent=1)
    show = {k: v for k, v in out.items() if k != 'domains'}
    print(json.dumps(show, indent=1))


if __name__ == '__main__':
    main()
