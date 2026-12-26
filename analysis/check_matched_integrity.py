import json, sys, ipaddress, gzip
from collections import Counter, defaultdict
import pandas as pd
D = sys.argv[1]; out = sys.argv[2]
SLD = {'co','com','org','net','gov','edu','ac','or','ne','go','mil','nic','gob','gv','mp','police'}
def apex(d):
    p = d.lower().strip('.').split('.')
    return '.'.join(p[-3:]) if len(p) >= 3 and len(p[-1]) == 2 and p[-2] in SLD else '.'.join(p[-2:])
seed = pd.read_csv(f'{D}/matched_seed_48h.csv'); tab = pd.read_csv(f'{D}/longitudinal_fastflux_matched_48h.csv')
lab = dict(zip(seed.domain, seed.label)); pid = dict(zip(seed.domain, seed.pair_id)); lvl = dict(zip(seed.domain, seed.match_level))
rounds = defaultdict(set); hours = defaultdict(list); resolved = defaultdict(int); n_ips = defaultdict(list)
reserved_any = defaultdict(int); reserved_all = defaultdict(int); asn0 = Counter(); ipset = defaultdict(set)
first_round_ips = {}
for line in gzip.open(f'{D}/matched_checkpoints.jsonl.gz', 'rt', encoding='utf-8'):
    r = json.loads(line); d = r['domain']; k = r['round']; s = r['snapshot']
    rounds[k].add(d); hours[k].append(s['utc_hour'])
    ips = [x['ip'] for x in s.get('ips', [])]
    if ips: resolved[d] += 1
    ipset[d].update(ips)
    if k == 0: first_round_ips[d] = ips
    res = [ipaddress.ip_address(i).is_private or ipaddress.ip_address(i).is_reserved or ipaddress.ip_address(i).is_loopback or ipaddress.ip_address(i).is_unspecified for i in ips]
    if ips and any(res): reserved_any[d] += 1
    if ips and all(res): reserved_all[d] += 1
    for x in s.get('ips', []):
        if x.get('asn') in (0, None): asn0[x['ip']] += 1
R = {}
R['rounds'] = len(rounds); R['rows_per_round'] = sorted({len(v) for v in rounds.values()})
R['domains_match_seed'] = all(v == set(seed.domain) for v in rounds.values())
R['table_matches_seed'] = set(tab.domain) == set(seed.domain) and len(tab) == len(seed)
R['labels_match'] = all(lab[d] == l for d, l in zip(tab.domain, tab.label))
R['round_start_utc_hour'] = {k: round(min(v), 3) for k, v in sorted(hours.items()) if k in (0, 1, 23, 24, 46, 47)}
never = [d for d in seed.domain if resolved[d] == 0]
R['never_resolved'] = {'n': len(never), 'by_label': dict(Counter(lab[d] for d in never)), 'domains': never}
R['resolved_rounds_hist'] = {'all_48': sum(1 for d in seed.domain if resolved[d] == 48), 'lt_24': sum(1 for d in seed.domain if 0 < resolved[d] < 24)}
allres = [d for d in seed.domain if reserved_all[d] == resolved[d] and resolved[d] > 0]
R['only_reserved_addresses_every_answered_round'] = {'n': len(allres), 'by_label': dict(Counter(lab[d] for d in allres)), 'domains': allres}
r0res = [d for d in seed.domain if first_round_ips.get(d) and all(ipaddress.ip_address(i).is_private or ipaddress.ip_address(i).is_reserved or ipaddress.ip_address(i).is_loopback or ipaddress.ip_address(i).is_unspecified for i in first_round_ips[d])]
R['round1_reserved_only'] = {'n': len(r0res), 'by_label': dict(Counter(lab[d] for d in r0res))}
R['unenriched_ips_asn0'] = len(asn0)
prev = set(pd.read_csv(f'{D}/longitudinal_fastflux_48h_corrected.csv').domain.map(apex)) | set(pd.read_csv(f'{D}/longitudinal_fastflux_oot_48h_corrected.csv').domain.map(apex))
ov = [d for d in seed.domain if apex(d) in prev]
R['apex_in_earlier_collections'] = {'n': len(ov), 'by_label': dict(Counter(lab[d] for d in ov)), 'domains': ov}
ap = Counter(apex(d) for d in seed.domain)
R['apex_groups'] = {'n_groups': len(ap), 'largest': ap.most_common(8)}
mixed = [a for a in ap if len({lab[d] for d in seed.domain if apex(d) == a}) > 1]
R['apex_groups_with_both_classes'] = mixed
json.dump(R, open(out, 'w'), indent=1, default=str)
for k, v in R.items():
    if isinstance(v, dict) and 'domains' in v: v = {kk: vv for kk, vv in v.items() if kk != 'domains'}
    print(k, ':', v)
