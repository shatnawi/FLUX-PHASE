import collections
import csv
import json
import sys

ckpt, table, out = sys.argv[1:4]
HOSTINGER, FIRST, LAST = 47583, 36, 42

label = {r['domain']: int(float(r['label'])) for r in csv.DictReader(open(table, encoding='utf-8'))}
countries = collections.defaultdict(lambda: collections.defaultdict(set))
asns = collections.defaultdict(collections.Counter)
for line in open(ckpt, encoding='utf-8'):
    e = json.loads(line)
    for ip in e['snapshot'].get('ips') or []:
        if ip.get('country') and ip['country'] != 'XX':
            countries[e['domain']][e['round']].add(ip['country'])
        if ip.get('asn'):
            asns[e['domain']][ip['asn']] += 1

hostinger = sorted(d for d in countries if label.get(d) == 1 and asns[d].most_common(1)[0][0] == HOSTINGER)
gained = []
for d in hostinger:
    before = set().union(*[c for r, c in countries[d].items() if r < FIRST])
    during = set().union(*[c for r, c in countries[d].items() if FIRST <= r <= LAST])
    if 'NL' in during and 'NL' not in before:
        gained.append(d)

res = {'malicious_hostinger_dominant': len(hostinger), 'rounds': [FIRST, LAST],
       'gained_netherlands_address': len(gained), 'domains': gained}
json.dump(res, open(out, 'w'), indent=1)
print(f"{len(gained)} of {len(hostinger)} malicious Hostinger-dominant domains gained a Netherlands address "
      f"in rounds {FIRST}-{LAST}")
