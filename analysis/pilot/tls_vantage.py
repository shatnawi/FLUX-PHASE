import csv, json, sys, statistics as st
from collections import defaultdict


def load(p):
    per = defaultdict(lambda: {'n': 0, 'ok': 0, 'tcp': [], 'tcp_fail_tls': []})
    for line in open(p):
        e = json.loads(line)
        ips = e['snapshot']['ips']
        if not ips:
            continue
        x = ips[0]; d = per[e['domain']]
        d['n'] += 1
        ok = x.get('ttfb_ms') is not None
        d['ok'] += ok
        if x.get('rtt_tcp_ms') is not None:
            d['tcp'].append(x['rtt_tcp_ms'])
            if not ok:
                d['tcp_fail_tls'].append(x['rtt_tcp_ms'])
    return per


X, Y = load(sys.argv[1]), load(sys.argv[2])
lab = {r['domain']: r['label'] for r in csv.DictReader(open(sys.argv[3]))}
for cls, name in (('1', 'malicious'), ('0', 'benign')):
    ds = [d for d in X if d in Y and lab.get(d) == cls]
    rx = st.mean(X[d]['ok'] / X[d]['n'] for d in ds); ry = st.mean(Y[d]['ok'] / Y[d]['n'] for d in ds)
    tx = st.median(st.median(X[d]['tcp']) for d in ds if X[d]['tcp']); ty = st.median(st.median(Y[d]['tcp']) for d in ds if Y[d]['tcp'])
    nx = sum(X[d]['ok'] == 0 for d in ds); ny = sum(Y[d]['ok'] == 0 for d in ds)
    print(f'{name}: {len(ds)} domains | TLS ok per round X {100*rx:.1f}% Y {100*ry:.1f}% | median TCP connect X {tx:.0f} ms Y {ty:.0f} ms | never TLS X {nx} Y {ny}')
cands = []
for d in X:
    if d in Y and X[d]['ok'] == 0 and X[d]['n'] >= 6 and Y[d]['n'] >= 6 and Y[d]['ok'] / Y[d]['n'] >= 0.5:
        tcp = st.median(X[d]['tcp']) if X[d]['tcp'] else None
        cands.append((d, lab.get(d), X[d]['n'], round(Y[d]['ok'] / Y[d]['n'], 2), None if tcp is None else round(tcp)))
print(f'never completes TLS from X but does from Y in >=50% of rounds: {len(cands)} domains '
      f'({sum(c[1] == "1" for c in cands)} malicious)')
for c in sorted(cands, key=lambda c: (c[4] is None, c[4] or 0)):
    print('  ', c)
