import argparse
import cmath
import concurrent.futures
import contextlib
import csv
import io
import json
import math
import os
import socket
import ssl
import struct
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from typing import Dict, List, Optional

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

USER_AGENT = "FLUX-PHASE-Research/1.0 (+mailto:ahmedshatnawi@just.edu.jo)"
_CACHE_LOCK = threading.Lock()
_GEO_LOCK_PATH = None
EGRESS_URL = "https://www.cloudflare.com/cdn-cgi/trace"


def egress_info() -> Dict:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        req = urllib.request.Request(EGRESS_URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=6) as resp:
            text = resp.read().decode("utf-8", "replace")
        kv = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
        return {"utc": now, "loc": kv.get("loc"), "colo": kv.get("colo")}
    except Exception as e:
        return {"utc": now, "error": f"{type(e).__name__}: {e}"[:160]}


@contextlib.contextmanager
def _geo_lock():
    if not _GEO_LOCK_PATH:
        yield
        return
    import fcntl
    with open(_GEO_LOCK_PATH, "a") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

FIELDNAMES = [
    "domain", "label", "ttl_mean", "ip_count_mean", "total_unique_ips",
    "asn_count", "country_count", "ip_growth_ratio", "domain_lex_entropy",
    "idf_cidr", "atme", "tsd_centroid", "tsd_hf_ratio",
    "transition_spectral_gap", "ns_a_as_decoupling", "diurnal_phase_coherence",
    "proxy_hop_inflation_iqr", "rdap_domain_age_days", "ct_cert_count",
    "cert_validity_days_mean", "san_count_mean", "cname_chain_depth",
    "eyeball_asn_ratio",
]


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    if HAS_NUMPY:
        return float(np.percentile(vals, q))
    s = sorted(vals)
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def _ols_slope(xs: List[float], ys: List[float]) -> float:
    if HAS_NUMPY:
        return float(np.polyfit(xs, ys, 1)[0])
    mx, my = _mean(xs), _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-12 else 0.0


def _rfft_power_and_freqs(sig: List[float]) -> tuple:
    if HAS_NUMPY:
        s = np.array(sig) - np.mean(sig)
        pwr = np.abs(np.fft.rfft(s)) ** 2
        freqs = np.fft.rfftfreq(len(s), d=1.0)
        return [float(x) for x in pwr], [float(x) for x in freqs]
    n = len(sig)
    m = _mean(sig)
    s = [x - m for x in sig]
    pwr, freqs = [], []
    for k in range(n // 2 + 1):
        re = sum(s[t] * math.cos(2.0 * math.pi * k * t / n) for t in range(n))
        im = -sum(s[t] * math.sin(2.0 * math.pi * k * t / n) for t in range(n))
        pwr.append(re * re + im * im)
        freqs.append(k / float(n))
    return pwr, freqs


def _stationary_dist(P: List[List[float]]) -> List[float]:
    n = len(P)
    pi = [1.0 / n] * n
    for _ in range(150):
        nxt = [sum(pi[i] * P[i][j] for i in range(n)) for j in range(n)]
        s = sum(nxt)
        if s > 1e-12:
            nxt = [x / s for x in nxt]
        pi = nxt
    return pi


def _second_eig_mag(P: List[List[float]]) -> float:
    if HAS_NUMPY:
        mags = np.sort(np.abs(np.linalg.eigvals(np.array(P))))[::-1]
        return float(mags[1]) if len(mags) > 1 else 0.0
    n = len(P)
    if n <= 1:
        return 0.0
    pi = _stationary_dist(P)
    D = [[P[i][j] - pi[j] for j in range(n)] for i in range(n)]
    v1 = [math.sin(i + 1.0) for i in range(n)]
    v2 = [math.cos(i + 1.0) for i in range(n)]
    def _norm(v):
        nm = math.sqrt(sum(x * x for x in v))
        return [x / nm for x in v] if nm > 1e-12 else v
    v1 = _norm(v1)
    v2 = _norm([v2[i] - sum(v1[k] * v2[k] for k in range(n)) * v1[i] for i in range(n)])
    for _ in range(60):
        w1 = [sum(D[i][j] * v1[j] for j in range(n)) for i in range(n)]
        w2 = [sum(D[i][j] * v2[j] for j in range(n)) for i in range(n)]
        q1 = _norm(w1)
        proj = sum(q1[i] * w2[i] for i in range(n))
        q2 = _norm([w2[i] - proj * q1[i] for i in range(n)])
        v1, v2 = q1, q2
    Dv1 = [sum(D[i][j] * v1[j] for j in range(n)) for i in range(n)]
    Dv2 = [sum(D[i][j] * v2[j] for j in range(n)) for i in range(n)]
    a = sum(v1[i] * Dv1[i] for i in range(n))
    b = sum(v1[i] * Dv2[i] for i in range(n))
    c = sum(v2[i] * Dv1[i] for i in range(n))
    d = sum(v2[i] * Dv2[i] for i in range(n))
    tr = a + d
    det = a * d - b * c
    disc = cmath.sqrt(tr * tr - 4.0 * det)
    l1 = abs((tr + disc) / 2.0)
    l2 = abs((tr - disc) / 2.0)
    return float(max(l1, l2))


def _round_floats(row: Dict, digits: int = 9) -> Dict:
    return {k: (round(v, digits) if isinstance(v, float) else v) for k, v in row.items()}


def _write_csv(rows: List[Dict], path: str):
    rows = [_round_floats(r) for r in rows]
    if HAS_PANDAS:
        pd.DataFrame(rows).to_csv(path, index=False)
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in FIELDNAMES})


def _http_get(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 20) -> bytes:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


DOH_URL = os.environ.get("FLUX_DOH_URL", "https://dns.google/resolve")


def query_dns_doh(domain: str, qtype_str: str = "A") -> List[Dict]:
    type_map = {"A": 1, "NS": 2, "CNAME": 5}
    want_type = type_map.get(qtype_str, 1)
    try:
        q = urllib.parse.urlencode({"name": domain, "type": qtype_str})
        raw = _http_get(f"{DOH_URL}?{q}", headers={"accept": "application/dns-json"}, timeout=5)
        data = json.loads(raw.decode("utf-8"))
        out = []
        for ans in data.get("Answer", []):
            if ans.get("type") == want_type:
                out.append({
                    "type": qtype_str,
                    "ttl": int(ans.get("TTL", 0)),
                    "value": ans.get("data", "").rstrip("."),
                })
        return out
    except Exception:
        return []


def query_dns_raw(domain: str, qtype: int = 1) -> List[Dict]:
    qtype_str = {1: "A", 2: "NS", 5: "CNAME"}.get(qtype, "A")
    return query_dns_doh(domain, qtype_str=qtype_str)


def load_seed_csv(path: str, limit: Optional[int] = None) -> List[tuple]:
    seeds = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seeds.append((str(row["domain"]).strip().lower(), int(float(row["label"]))))
            if limit and len(seeds) >= limit:
                break
    return seeds


def load_mendeley_jsonl(path: str, limit: Optional[int] = None) -> Dict[str, Dict]:
    records = {}
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            if not line.strip():
                continue
            item = json.loads(line)
            d = item["domain"].strip().lower()
            res_list = item.get("resolutions", [])
            snaps = []
            if res_list:
                ip_objs = [
                    {
                        "ip": r["ip"],
                        "asn": int(r.get("asn", 0)),
                        "country": r.get("country", "XX"),
                        "tz_hours": float(r.get("tz_hours", 0.0)),
                        "is_hosting": bool(r.get("is_hosting", False)),
                    }
                    for r in res_list
                    if r.get("ip")
                ]
                if ip_objs:
                    snaps.append({"utc_hour": 12.0, "ttl": item.get("ttl"), "ips": ip_objs})
            records[d] = {
                "domain": d,
                "label": int(item.get("label", -1)),
                "ns_asns": item.get("ns_asns", []),
                "rdap_age_days": item.get("rdap_age_days"),
                "ct_cert_count": item.get("ct_cert_count", 0),
                "cname_depth": item.get("cname_depth", 0),
                "snapshots": snaps,
            }
    return records


def fetch_threatfox_domains(auth_key: Optional[str] = None, limit: int = 25) -> List[str]:
    if not auth_key:
        return []
    import http.client
    import re
    raw_text = ""
    try:
        req = urllib.request.Request(
            "https://threatfox-api.abuse.ch/api/v1/",
            data=json.dumps({"query": "get_iocs", "days": 1}).encode("utf-8"),
            headers={"User-Agent": USER_AGENT, "Content-Type": "application/json", "Auth-Key": auth_key},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")
    except http.client.IncompleteRead as e:
        raw_text = e.partial.decode("utf-8", errors="replace")
    except Exception as e:
        print(f"[Warn] ThreatFox fetch skipped: {e}")
        return []
    domains = []
    try:
        data = json.loads(raw_text)
        for item in data.get("data", []):
            if item.get("ioc_type") == "domain":
                d = item["ioc"].split(":")[0].lower()
                if d not in domains:
                    domains.append(d)
                if len(domains) >= limit:
                    break
    except json.JSONDecodeError:
        for m in re.findall(r'"ioc":\s*"([^"]+)"[^}]*"ioc_type":\s*"domain"', raw_text):
            d = m.split(":")[0].lower()
            if d not in domains:
                domains.append(d)
            if len(domains) >= limit:
                break
    return domains


def fetch_phishing_db_domains(limit: int = 25) -> List[str]:
    url = "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-domains-ACTIVE.txt"
    try:
        raw = _http_get(url, timeout=20)
        domains = []
        for line in raw.decode("utf-8", errors="replace").splitlines():
            d = line.strip().lower()
            if d and not d.startswith("#") and "." in d:
                domains.append(d)
                if len(domains) >= limit:
                    break
        return domains
    except Exception as e:
        print(f"[Warn] Phishing.Database fetch skipped: {e}")
        return []


def fetch_tranco_domains(limit: int = 25) -> List[str]:
    try:
        raw = _http_get("https://tranco-list.eu/top-1m.csv.zip", timeout=25)
        zf = zipfile.ZipFile(io.BytesIO(raw))
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
            return [row[1].strip().lower() for _, row in zip(range(limit), reader)]
    except Exception as e:
        print(f"[Warn] Tranco fetch skipped: {e}")
        return []


def probe_tcp_tls(ip: str, domain: str, port: int = 443, timeout: float = 0.8) -> Dict:
    out = {"rtt_tcp_ms": None, "ttfb_ms": None, "cert_validity_days": None, "san_count": 0}
    for verify in (True, False):
        ctx = ssl.create_default_context()
        if not verify:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        raw_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        raw_sock.settimeout(timeout)
        try:
            t0 = time.perf_counter()
            raw_sock.connect((ip, port))
            t_tcp = time.perf_counter()
            out["rtt_tcp_ms"] = (t_tcp - t0) * 1000.0
            with ctx.wrap_socket(raw_sock, server_hostname=domain) as tls_sock:
                t_tls = time.perf_counter()
                out["ttfb_ms"] = (t_tls - t0) * 1000.0
                cert = tls_sock.getpeercert()
                if cert:
                    nb, na = cert.get("notBefore"), cert.get("notAfter")
                    if nb and na:
                        fmt = "%b %d %H:%M:%S %Y %Z"
                        out["cert_validity_days"] = (datetime.strptime(na, fmt) - datetime.strptime(nb, fmt)).days
                    out["san_count"] = len(cert.get("subjectAltName", []))
            return out
        except ssl.SSLError:
            raw_sock.close()
            continue
        except Exception:
            raw_sock.close()
            return out
    return out


def fetch_rdap_domain_age(domain: str) -> Optional[float]:
    try:
        raw = _http_get(f"https://rdap.org/domain/{domain}", headers={"Accept": "application/rdap+json"}, timeout=3)
        data = json.loads(raw.decode("utf-8"))
        for ev in data.get("events", []):
            if ev.get("eventAction") == "registration":
                dt = datetime.fromisoformat(ev["eventDate"].replace("Z", "+00:00"))
                return (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0
    except Exception:
        pass
    return None


def fetch_ct_cert_count(domain: str) -> int:
    try:
        q = urllib.parse.urlencode({"q": domain, "output": "json"})
        raw = _http_get(f"https://crt.sh/?{q}", timeout=4)
        return len(json.loads(raw.decode("utf-8")))
    except Exception:
        return 0


def batch_enrich_ip_geo_asn(ips: List[str], cache: Dict[str, Dict], cache_path: Optional[str] = None) -> Dict[str, Dict]:
    missing = [ip for ip in dict.fromkeys(ips) if ip and ip not in cache]
    if not missing:
        return cache
    rl_left, rl_reset = None, None
    for i in range(0, len(missing), 100):
        chunk = missing[i : i + 100]
        payload = [{"query": ip, "fields": "query,status,countryCode,as,offset,hosting"} for ip in chunk]
        with _geo_lock():
            for attempt in range(4):
                try:
                    req = urllib.request.Request(
                        "http://ip-api.com/batch",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=12) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        rl_left, rl_reset = resp.headers.get("X-Rl"), resp.headers.get("X-Ttl")
                        for d in data:
                            q = d.get("query")
                            if q and d.get("status") == "fail":
                                cache[q] = {"asn": 0, "country": "XX", "tz_hours": 0.0, "is_hosting": False,
                                            "fail": d.get("message", "")}
                            if q and d.get("status") == "success":
                                parts = (d.get("as") or "").split()
                                asn_str = parts[0].replace("AS", "") if parts else ""
                                cache[q] = {
                                    "asn": int(asn_str) if asn_str.isdigit() else 0,
                                    "country": d.get("countryCode", "XX"),
                                    "tz_hours": float(d.get("offset", 0)) / 3600.0,
                                    "is_hosting": bool(d.get("hosting", False)),
                                }
                    break
                except Exception as e:
                    if "429" in str(e):
                        time.sleep(6 * (attempt + 1))
                    else:
                        break
            if _GEO_LOCK_PATH or i + 100 < len(missing):
                try:
                    if rl_left is not None and int(rl_left) <= 1:
                        time.sleep(int(rl_reset or 60) + 1)
                    else:
                        time.sleep(4.5)
                except (NameError, ValueError):
                    time.sleep(4.5)
    if cache_path:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    return cache


def extract_extended_features(domain_record: Dict) -> Dict:
    snapshots = [s for s in domain_record["snapshots"] if s["ips"]]
    ttls = [s["ttl"] for s in snapshots if s.get("ttl") is not None]
    ip_counts = [len(s["ips"]) for s in snapshots]

    all_ips, all_asns, first_half_ips = [], set(), set()
    mid = max(1, len(snapshots) // 2)

    for idx, s in enumerate(snapshots):
        for ip_obj in s["ips"]:
            all_ips.append(ip_obj["ip"])
            all_asns.add(ip_obj["asn"])
            if idx < mid:
                first_half_ips.add(ip_obj["ip"])

    unique_ips = sorted(set(all_ips))
    scales = [8.0, 12.0, 16.0, 20.0, 24.0]
    log_n = []
    for k in scales:
        prefixes = set()
        mask = (0xFFFFFFFF << (32 - int(k))) & 0xFFFFFFFF
        for ip_str in unique_ips:
            try:
                ip_int = struct.unpack("!I", socket.inet_aton(ip_str))[0]
                prefixes.add(ip_int & mask)
            except OSError:
                pass
        log_n.append(math.log2(max(1, len(prefixes))))
    idf_cidr = _ols_slope(scales, log_n) if len(unique_ips) > 1 else 0.0

    asn_list = sorted(all_asns)
    if len(asn_list) <= 1 or len(snapshots) < 2:
        atme = 0.0
    else:
        a2i = {a: i for i, a in enumerate(asn_list)}
        na = len(asn_list)
        M_asn = [[0.0] * na for _ in range(na)]
        for t in range(len(snapshots) - 1):
            src = [a2i[x["asn"]] for x in snapshots[t]["ips"]]
            dst = [a2i[x["asn"]] for x in snapshots[t + 1]["ips"]]
            for u in src:
                for v in dst:
                    M_asn[u][v] += 1.0 / max(1, len(dst))
        P_asn = []
        for i in range(na):
            rs = sum(M_asn[i])
            if rs > 1e-12:
                P_asn.append([x / rs for x in M_asn[i]])
            else:
                P_asn.append([1.0 / na] * na)
        pi = _stationary_dist(P_asn)
        ent = 0.0
        for i in range(na):
            for j in range(na):
                if P_asn[i][j] > 1e-12:
                    ent -= pi[i] * P_asn[i][j] * math.log2(P_asn[i][j])
        atme = float(ent)

    churn_series = []
    for t in range(1, len(snapshots)):
        s_prev = {x["ip"] for x in snapshots[t - 1]["ips"]}
        s_curr = {x["ip"] for x in snapshots[t]["ips"]}
        union = len(s_prev | s_curr)
        churn_series.append(1.0 - len(s_prev & s_curr) / union if union > 0 else 0.0)
    if len(churn_series) >= 4:
        pwr, freqs = _rfft_power_and_freqs(churn_series)
        tot_pwr = max(1e-12, sum(pwr))
        tsd_centroid = sum(f * p for f, p in zip(freqs, pwr)) / tot_pwr
        tsd_hf_ratio = sum(p for f, p in zip(freqs, pwr) if f > 0.25) / tot_pwr
    else:
        tsd_centroid, tsd_hf_ratio = 0.0, 0.0

    n_nodes = len(unique_ips)
    if n_nodes <= 1 or len(snapshots) < 2:
        spectral_gap = 1.0
    else:
        ip2i = {ip: i for i, ip in enumerate(unique_ips)}
        M_ip = [[0.0] * n_nodes for _ in range(n_nodes)]
        for t in range(len(snapshots) - 1):
            src = [ip2i[x["ip"]] for x in snapshots[t]["ips"]]
            dst = [ip2i[x["ip"]] for x in snapshots[t + 1]["ips"]]
            for u in src:
                for v in dst:
                    M_ip[u][v] += 1.0 / max(1, len(dst))
        P_ip = []
        for i in range(n_nodes):
            rs = sum(M_ip[i])
            if rs > 1e-12:
                P_ip.append([0.95 * (x / rs) + 0.05 / n_nodes for x in M_ip[i]])
            else:
                P_ip.append([1.0 / n_nodes] * n_nodes)
        spectral_gap = float(max(0.0, 1.0 - _second_eig_mag(P_ip)))

    ns_asns = set(domain_record.get("ns_asns", []))
    ns_a_decoupling = float(1.0 - len(all_asns & ns_asns) / max(1, len(all_asns | ns_asns)))

    angles = []
    for s in snapshots:
        for x in s["ips"]:
            local_hr = (s["utc_hour"] + x.get("tz_hours", 0.0)) % 24.0
            angles.append(2.0 * math.pi * local_hr / 24.0)
    if angles:
        diurnal_rbar = math.hypot(_mean([math.cos(a) for a in angles]), _mean([math.sin(a) for a in angles]))
    else:
        diurnal_rbar = 0.0

    ratios, cert_days, san_counts, eyeball_flags = [], [], [], []
    for s in snapshots:
        for x in s["ips"]:
            if x.get("rtt_tcp_ms") and x.get("ttfb_ms"):
                ratios.append((x["ttfb_ms"] - x["rtt_tcp_ms"]) / max(1.0, x["rtt_tcp_ms"]))
            if x.get("cert_validity_days") is not None:
                cert_days.append(x["cert_validity_days"])
            if x.get("san_count") is not None:
                san_counts.append(x["san_count"])
            eyeball_flags.append(0.0 if x.get("is_hosting", False) else 1.0)
    proxy_iqr = (_percentile(ratios, 75) - _percentile(ratios, 25)) if ratios else 0.0

    dom = domain_record["domain"]
    return {
        "domain": dom,
        "label": domain_record.get("label", -1),
        "ttl_mean": _mean(ttls) if ttls else 0.0,
        "ip_count_mean": _mean(ip_counts) if ip_counts else 0.0,
        "total_unique_ips": float(len(unique_ips)),
        "asn_count": float(len(all_asns)),
        "country_count": float(len({x.get("country", "XX") for s in snapshots for x in s["ips"]})),
        "ip_growth_ratio": float(len(unique_ips) / max(1, len(first_half_ips))),
        "domain_lex_entropy": float(-sum(p * math.log2(p) for p in [dom.count(c) / len(dom) for c in set(dom)])),
        "idf_cidr": idf_cidr,
        "atme": atme,
        "tsd_centroid": tsd_centroid,
        "tsd_hf_ratio": tsd_hf_ratio,
        "transition_spectral_gap": spectral_gap,
        "ns_a_as_decoupling": ns_a_decoupling,
        "diurnal_phase_coherence": diurnal_rbar,
        "proxy_hop_inflation_iqr": proxy_iqr,
        "rdap_domain_age_days": float(domain_record.get("rdap_age_days") or -1.0),
        "ct_cert_count": float(domain_record.get("ct_cert_count", 0)),
        "cert_validity_days_mean": _mean(cert_days) if cert_days else -1.0,
        "san_count_mean": _mean(san_counts) if san_counts else 0.0,
        "cname_chain_depth": float(domain_record.get("cname_depth", 0)),
        "eyeball_asn_ratio": _mean(eyeball_flags) if eyeball_flags else 0.0,
    }


def run_dry_run():
    sample_record = {
        "domain": "cdn-test.example.com",
        "label": 0,
        "ns_asns": [13335],
        "rdap_age_days": 3120.5,
        "ct_cert_count": 14,
        "cname_depth": 1,
        "snapshots": [
            {
                "utc_hour": t * 0.5,
                "ttl": 120.0,
                "ips": [
                    {
                        "ip": f"104.16.{(t + i) % 4}.{10 + i}",
                        "asn": 13335,
                        "country": "US",
                        "tz_hours": -5.0,
                        "is_hosting": True,
                        "rtt_tcp_ms": 22.0 + i,
                        "ttfb_ms": 26.0 + i,
                        "cert_validity_days": 90,
                        "san_count": 2,
                    }
                    for i in range(4)
                ],
            }
            for t in range(12)
        ],
    }
    feats = extract_extended_features(sample_record)
    print(f"Dry-run schema verification passed (numpy={HAS_NUMPY}, pandas={HAS_PANDAS}). Extracted columns: {len(feats)}")


def main():
    parser = argparse.ArgumentParser(description="FLUX-PHASE Multi-Source Longitudinal Collector")
    parser.add_argument("--dry-run", action="store_true", help="Verify feature extractor offline")
    parser.add_argument("--seed-csv", type=str, default=None, help="Existing dataset CSV with domain,label columns to re-poll longitudinally")
    parser.add_argument("--mendeley-json", type=str, default=None, help="Path to Mendeley 2026 JSONL archive")
    parser.add_argument("--offline-only", action="store_true", help="Extract features from Mendeley JSONL without live probing")
    parser.add_argument("--rounds", type=int, default=3, help="Polling rounds (e.g. 24 or 48 for 24h/48h)")
    parser.add_argument("--interval-sec", type=int, default=2, help="Seconds between rounds (e.g. 3600 for hourly)")
    parser.add_argument("--limit", type=int, default=None, help="Max domains per feed (or max from seed-csv)")
    parser.add_argument("--workers", type=int, default=40, help="Concurrent worker threads")
    parser.add_argument("--threatfox-key", type=str, default=None, help="Abuse.ch Auth-Key")
    parser.add_argument("--ip-cache", type=str, default="ip_geo_cache.json", help="Path to IP Geo/ASN cache JSON")
    parser.add_argument("--checkpoint-jsonl", type=str, default="collector_checkpoints.jsonl", help="Per-round snapshot checkpoint file")
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint JSONL")
    parser.add_argument("--skip-rdap-ct", action="store_true", help="Skip slow RDAP/crt.sh lookups for large runs")
    parser.add_argument("--out-csv", type=str, default="extended_fastflux_dataset.csv")
    parser.add_argument("--doh-url", type=str, default=None,
                        help="JSON DNS-over-HTTPS endpoint (default Google; e.g. https://cloudflare-dns.com/dns-query)")
    parser.add_argument("--start-at", type=str, default=None,
                        help="UTC start of round 1, e.g. 2026-12-16T06:00:00Z; round k starts at start-at + k*interval")
    parser.add_argument("--geo-lock", type=str, default=None,
                        help="Lock file shared by collectors on the same machine (same public address) so that "
                             "their ip-api.com requests take turns; Linux/macOS")
    parser.add_argument("--egress-log", type=str, default=None,
                        help="JSONL file: egress country and Cloudflare site at the start and end of every round")
    parser.add_argument("--expect-country", type=str, default=None,
                        help="Two-letter country the traffic should leave from (e.g. the VPN's); warn otherwise")
    args = parser.parse_args()
    if args.doh_url:
        global DOH_URL
        DOH_URL = args.doh_url
    start_at = None
    if args.start_at:
        try:
            start_dt = datetime.fromisoformat(args.start_at.strip().replace("Z", "+00:00"))
        except ValueError:
            raise SystemExit(f"--start-at {args.start_at!r}: use the form 2026-12-16T06:00:00Z")
        if start_dt.tzinfo is None:
            raise SystemExit("--start-at needs an explicit UTC time ending in Z, e.g. 2026-12-16T06:00:00Z")
        start_at = start_dt.timestamp()
    if args.geo_lock:
        try:
            import fcntl
        except ImportError:
            raise SystemExit("--geo-lock needs Linux or macOS. On Windows run only one collector per machine "
                             "(public address) and leave out --geo-lock.")
        global _GEO_LOCK_PATH
        _GEO_LOCK_PATH = args.geo_lock
    print(f"FLUX-PHASE collector 1.1; DoH {DOH_URL}; start-at {args.start_at or '-'}; rounds {args.rounds} x "
          f"{args.interval_sec}s; seed {args.seed_csv}; geo-lock {args.geo_lock or '-'}; egress-log "
          f"{args.egress_log or '-'}; expect-country {args.expect_country or '-'}", flush=True)

    if args.dry_run:
        run_dry_run()
        return

    records = {}
    if args.mendeley_json:
        print(f"Loading Mendeley Fast-Flux JSONL from {args.mendeley_json}...")
        records.update(load_mendeley_jsonl(args.mendeley_json, limit=args.limit))

    if args.offline_only:
        rows = [extract_extended_features(rec) for rec in records.values() if rec["snapshots"]]
        _write_csv(rows, args.out_csv)
        print(f"Saved {len(rows)} offline-enriched Mendeley records to {args.out_csv}")
        return

    ip_cache = {}
    if args.ip_cache and os.path.exists(args.ip_cache):
        with open(args.ip_cache, "r", encoding="utf-8") as f:
            ip_cache = json.load(f)

    if args.seed_csv:
        seeds = load_seed_csv(args.seed_csv, limit=args.limit)
        print(f"Loaded {len(seeds)} domains from {args.seed_csv}")
    else:
        lim = args.limit or 12
        print("Fetching seed domains from ThreatFox, Phishing.Database, and Tranco...")
        tf_doms = fetch_threatfox_domains(auth_key=args.threatfox_key, limit=lim)
        ph_doms = fetch_phishing_db_domains(limit=max(0, lim - len(tf_doms)))
        mal_domains = list(dict.fromkeys(tf_doms + ph_doms))[:lim]
        ben_domains = fetch_tranco_domains(limit=lim)
        seeds = [(d, 1) for d in mal_domains] + [(d, 0) for d in ben_domains]
        print(f"Collected {len(mal_domains)} malicious seeds, {len(ben_domains)} benign Tranco seeds.")

    def _init_domain(item):
        d, lbl = item
        cname_recs = query_dns_raw(d, qtype=5)
        ns_recs = query_dns_raw(d, qtype=2)
        ns_ips = []
        for ns in ns_recs[:2]:
            for a in query_dns_raw(ns["value"], qtype=1)[:1]:
                ns_ips.append(a["value"])
        return d, {
            "domain": d,
            "label": lbl,
            "ns_ips": ns_ips,
            "ns_asns": [],
            "rdap_age_days": None if args.skip_rdap_ct else fetch_rdap_domain_age(d),
            "ct_cert_count": 0 if args.skip_rdap_ct else fetch_ct_cert_count(d),
            "cname_depth": len(cname_recs),
            "snapshots": [],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for d, rec in ex.map(_init_domain, seeds):
            if d not in records:
                records[d] = rec

    all_ns_ips = [ip for rec in records.values() for ip in rec.get("ns_ips", [])]
    batch_enrich_ip_geo_asn(all_ns_ips, ip_cache, args.ip_cache)
    default_geo = {"asn": 0, "country": "XX", "tz_hours": 0.0, "is_hosting": False}
    for rec in records.values():
        rec["ns_asns"] = [ip_cache.get(ip, default_geo)["asn"] for ip in rec.get("ns_ips", [])]

    start_round = 0
    if (not args.resume and args.checkpoint_jsonl and os.path.exists(args.checkpoint_jsonl)
            and os.path.getsize(args.checkpoint_jsonl) > 0):
        raise SystemExit(f"{args.checkpoint_jsonl} already exists: pass --resume to continue that run, "
                         "or choose a new --checkpoint-jsonl for a new run.")
    if args.resume and args.checkpoint_jsonl and os.path.exists(args.checkpoint_jsonl):
        seen_rounds = set()
        with open(args.checkpoint_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ev = json.loads(line)
                d = ev["domain"]
                if d in records:
                    records[d]["snapshots"].append(ev["snapshot"])
                seen_rounds.add(ev["round"])
        if seen_rounds:
            start_round = max(seen_rounds) + 1
            print(f"Resumed from {args.checkpoint_jsonl}: starting at round {start_round + 1}/{args.rounds}")

    def _poll_domain(d: str, utc_hr: float):
        t_query = time.time()
        a_recs = query_dns_raw(d, qtype=1)
        ip_objs = []
        for idx, rec in enumerate(a_recs[:4]):
            ip = rec["value"]
            tls_info = probe_tcp_tls(ip, d) if idx == 0 else {"rtt_tcp_ms": None, "ttfb_ms": None, "cert_validity_days": None, "san_count": 0}
            ip_objs.append({"ip": ip, **tls_info})
        ttl = _mean([float(r["ttl"]) for r in a_recs]) if a_recs else None
        return d, {"utc_hour": utc_hr, "ttl": ttl, "ips": ip_objs, "_t": t_query}

    def _utc(ts: float) -> str:
        return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def _sleep_until(ts: float):
        while True:
            left = ts - time.time()
            if left <= 0:
                return
            time.sleep(min(left, 30.0))

    check_egress = bool(args.egress_log or args.expect_country)

    def _egress_report(r_label, infos):
        if args.egress_log:
            with open(args.egress_log, "a", encoding="utf-8") as ef:
                for phase, info in infos:
                    ef.write(json.dumps({"round": r_label, "phase": phase, **info}) + "\n")
        parts, bad = [], []
        for phase, info in infos:
            if "error" in info:
                parts.append(f"{phase} unknown ({info['error']})")
                bad.append(phase)
            else:
                parts.append(f"{phase} {info.get('loc')}/{info.get('colo')}")
                if args.expect_country and (info.get("loc") or "").upper() != args.expect_country.upper():
                    bad.append(phase)
        print("  egress: " + "; ".join(parts), flush=True)
        if args.expect_country and bad:
            shown = r_label + 1 if isinstance(r_label, int) else r_label
            print(f"  WARNING: traffic did not leave from {args.expect_country.upper()} at round {shown} "
                  f"({', '.join(bad)}). Is the VPN still connected?", flush=True)

    if check_egress:
        _egress_report("init", [("init", egress_info())])

    grace = min(600.0, args.interval_sec / 4.0)
    if start_at is not None and start_round < args.rounds:
        first = start_at + start_round * args.interval_sec
        if time.time() < first:
            print(f"Initialization done. Waiting until {_utc(first)} for round {start_round + 1}/{args.rounds}.",
                  flush=True)

    for r_idx in range(start_round, args.rounds):
        if start_at is not None:
            slot = start_at + r_idx * args.interval_sec
            if time.time() > slot + grace:
                late = f"{grace / 60:.0f} min" if grace >= 60 else f"{grace:.0f} s"
                print(f"[{_utc(time.time())}] Round {r_idx + 1} skipped: its slot {_utc(slot)} passed more than "
                      f"{late} ago.", flush=True)
                continue
            _sleep_until(slot)
        t_r = time.time()
        eg_start = {}
        eg_thread = None
        if check_egress:
            eg_thread = threading.Thread(target=lambda: eg_start.update(egress_info()), daemon=True)
            eg_thread.start()
        utc_hr = datetime.now(timezone.utc).hour + datetime.now(timezone.utc).minute / 60.0
        print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}] Polling round {r_idx + 1}/{args.rounds} across {len(records)} domains...", flush=True)

        round_snaps = {}
        new_ips = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for d, snap in ex.map(lambda dom: _poll_domain(dom, utc_hr), list(records.keys())):
                round_snaps[d] = snap
                for x in snap["ips"]:
                    new_ips.append(x["ip"])
        if check_egress:
            eg_end = egress_info()
            eg_thread.join(timeout=10)
            _egress_report(r_idx, [("start", eg_start or {"error": "no answer"}), ("end", eg_end)])

        batch_enrich_ip_geo_asn(new_ips, ip_cache, args.ip_cache)
        with open(args.checkpoint_jsonl, "a", encoding="utf-8") as ck_f:
            for d, snap in round_snaps.items():
                enriched = [{**x, **ip_cache.get(x["ip"], default_geo)} for x in snap["ips"]]
                snap_obj = {"utc_hour": snap["utc_hour"], "ttl": snap["ttl"], "ips": enriched}
                records[d]["snapshots"].append(snap_obj)
                ck_f.write(json.dumps({"round": r_idx, "domain": d, "snapshot": snap_obj,
                                       "polled_unix": round(snap["_t"], 2)}) + "\n")

        rows = [extract_extended_features(rec) for rec in records.values() if any(s["ips"] for s in rec["snapshots"])]
        _write_csv(rows, args.out_csv)
        elapsed = time.time() - t_r
        print(f"  Round {r_idx + 1} saved ({len(rows)} rows -> {args.out_csv}) in {elapsed:.1f}s.", flush=True)

        if r_idx < args.rounds - 1 and start_at is None:
            sleep_for = max(0.0, args.interval_sec - elapsed)
            time.sleep(sleep_for)

    print(f"Done! Longitudinal dataset written to {args.out_csv}")


if __name__ == "__main__":
    main()
