"""download_realnets.py — download + preprocess the shortlist real networks
(260714_real_networks.md §4 shortlist; §5 checklist item 2).

Source: Netzschleuder CSV bundles (https://networks.skewed.de/net/{name}/files/{subnet}.csv.zip).
Preprocess: undirected, simple, self-loop-free, LCC, integer labels -> edgelists/{label}.edgelist
Also writes download_log.csv (raw vs processed sizes) and licenses.csv (citation per network).

Run:  python download_realnets.py
"""
import csv
import io
import json
import zipfile
import urllib.request
from pathlib import Path

import networkx as nx
from rn_common import preprocess

HERE = Path(__file__).parent
EDGE_DIR = HERE / "edgelists"
EDGE_DIR.mkdir(exist_ok=True)

# label -> (netzschleuder name, subnet)
SHORTLIST = {
    "email_urv":          ("uni_email", "uni_email"),
    "netscience":         ("netscience", "netscience"),
    "as733_19971108":     ("route_views", "19971108"),
    "adjnoun":            ("adjnoun", "adjnoun"),
    "celegans_neural":    ("celegansneural", "celegansneural"),
    "us_air_traffic":     ("us_air_traffic", "us_air_traffic"),
    "euroroad":           ("euroroad", "euroroad"),
    "celegans_metabolic": ("celegans_metabolic", "celegans_metabolic"),
    "polbooks":           ("polbooks", "polbooks"),
    "football":           ("football", "football"),
    "faa_routes":         ("faa_routes", "faa_routes"),
    "copenhagen_calls":   ("copenhagen", "calls"),
    "copenhagen_sms":     ("copenhagen", "sms"),
    "dolphins":           ("dolphins", "dolphins"),
    "jazz":               ("jazz_collab", "jazz_collab"),
    "polblogs":           ("polblogs", "polblogs"),
}


def fetch_csv_zip(name, subnet):
    url = f"https://networks.skewed.de/net/{name}/files/{subnet}.csv.zip"
    with urllib.request.urlopen(url, timeout=120) as resp:
        buf = io.BytesIO(resp.read())
    G = nx.Graph()
    with zipfile.ZipFile(buf) as zf:
        edge_name = next(n for n in zf.namelist() if n.endswith("edges.csv"))
        with zf.open(edge_name) as fh:
            for line in io.TextIOWrapper(fh, encoding="utf-8"):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(",")
                if len(parts) < 2:
                    continue
                try:
                    u, v = int(parts[0]), int(parts[1])
                except ValueError:
                    continue
                if u != v:
                    G.add_edge(u, v)
    return G, url


def main():
    log = []
    nz = json.load(open(HERE / "nz_full.json", encoding="utf-8"))
    lic = []
    for label, (name, subnet) in SHORTLIST.items():
        try:
            G_raw, url = fetch_csv_zip(name, subnet)
            n_raw, m_raw = G_raw.number_of_nodes(), G_raw.number_of_edges()
            G = preprocess(G_raw)
            n, m = G.number_of_nodes(), G.number_of_edges()
            path = EDGE_DIR / f"{label}.edgelist"
            with open(path, "w") as fh:
                for u, v in G.edges():
                    fh.write(f"{u} {v}\n")
            k = 2 * m / n if n else 0
            log.append(dict(label=label, source=url, N_raw=n_raw, M_raw=m_raw,
                            N=n, M=m, avg_degree=round(k, 2), status="ok"))
            print(f"[ok]   {label:<20} raw {n_raw}/{m_raw} -> LCC {n}/{m}  <k>={k:.2f}")
        except Exception as ex:
            log.append(dict(label=label, source=f"{name}/{subnet}", N_raw="", M_raw="",
                            N="", M="", avg_degree="", status=f"FAIL: {ex}"))
            print(f"[FAIL] {label:<20} {ex}")
        entry = nz.get(name, {})
        cit = entry.get("citation", "")
        if isinstance(cit, list):
            cit = " | ".join(c[0] if isinstance(c, list) and c else str(c) for c in cit)
        lic.append(dict(label=label, nz_name=name,
                        title=entry.get("title", ""),
                        url=entry.get("url", ""),
                        citation=str(cit)[:400]))
    with open(HERE / "download_log.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0].keys())); w.writeheader(); w.writerows(log)
    with open(HERE / "licenses.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lic[0].keys())); w.writeheader(); w.writerows(lic)
    print(f"\nwrote download_log.csv, licenses.csv, {sum(1 for r in log if r['status']=='ok')} edgelists")


if __name__ == "__main__":
    main()
