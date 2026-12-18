"""survey_build.py -- descriptive real-network survey (2026-11-12), step 1: select, download, preprocess, measure.

Sources
  * Netzschleuder (https://networks.skewed.de), catalogue api/nets?full=True fetched 2026-11-12 (804 datasets);
    edge lists fetched as https://networks.skewed.de/net/{name}/files/{subnet}.csv.zip
  * the 17 real networks already used in the manuscript (same Netzschleuder files; flag in_paper=1)
  * SNAP / networkx built-in networks read from data/real_networks/*.edgelist (flag in_poc=1; edge lists not redistributed)
Selection rule (fixed before any metric was computed): every non-restricted, non-bipartite Netzschleuder
  (sub)network whose catalogue size satisfies 50 <= N <= 20000, M <= 100000 and 50 <= N*LCC_fraction <= 5100;
  at most CAP=2 sub-networks per dataset, evenly spaced over the sorted sub-network names (the manuscript's
  own networks are always kept and count toward the cap).
Preprocessing (identical for all): undirected, unweighted, simple, self-loops removed, layers/timestamps collapsed,
  largest connected component; keep 50 <= N_LCC <= 5000.
Metrics: the manuscript's Protocol-B oracle, direction5/mlj/protocol.py: set_oracle("dense"); compute5(G)
  (C = nx.average_clustering, l = exact nx.average_shortest_path_length on the LCC, Q = modularity of the
  greedy CNM partition, lambda_2 = 2nd-smallest eigenvalue of the normalized Laplacian by dense eigvalsh,
  r = nx.degree_assortativity_coefficient).
Run:  SURVEY_CACHE=<dir> python -I survey_build.py   (8 worker processes, 1 BLAS thread each)
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import sys, io, json, csv, time, zipfile, urllib.request
from pathlib import Path
from multiprocessing import Pool

HERE = Path(__file__).resolve().parent
D5 = HERE.parents[1]
ROOT = D5.parent
sys.path[:0] = [str(D5), str(ROOT / "src"), str(ROOT / "poc")]
CACHE = Path(os.environ.get("SURVEY_CACHE", "/tmp/realnet_survey_cache"))
N_LO, N_HI, M_HI, RAW_N_HI, CAP = 50, 5000, 100000, 20000, 2
DOMAIN_TAGS = [("Social", "social"), ("Biological", "biological"), ("Technological", "technological"),
               ("Informational", "information"), ("Transportation", "transportation"), ("Economic", "economic")]
PAPER17 = {"email_urv": ("uni_email", "uni_email"), "netscience": ("netscience", "netscience"),
           "as733_19971108": ("route_views", "19971108"), "adjnoun": ("adjnoun", "adjnoun"),
           "celegans_neural": ("celegansneural", "celegansneural"),
           "us_air_traffic": ("us_air_traffic", "us_air_traffic"), "euroroad": ("euroroad", "euroroad"),
           "celegans_metabolic": ("celegans_metabolic", "celegans_metabolic"), "polbooks": ("polbooks", "polbooks"),
           "football": ("football", "football"), "faa_routes": ("faa_routes", "faa_routes"),
           "copenhagen_calls": ("copenhagen", "calls"), "copenhagen_sms": ("copenhagen", "sms"),
           "dolphins": ("dolphins", "dolphins"), "jazz": ("jazz_collab", "jazz_collab"),
           "polblogs": ("polblogs", "polblogs"), "as_19990829": ("route_views", "19990829")}
POC = {"email-Eu-core": ("SNAP", "https://snap.stanford.edu/data/email-Eu-core.html", "social",
                         "Leskovec, Kleinberg, Faloutsos, ACM TKDD 1(1), 2007; Yin et al., KDD 2017"),
       "ca-GrQc": ("SNAP", "https://snap.stanford.edu/data/ca-GrQc.html", "social",
                   "Leskovec, Kleinberg, Faloutsos, ACM TKDD 1(1), 2007"),
       "ca-HepTh": ("SNAP", "https://snap.stanford.edu/data/ca-HepTh.html", "social",
                    "Leskovec, Kleinberg, Faloutsos, ACM TKDD 1(1), 2007"),
       "les_miserables": ("networkx built-in", "networkx.les_miserables_graph", "social",
                          "D. E. Knuth, The Stanford GraphBase, 1993")}


def domain_of(tags):
    for t in tags:
        for key, dom in DOMAIN_TAGS:
            if t == key:
                return dom
    return "other"


def cite_of(entry):
    cit = entry.get("citation", "")
    if isinstance(cit, list):
        cit = " | ".join(c[0] if isinstance(c, list) and c else str(c) for c in cit)
    return " ".join(str(cit).split())[:500]


def select():
    cat = CACHE / "nz_full_20261112.json"
    if not cat.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("https://networks.skewed.de/api/nets?full=True", cat)
    nz = json.load(open(cat, encoding="utf-8"))
    forced = {}
    for label, (name, sub) in PAPER17.items():
        forced.setdefault(name, []).append((sub, label))
    jobs = []
    for name in sorted(nz):
        e = nz[name]
        if e.get("restricted"):
            continue
        nets = e.get("nets", [name]); an = e.get("analyses", {})
        per = an if (len(nets) > 1 and isinstance(an.get(nets[0]), dict)) else {nets[0] if nets else name: an}
        elig = []
        for sub in sorted(per):
            a = per[sub]
            if not isinstance(a, dict) or "num_vertices" not in a or a.get("is_bipartite"):
                continue
            n, m = a["num_vertices"], a["num_edges"]
            if n is None or m is None:
                continue
            f = a.get("largest_component_fraction") or 1.0
            if N_LO <= n <= RAW_N_HI and m <= M_HI and N_LO <= n * f <= N_HI * 1.02:
                elig.append(sub)
        fz = forced.get(name, [])
        picks = [s for s, _ in fz]
        rest = [s for s in elig if s not in picks]
        k = max(0, CAP - len(picks))
        if rest and k:
            if len(rest) <= k:
                picks += rest
            else:
                idx = sorted({round(i * (len(rest) - 1) / (k - 1)) if k > 1 else 0 for i in range(k)})
                picks += [rest[i] for i in idx]
        lab = dict(fz)
        for sub in picks:
            a = per.get(sub, {}) if isinstance(per.get(sub), dict) else {}
            jobs.append(dict(name=(name if sub == name else f"{name}/{sub}"), dataset=name, source="Netzschleuder",
                             identifier=f"https://networks.skewed.de/net/{name}/files/{sub}.csv.zip",
                             origin_url=e.get("url", ""), title=e.get("title", ""),
                             domain=domain_of(e.get("tags", [])), tags=";".join(e.get("tags", [])),
                             directed_raw=int(bool(a.get("is_directed"))), citation=cite_of(e),
                             license="not stated in catalogue; cite original source",
                             in_paper=int(sub in lab), paper_label=lab.get(sub, ""), in_poc=0,
                             n_eligible_in_dataset=len(elig), kind="nz", nz=(name, sub)))
    for label, (src, url, dom, cit) in POC.items():
        jobs.append(dict(name=label, dataset=label, source=src, identifier=url, origin_url=url, title=label,
                         domain=dom, tags="", directed_raw="", citation=cit, license="see source page", in_paper=0,
                         paper_label="", in_poc=1, n_eligible_in_dataset=1, kind="local",
                         path=str(ROOT / "data" / "real_networks" / f"{label}.edgelist")))
    return jobs


def read_nz(name, sub):
    import networkx as nx
    d = CACHE / "zips"; d.mkdir(parents=True, exist_ok=True)
    fp = d / f"{name}__{sub}.csv.zip".replace("/", "_")
    if not fp.exists():
        url = f"https://networks.skewed.de/net/{name}/files/{urllib.request.quote(sub)}.csv.zip"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=180) as r:
                    data = r.read()
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(3)
        tmp = fp.with_suffix(".part"); tmp.write_bytes(data); tmp.rename(fp)
    G = nx.Graph()
    with zipfile.ZipFile(fp) as zf:
        en = next(n for n in zf.namelist() if n.endswith("edges.csv"))
        with zf.open(en) as fh:
            for line in io.TextIOWrapper(fh, encoding="utf-8"):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split(",")
                if len(p) < 2:
                    continue
                try:
                    u, v = int(p[0]), int(p[1])
                except ValueError:
                    continue
                if u != v:
                    G.add_edge(u, v)
    return G


def work(job):
    import networkx as nx
    from mlj import protocol as P
    P.set_oracle("dense")
    out = {k: v for k, v in job.items() if k not in ("nz", "path", "kind")}
    t = time.time()
    try:
        if job["kind"] == "nz":
            G = read_nz(*job["nz"])
        else:
            G = nx.read_edgelist(job["path"], nodetype=str)
        out["N_raw"], out["M_raw"] = G.number_of_nodes(), G.number_of_edges()
        G = nx.Graph(G); G.remove_edges_from(nx.selfloop_edges(G))
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        G = nx.convert_node_labels_to_integers(G)
        n, m = G.number_of_nodes(), G.number_of_edges()
        out.update(N=n, M=m, avg_degree=2 * m / n, lcc_fraction=n / max(out["N_raw"], 1))
        if not (N_LO <= n <= N_HI):
            out["status"] = "excluded: N_LCC outside [50,5000]"
        else:
            mt = P.compute5(G)
            out.update({k: float(mt[k]) for k in P.KEYS})
            out["oracle_id"] = P.oracle_id(); out["status"] = "ok"
    except Exception as ex:
        out["status"] = "excluded: " + repr(ex)[:160]
    out["secs"] = round(time.time() - t, 1)
    return out


COLS = ["name", "dataset", "source", "identifier", "origin_url", "title", "domain", "tags", "citation", "license",
        "in_paper", "paper_label", "in_poc", "directed_raw", "n_eligible_in_dataset", "N_raw", "M_raw",
        "lcc_fraction", "N", "M", "avg_degree", "clustering", "avg_path_length", "modularity", "spectral_gap",
        "assortativity", "oracle_id", "status", "secs"]

if __name__ == "__main__":
    jobs = select()
    print(f"{len(jobs)} candidate networks", flush=True)
    rows = []
    with Pool(8) as pool:
        for i, r in enumerate(pool.imap_unordered(work, jobs, chunksize=1)):
            rows.append(r)
            print(f"[{i+1}/{len(jobs)}] {r['name']:<45} N={r.get('N','')} M={r.get('M','')} "
                  f"{r['status'][:70]} {r.get('secs','')}s", flush=True)
    seen, ok, bad = {}, [], []
    for r in sorted(rows, key=lambda r: (-r["in_paper"], -r["in_poc"], r["name"])):
        if r["status"] != "ok":
            bad.append(r); continue
        key = (r["N"], r["M"], round(r["clustering"], 8), round(r["assortativity"], 8))
        if key in seen:
            r["status"] = f"excluded: duplicate of {seen[key]}"; bad.append(r); continue
        seen[key] = r["name"]; ok.append(r)
    for fn, rs in (("networks.csv", ok), ("networks_excluded.csv", bad)):
        with open(HERE / fn, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore"); w.writeheader()
            w.writerows(sorted(rs, key=lambda r: r["name"]))
    print(f"kept {len(ok)}, excluded {len(bad)}")
