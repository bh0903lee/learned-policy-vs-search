"""fetch_netzschleuder.py — programmatic filtering of the Netzschleuder catalogue
(260714_real_networks.md §5 checklist item 1).

Reads nz_full.json (https://networks.skewed.de/api/nets?full=True, cached) and writes
netzschleuder_candidates.csv with all undirected, non-bipartite (sub)networks in the regime
  N in [100, 800]  and  <k> in [4, 8]  and  largest_component_fraction >= 0.7
— the thin sweet-spot tier the hand-picked classics under-cover.

Run:  python fetch_netzschleuder.py
"""
import json
import csv
from pathlib import Path

HERE = Path(__file__).parent
N_LO, N_HI = 100, 800
K_LO, K_HI = 4.0, 8.0


def rows_from_entry(name, entry):
    nets = entry.get("nets", [name])
    analyses = entry.get("analyses", {})
    per_sub = analyses if (len(nets) > 1 and isinstance(analyses.get(nets[0], None), dict)) else {nets[0] if nets else name: analyses}
    def rnd(x, nd=4):
        return round(x, nd) if isinstance(x, (int, float)) else float("nan")

    for sub, a in per_sub.items():
        if not isinstance(a, dict) or "num_vertices" not in a:
            continue
        yield {
            "name": name, "subnet": sub, "title": entry.get("title", ""),
            "N": a.get("num_vertices"), "M": a.get("num_edges"),
            "avg_degree": rnd(a.get("average_degree"), 3),
            "directed": a.get("is_directed"), "bipartite": a.get("is_bipartite"),
            "lcc_frac": rnd(a.get("largest_component_fraction"), 3),
            "clustering_global": rnd(a.get("global_clustering")),
            "assortativity": rnd(a.get("degree_assortativity")),
            "diameter": a.get("diameter"),
            "tags": ";".join(entry.get("tags", [])),
        }


def main():
    data = json.load(open(HERE / "nz_full.json", encoding="utf-8"))
    all_rows, cand = [], []
    for name, entry in data.items():
        if entry.get("restricted"):
            continue
        for r in rows_from_entry(name, entry):
            all_rows.append(r)
            try:
                ok = (not r["directed"] and not r["bipartite"]
                      and r["N"] is not None and N_LO <= r["N"] <= N_HI
                      and K_LO <= r["avg_degree"] <= K_HI
                      and (r["lcc_frac"] is None or r["lcc_frac"] >= 0.7))
            except TypeError:
                ok = False
            if ok:
                cand.append(r)
    cand.sort(key=lambda r: (r["N"]))
    out = HERE / "netzschleuder_candidates.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cand[0].keys()))
        w.writeheader()
        w.writerows(cand)
    print(f"catalogue (sub)networks scanned: {len(all_rows)}")
    print(f"sweet-spot candidates (N {N_LO}-{N_HI}, <k> {K_LO}-{K_HI}, undirected): {len(cand)} -> {out.name}")
    for r in cand[:25]:
        print(f"  {r['name']}/{r['subnet']:<28} N={r['N']:<5} <k>={r['avg_degree']:<6} "
              f"C={r['clustering_global']} r={r['assortativity']} [{r['tags'][:40]}]")
    if len(cand) > 25:
        print(f"  ... and {len(cand)-25} more (see CSV)")


if __name__ == "__main__":
    main()
