#!/usr/bin/env python
"""Read the compact start-graph sets in direction5/results/start_graphs/ (added for the release).

Each JSON-lines file holds one bank file of one seed. The first line gives the name and sha256 of the original bank file
and whether the start graphs are included ("graphs"). Every other line is one entry: seed, split, target_id, family (where
it applies), eligible (kept by the rule of the study, which takes the first targets with a connected start graph, until
the required number is reached), the target vector, size, adj (neighbour lists in their stored order) and hashes
(g0_sha1: edge set; g0_order_sha1: node and neighbour order).

    from start_graphs import load
    for entry, G in load('direction5/results/start_graphs/<bank>/<file>.jsonl'): ...   # G is a networkx Graph

Check all files:  python scripts/start_graphs.py [directory]
"""
import hashlib
import json
import sys
from pathlib import Path

import networkx as nx


def graph(entry):
    nodes = entry.get('nodes', list(range(len(entry['adj']))))
    G = nx.Graph()
    G.add_nodes_from(nodes)
    shared = {}
    for u, nbrs in zip(nodes, entry['adj']):
        for v in nbrs:
            G._adj[u][v] = shared.setdefault((min(u, v), max(u, v)), {})
    order = hashlib.sha1(json.dumps([nodes, [[u, a] for u, a in zip(nodes, entry['adj'])]]).encode()).hexdigest()
    es = sorted((min(u, v), max(u, v)) for u, v in G.edges())
    edges = hashlib.sha1(f'n={G.number_of_nodes()};'.encode() + json.dumps(es).encode()).hexdigest()
    if (edges, order) != (entry['g0_sha1'], entry['g0_order_sha1']):
        raise ValueError(f"hash mismatch: seed {entry['seed']} {entry['split']} target {entry['target_id']}")
    return G


def load(path):
    with open(path) as f:
        head = json.loads(next(f))
        for line in f:
            e = json.loads(line)
            yield e, (graph(e) if head['graphs'] else None)


if __name__ == '__main__':
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'direction5/results/start_graphs')
    files = graphs = targets = 0
    for p in sorted(root.rglob('*.jsonl')):
        files += 1
        for e, G in load(p):
            targets += 1
            if G is not None:
                graphs += 1
                if (G.number_of_nodes(), G.number_of_edges(), nx.is_connected(G)) != (e['n_nodes'], e['n_edges'], e['connected']):
                    raise ValueError(f'{p}: size or connectivity differs')
    print(f'{files} files, {targets} targets, {graphs} start graphs; all hashes match')
