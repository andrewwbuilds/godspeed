"""Graph probe: community detection and degree-preserving rewiring. All data is SYNTHETIC.

Planted-partition graphs (k equal blocks, mean degree ~d, mixing mu = share of a node's
edges that leave its block) are generated once per size with igraph's SBM generator and the
same edge list is handed to every library. Reports median wall time over repeats, NMI vs
the planted blocks, and modularity of the found partition (computed by igraph for all).

Run:
  uv run --with networkx --with igraph --with leidenalg --with rustworkx --with scikit-learn \
      python docs/game/probes/graph_probe.py --seed 0
"""

from __future__ import annotations

import argparse
import platform
import random
import statistics
import time
from collections.abc import Callable
from importlib.metadata import version

import igraph as ig
import leidenalg
import networkx as nx
import numpy as np
from sklearn.metrics import normalized_mutual_info_score

try:
    import rustworkx as rx
except ImportError:
    rx = None


def planted_graph(n: int, k: int, d: float, mu: float, seed: int) -> tuple[ig.Graph, np.ndarray]:
    size = n // k
    p_in = d * (1 - mu) / (size - 1)
    p_out = d * mu / (n - size)
    pref = [[p_in if i == j else p_out for j in range(k)] for i in range(k)]
    random.seed(seed)
    ig.set_random_number_generator(random)
    g = ig.Graph.SBM(pref, [size] * k, directed=False)
    return g, np.repeat(np.arange(k), size)


def labels_from_sets(sets: list[set[int]], n: int) -> np.ndarray:
    lab = np.empty(n, dtype=np.int64)
    for c, members in enumerate(sets):
        lab[list(members)] = c
    return lab


def timed(fn: Callable[[], object], repeats: int) -> tuple[float, object]:
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000])
    ap.add_argument("--big", type=int, default=100_000, help="igraph-only size (0 to skip)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--degree", type=float, default=20.0)
    ap.add_argument("--mu", type=float, default=0.3)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    libs = ["networkx", "igraph", "leidenalg", "scikit-learn"] + (["rustworkx"] if rx else [])
    print("DATA: SYNTHETIC. python", platform.python_version(), platform.machine())
    print("versions:", {lib: version(lib) for lib in libs})
    print(
        f"seed={args.seed} k={args.k} mean_degree={args.degree} mu={args.mu} "
        f"repeats={args.repeats} (median)"
    )
    if rx is not None:
        has = [n for n in dir(rx) if "louvain" in n or "leiden" in n or "swap" in n]
        print("rustworkx community/rewire functions found:", has or "none")

    print("\n| n | edges | library / method | median s | NMI | modularity | communities |")
    print("|---:|---:|---|---:|---:|---:|---:|")
    rewire_rows = []
    sizes = args.sizes + ([args.big] if args.big else [])
    for n in sizes:
        g, truth = planted_graph(n, args.k, args.degree, args.mu, args.seed)
        m = g.ecount()
        edges = g.get_edgelist()
        big = n == args.big and n not in args.sizes
        methods: dict[str, Callable[[], np.ndarray]] = {
            "igraph community_multilevel": lambda g=g: np.array(
                g.community_multilevel().membership
            ),
            "igraph community_leiden (modularity)": lambda g=g: np.array(
                g.community_leiden(objective_function="modularity", n_iterations=-1).membership
            ),
            "leidenalg ModularityVertexPartition": lambda g=g: np.array(
                leidenalg.find_partition(
                    g, leidenalg.ModularityVertexPartition, seed=args.seed
                ).membership
            ),
        }
        if not big:
            gx = nx.Graph()
            gx.add_nodes_from(range(n))
            gx.add_edges_from(edges)
            methods["networkx louvain_communities"] = lambda gx=gx, n=n: labels_from_sets(
                nx.community.louvain_communities(gx, seed=args.seed), n
            )
            methods["networkx leiden_communities (modularity)"] = lambda gx=gx, n=n: (
                labels_from_sets(
                    nx.community.leiden_communities(gx, metric="modularity", seed=args.seed), n
                )
            )
        for name, fn in methods.items():
            try:
                t, lab = timed(fn, args.repeats)
            except (NotImplementedError, ImportError, TypeError, ValueError) as e:
                print(f"| {n:,} | {m:,} | {name} | n/a | | | | ({type(e).__name__}: {e})")
                continue
            nmi = normalized_mutual_info_score(truth, lab)
            q = g.modularity(lab.tolist())
            print(f"| {n:,} | {m:,} | {name} | {t:.3f} | {nmi:.3f} | {q:.3f} | {lab.max() + 1} |")

        deg = sorted(g.degree())

        def ig_rewire(g=g, m=m) -> list[int]:
            h = g.copy()
            h.rewire(n=m, allowed_edge_types="simple")
            return sorted(h.degree())

        t, d2 = timed(ig_rewire, args.repeats)
        assert d2 == deg
        rewire_rows.append((n, m, "igraph Graph.rewire (n=m swaps)", t))
        if not big:

            def nx_rewire(gx=gx, m=m) -> list[int]:
                h = gx.copy()
                nx.double_edge_swap(h, nswap=m, max_tries=100 * m, seed=args.seed)
                return sorted(d for _, d in h.degree())

            t, d2 = timed(nx_rewire, args.repeats)
            assert d2 == deg
            rewire_rows.append((n, m, "networkx double_edge_swap (nswap=m)", t))

    print("\nDegree-preserving rewiring null (one null graph; degree sequence asserted equal)\n")
    print("| n | edges | method | median s |")
    print("|---:|---:|---|---:|")
    for n, m, name, t in rewire_rows:
        print(f"| {n:,} | {m:,} | {name} | {t:.3f} |")


if __name__ == "__main__":
    main()
