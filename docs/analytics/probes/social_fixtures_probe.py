"""SYNTHETIC fixtures for methods part B: graph nulls, community detection, reciprocity,
division of labour, Gini bias, WL hashing, OADA fits, diffusion curves and event aggregation.

SYNTHETIC: all outputs are synthetic.
Reproduce from the repo root, naming any subset of sections as arguments (default: every
section except spatialw/spatialb/spatials, which must be named explicitly):
  uv run --python 3.11 --with numpy --with scipy --with networkx==3.6.1 --with igraph \
      --with leidenalg --with pynauty --with scikit-learn --with polars --with duckdb \
      python docs/analytics/probes/social_fixtures_probe.py [section...]
Sections: events, spatial, spatialw, spatialb, spatials, er, reslim, speed, recip, dol, gini,
wl, nbda, curve.
Seed: SEED = 20261206; per-replicate null seeds are derived from it inside each section.
"""
import math
import os
import random
import sys
import time

import igraph as ig
import leidenalg as la
import networkx as nx
import numpy as np
from scipy import optimize, stats

SEED = 20261206
SECTIONS = set(sys.argv[1:]) or {
    "spatial", "er", "reslim", "speed", "wl", "recip", "dol", "gini", "nbda", "curve", "events"
}


def perm_p(obs, null):
    return (1 + np.sum(null >= obs)) / (1 + len(null))


def leiden_q(edges, n, weights=None, seed=0):
    g = ig.Graph(n=n, edges=edges)
    p = la.find_partition(g, la.ModularityVertexPartition, weights=weights, seed=seed)
    return p.modularity, len(p)


# ---------------------------------------------------------------- 2. spatial confound
def simulate_tracks(rng, N=200, T=300, L=60, n_patch=4, pairs=0):
    centers = np.array([[15, 15], [15, 45], [45, 15], [45, 45]], float)[:n_patch]
    home = rng.integers(0, n_patch, N)
    pos = centers[home] + rng.normal(0, 4, (N, 2))
    tracks = np.empty((T, N, 2), np.int32)
    for t in range(T):
        move = rng.random(N) < 0.01  # occasional migration to a random patch
        home[move] = rng.integers(0, n_patch, move.sum())
        pos += 0.15 * (centers[home] - pos) + rng.normal(0, 1.2, (N, 2))
        if pairs:
            # planted social preference: follower i+1 stays next to leader i (pairs disjoint)
            lead = np.arange(0, 2 * pairs, 2)
            pos[lead + 1] = pos[lead] + rng.normal(0, 0.5, (pairs, 2))
        np.clip(pos, 0, L - 1, out=pos)
        tracks[t] = np.rint(pos).astype(np.int32)
    return tracks


def coloc_matrix(tracks):
    T, N, _ = tracks.shape
    W = np.zeros((N, N), np.int32)
    for t in range(T):
        d = np.abs(tracks[t][:, None, :] - tracks[t][None, :, :]).max(-1)
        W += (d <= 1)
    np.fill_diagonal(W, 0)
    return W


def stats_from_W(W, kmin=3, seed=0):
    A = np.triu(W >= kmin, 1)
    iu = np.argwhere(A)
    q, _ = leiden_q([tuple(e) for e in iu], W.shape[0], seed=seed)
    s = W.max(1).mean()  # mean strongest-partner co-location count
    wu = np.argwhere(np.triu(W > 0, 1))
    qw, _ = leiden_q([tuple(e) for e in wu], W.shape[0],
                     weights=W[wu[:, 0], wu[:, 1]].astype(float).tolist(), seed=seed)
    return q, s, iu, qw


def section_spatial():
    print("## 2. spatial confound: proximity graph from patch-attracted agents (SYNTHETIC)")
    for label, pairs in (("no social preference", 0), ("planted 50 leader-follower pairs", 50)):
        rng = np.random.default_rng(SEED)
        tr = simulate_tracks(rng, pairs=pairs)
        W = coloc_matrix(tr)
        q_obs, s_obs, iu, qw_obs = stats_from_W(W)
        # null A: degree-preserving rewiring (Maslov-Sneppen) of the thresholded graph
        G = nx.Graph()
        G.add_nodes_from(range(W.shape[0]))
        G.add_edges_from(map(tuple, iu))
        qa = []
        for k in range(100):
            H = G.copy()
            nx.double_edge_swap(H, nswap=10 * H.number_of_edges(), max_tries=10**8, seed=SEED + k)
            qa.append(leiden_q(list(H.edges()), W.shape[0], seed=k)[0])
        # null B: data-stream permutation = independent circular time shift of each whole track
        qb, sb, qwb = [], [], []
        T = tr.shape[0]
        for k in range(100):
            r2 = np.random.default_rng(SEED + 1000 + k)
            sh = r2.integers(0, T, tr.shape[1])
            tr2 = np.stack([np.roll(tr[:, i], sh[i], axis=0) for i in range(tr.shape[1])], 1)
            q2, s2, _, qw2 = stats_from_W(coloc_matrix(tr2), seed=k)
            qb.append(q2)
            sb.append(s2)
            qwb.append(qw2)
        qa, qb, sb, qwb = map(np.array, (qa, qb, sb, qwb))
        print(f"[{label}] edges={len(iu)} Q_obs={q_obs:.3f} | rewire null Q mean={qa.mean():.3f} "
              f"max={qa.max():.3f} p={perm_p(q_obs, qa):.3f}"
              f" | time-shift null Q mean={qb.mean():.3f} sd={qb.std():.3f} "
              f"p={perm_p(q_obs, qb):.3f}")
        print(f"[{label}] weighted Q_obs={qw_obs:.3f} | time-shift null weighted Q "
              f"mean={qwb.mean():.3f} sd={qwb.std():.4f} p={perm_p(qw_obs, qwb):.3f}")
        print(f"[{label}] strongest-partner S_obs={s_obs:.1f} | time-shift null S "
              f"mean={sb.mean():.1f} max={sb.max():.1f} p={perm_p(s_obs, sb):.3f}")


# ---------------------------------------------------------------- 3. modularity of random graphs
def section_er():
    print("## 3a. Leiden modularity of Erdos-Renyi G(n,m) graphs (SYNTHETIC; Guimera 2004 effect)")
    for n, k in ((1000, 4), (1000, 10), (10000, 10)):
        qs = []
        for s in range(5):
            random.seed(SEED + s)
            g = ig.Graph.Erdos_Renyi(n=n, m=n * k // 2)
            p = la.find_partition(g, la.ModularityVertexPartition, seed=s)
            qs.append((p.modularity, len(p)))
        q = np.array(qs)
        print(f"n={n} <k>={k}: Q mean={q[:,0].mean():.3f} (min {q[:,0].min():.3f}, "
              f"max {q[:,0].max():.3f}), communities mean={q[:,1].mean():.0f}")


def section_reslim():
    print("## 3b. resolution limit: ring of 30 K5 cliques joined by single edges (SYNTHETIC)")
    G = nx.ring_of_cliques(30, 5)
    for gamma in (1.0, 2.0):
        c = nx.community.louvain_communities(G, resolution=gamma, seed=SEED)
        g = ig.Graph.from_networkx(G)
        p = la.find_partition(g, la.RBConfigurationVertexPartition, resolution_parameter=gamma,
                              seed=1)
        print(f"gamma={gamma}: nx louvain communities={len(c)}, leidenalg communities={len(p)} "
              "(true cliques=30)")
    q_true = nx.community.modularity(G, [set(range(5 * i, 5 * i + 5)) for i in range(30)])
    q_pair = nx.community.modularity(G, [set(range(10 * i, 10 * i + 10)) for i in range(15)])
    print(f"Q(30 cliques)={q_true:.4f}  Q(15 merged pairs)={q_pair:.4f}")


def section_speed():
    from sklearn.metrics import normalized_mutual_info_score as nmi

    print("## 3c. community detection speed and accuracy on planted partition "
          f"(SYNTHETIC; this machine, os.cpu_count()={os.cpu_count()})")
    for n, B in ((1000, 10), (10000, 100)):
        size = n // B
        pin, pout = 10 / size, 5 / (n - size)
        pref = np.full((B, B), pout)
        np.fill_diagonal(pref, pin)
        random.seed(SEED)
        g = ig.Graph.SBM(pref.tolist(), [size] * B)
        truth = np.repeat(np.arange(B), size)
        G = nx.Graph(g.get_edgelist())
        G.add_nodes_from(range(n))
        res = {}
        t = time.perf_counter()
        c = nx.community.louvain_communities(G, seed=1)
        res["networkx.louvain"] = (time.perf_counter() - t, c)
        t = time.perf_counter()
        p = g.community_multilevel()
        res["igraph.multilevel"] = (time.perf_counter() - t, list(p))
        t = time.perf_counter()
        p = g.community_leiden(objective_function="modularity", n_iterations=-1)
        res["igraph.leiden"] = (time.perf_counter() - t, list(p))
        t = time.perf_counter()
        p = la.find_partition(g, la.ModularityVertexPartition, seed=1)
        res["leidenalg"] = (time.perf_counter() - t, list(p))
        print(f"n={n} m={g.ecount()} blocks={B}")
        for k, (dt, comms) in res.items():
            lab = np.empty(n, int)
            for i, cc in enumerate(comms):
                lab[list(cc)] = i
            q = g.modularity(lab.tolist())
            print(f"  {k:18s} time={dt:.3f}s communities={len(comms)} Q={q:.3f} "
                  f"NMI={nmi(truth, lab):.3f}")


# ---------------------------------------------------------------- 6. WL hash collision
def section_wl():
    import pynauty

    print("## 6. WL hash collision vs exact canonical certificate (SYNTHETIC)")
    pairs = {"C6 vs 2xC3": (nx.cycle_graph(6),
                            nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))),
             "C8 vs 2xC4 (same degree seq)": (nx.cycle_graph(8),
                                              nx.disjoint_union(nx.cycle_graph(4),
                                                                nx.cycle_graph(4)))}

    def cert(G):
        G = nx.convert_node_labels_to_integers(G)
        g = pynauty.Graph(G.number_of_nodes(), adjacency_dict={u: list(G[u]) for u in G})
        return pynauty.certificate(g)

    for k, (a, b) in pairs.items():
        ha = nx.weisfeiler_lehman_graph_hash(a, iterations=5)
        hb = nx.weisfeiler_lehman_graph_hash(b, iterations=5)
        print(f"{k}: WL equal={ha == hb} isomorphic={nx.is_isomorphic(a, b)} "
              f"nauty-certificate equal={cert(a) == cert(b)}")
    a, b = pairs["C6 vs 2xC3"]
    for G in (a, b):
        nx.set_node_attributes(G, {u: "part" for u in G}, "kind")
    print("with uniform node labels: WL equal=",
          nx.weisfeiler_lehman_graph_hash(a, node_attr="kind")
          == nx.weisfeiler_lehman_graph_hash(b, node_attr="kind"))


# ---------------------------------------------------------------- 4. reciprocity
def garlaschelli_rho(D):
    n = D.number_of_nodes()
    edge_count = D.number_of_edges()
    r = sum(1 for u, v in D.edges() if D.has_edge(v, u)) / edge_count
    abar = edge_count / (n * (n - 1))
    return r, (r - abar) / (1 - abar)


def section_recip():
    print("## 4. reciprocity r and Garlaschelli-Loffredo rho (SYNTHETIC)")
    rng = np.random.default_rng(SEED)
    D0 = nx.gnm_random_graph(500, 2500, directed=True, seed=SEED)
    D1 = nx.DiGraph()
    D1.add_nodes_from(range(500))
    while D1.number_of_edges() < 2500:
        u, v = rng.integers(0, 500, 2)
        if u != v:
            D1.add_edge(u, v)
            if rng.random() < 0.4:
                D1.add_edge(v, u)
    for k, D in (("directed G(n,m)", D0), ("planted 40% reciprocation", D1)):
        r, rho = garlaschelli_rho(D)
        null = []
        for s in range(50):
            H = D.copy()
            nx.directed_edge_swap(H, nswap=2 * H.number_of_edges(), max_tries=10**7, seed=s)
            null.append(garlaschelli_rho(H)[0])
        null = np.array(null)
        print(f"{k}: r={r:.4f} rho={rho:.4f} "
              f"nx.overall_reciprocity={nx.overall_reciprocity(D):.4f} | "
              f"directed-swap null r mean={null.mean():.4f} max={null.max():.4f}")


# ---------------------------------------------------------------- 5. division of labour
def mi_dol(ind, task):
    C = np.zeros((ind.max() + 1, task.max() + 1))
    np.add.at(C, (ind, task), 1)
    P = C / C.sum()
    pi = P.sum(1, keepdims=True)
    pt = P.sum(0, keepdims=True)
    nz = P > 0
    mi = (P[nz] * np.log(P[nz] / (pi @ pt)[nz])).sum()
    Hi = -(pi[pi > 0] * np.log(pi[pi > 0])).sum()
    Ht = -(pt[pt > 0] * np.log(pt[pt > 0])).sum()
    return mi / Ht, mi / Hi


def section_dol():
    print("## 5a. DOL = I(ind;task)/H(task) with individual-permutation and "
          "location-matched nulls (SYNTHETIC)")
    rng = np.random.default_rng(SEED)
    N, acts, Z, K = 80, 40, 4, 4
    zone = np.repeat(np.arange(Z), N // Z)
    ind = np.repeat(np.arange(N), acts)
    scen = {}
    scen["random generalists"] = rng.integers(0, K, N * acts)
    pref = rng.integers(0, K, N)
    scen["planted specialists (p=0.7)"] = np.where(
        rng.random(N * acts) < 0.7, pref[ind], rng.integers(0, K, N * acts))
    # geographic coincidence: each zone's resource favours task == zone; agent preference absent
    scen["geography only"] = np.where(
        rng.random(N * acts) < 0.8, zone[ind], rng.integers(0, K, N * acts))
    # geography + individual preference between two locally available tasks
    pref2 = rng.integers(0, 2, N)
    loc_tasks = np.stack([zone, (zone + 1) % K], 1)
    pick = np.where(rng.random(N * acts) < 0.8, pref2[ind], 1 - pref2[ind])
    scen["geography + planted within-zone preference"] = loc_tasks[ind, pick]
    for k, task in scen.items():
        obs = mi_dol(ind, task)[0]
        n1, n2 = [], []
        for s in range(500):
            r2 = np.random.default_rng(s)
            n1.append(mi_dol(ind, r2.permutation(task))[0])
            t2 = task.copy()
            for z in range(Z):  # permute acts only within the same zone stratum
                m = zone[ind] == z
                t2[m] = r2.permutation(task[m])
            n2.append(mi_dol(ind, t2)[0])
        n1, n2 = np.array(n1), np.array(n2)
        print(f"{k}: DOL={obs:.3f} | global-perm null mean={n1.mean():.3f} "
              f"p={perm_p(obs, n1):.3f} | zone-matched null mean={n2.mean():.3f} "
              f"p={perm_p(obs, n2):.3f}")


def gini(x):
    x = np.sort(x)
    n = len(x)
    return (2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())


def section_gini():
    true_g = round(2 * stats.norm.cdf(1 / math.sqrt(2)) - 1, 4)
    print("## 5b. Gini small-sample bias, lognormal(sigma=1) (SYNTHETIC); "
          f"true G = 2*Phi(1/sqrt2)-1 = {true_g}")
    rng = np.random.default_rng(SEED)
    for n in (5, 10, 30, 100, 1000):
        g = np.array([gini(rng.lognormal(0, 1, n)) for _ in range(20000 if n < 1000 else 2000)])
        print(f"n={n}: mean plug-in G={g.mean():.4f}  "
              f"mean n/(n-1)-corrected={g.mean() * n / (n - 1):.4f}")
    x = rng.lognormal(0, 1, 30)
    bs = np.array([gini(rng.choice(x, 30)) * 30 / 29 for _ in range(10000)])
    print(f"one n=30 sample: corrected G={gini(x) * 30 / 29:.4f}, "
          f"95% percentile bootstrap CI=({np.percentile(bs, 2.5):.4f}, "
          f"{np.percentile(bs, 97.5):.4f})")


# ---------------------------------------------------------------- 7. NBDA (OADA)
def simulate_diffusion(rng, A, s, base, max_t=100000):
    n = A.shape[0]
    z = np.zeros(n, bool)
    order = []
    while not z.all():
        rate = base * (s * (A @ z) + 1.0)
        rate[z] = 0
        i = rng.choice(n, p=rate / rate.sum())
        z[i] = True
        order.append(i)
    return order


def oada_negll(s, A, order, ilv=None, beta=0.0):
    n = A.shape[0]
    z = np.zeros(n, bool)
    nll = 0.0
    a = np.exp(beta * ilv) if ilv is not None else np.ones(n)
    for i in order:
        rate = a * (s * (A @ z) + 1.0)
        rate[z] = 0
        nll -= math.log(rate[i] / rate.sum())
        z[i] = True
    return nll


def fit_oada(A, orders, ilv=None):
    def f(th):
        return sum(oada_negll(math.exp(th[0]), A, o, ilv, th[1] if ilv is not None else 0.0)
                   for o in orders)

    def f0(th):
        return sum(oada_negll(0.0, A, o, ilv, th[0] if ilv is not None else 0.0)
                   for o in orders)

    r1 = optimize.minimize(f, x0=[0.0, 0.0], method="Nelder-Mead")
    if ilv is not None:
        r0 = optimize.minimize(f0, x0=[0.0], method="Nelder-Mead")
        nll0 = r0.fun
    else:
        nll0 = f0([0.0])
    lrt = max(0.0, 2 * (nll0 - r1.fun))
    return math.exp(r1.x[0]), lrt, 0.5 * stats.chi2.sf(lrt, 1)  # boundary: 50:50 chi2 mixture


def section_nbda():
    print("## 7. OADA (order-of-acquisition NBDA) fixtures, 3 independent diffusions "
          "per scenario (SYNTHETIC)")
    rng = np.random.default_rng(SEED)
    n = 60
    xy = rng.uniform(0, 10, (n, 2))
    D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    A = np.exp(-D / 1.5)  # proximity association network
    np.fill_diagonal(A, 0)
    A /= A.sum(1).max()
    patch = np.array([1.0, 1.0])
    dpatch = np.linalg.norm(xy - patch, axis=1)
    ilv = -(dpatch - dpatch.mean()) / dpatch.std()
    for label, s_true, base in (
            ("asocial, uniform baseline", 0.0, np.ones(n)),
            ("social s=10", 10.0, np.ones(n)),
            ("asocial, spatially graded baseline (near resource learns first)", 0.0,
             np.exp(2.0 * ilv))):
        orders = [simulate_diffusion(np.random.default_rng(SEED + k), A, s_true, base)
                  for k in range(3)]
        s_hat, lrt, p = fit_oada(A, orders)
        s_hat2, lrt2, p2 = fit_oada(A, orders, ilv=ilv)
        print(f"[{label}] no ILV: s_hat={s_hat:.2f} LRT={lrt:.2f} p={p:.3g} | "
              f"with distance-to-resource ILV: s_hat={s_hat2:.2f} LRT={lrt2:.2f} p={p2:.3g}")


def section_curve():
    print("## 7b. diffusion curve of a purely asocial 3-step task (Erlang-3 latency, SYNTHETIC)")
    rng = np.random.default_rng(SEED)
    t = rng.gamma(3, 1.0, 1000)
    counts, _ = np.histogram(t, bins=np.arange(0, 11))
    print("new acquirers per unit time t=0..9:", counts.tolist())
    print("single-step asocial (exponential) for comparison:",
          np.histogram(rng.exponential(1.0, 1000), bins=np.arange(0, 11))[0].tolist())


# ---------------------------------------------------------------- 1. event -> edge aggregation cost
def section_events():
    import duckdb
    import polars as pl

    print("## 1. edge aggregation from SYNTHETIC give events (this machine)")
    rng = np.random.default_rng(SEED)
    for n_ev, n_ag in ((1_000_000, 1000), (10_000_000, 10000)):
        df = pl.DataFrame({"tick": np.sort(rng.integers(0, 100000, n_ev)),
                           "agent_id": rng.integers(0, n_ag, n_ev),
                           "target_id": rng.integers(0, n_ag, n_ev)})
        t = time.perf_counter()
        e = (df.filter(pl.col("agent_id") != pl.col("target_id"))
             .with_columns((pl.col("tick") // 1000).alias("win"))
             .group_by(["win", "agent_id", "target_id"]).agg(pl.len().alias("w")))
        dt_pl = time.perf_counter() - t
        t = time.perf_counter()
        r = duckdb.sql("select tick//1000 as win, agent_id, target_id, count(*) w from df "
                       "where agent_id<>target_id group by all").pl()
        dt_dd = time.perf_counter() - t
        t = time.perf_counter()
        last = e.filter(pl.col("win") == 50)
        g = ig.Graph(n=n_ag,
                     edges=list(zip(last["agent_id"].to_list(),
                                    last["target_id"].to_list(), strict=True)),
                     directed=True)
        dt_ig = time.perf_counter() - t
        print(f"events={n_ev:,} agents={n_ag:,}: polars group_by {dt_pl:.2f}s -> "
              f"{e.height:,} windowed edges; duckdb {dt_dd:.2f}s -> {r.height:,}; "
              f"igraph build one window ({g.ecount():,} edges) {dt_ig:.3f}s")


for name in ["events", "spatial", "er", "reslim", "speed", "recip", "dol", "gini", "wl", "nbda",
             "curve"]:
    if name in SECTIONS:
        t0 = time.perf_counter()
        globals()[f"section_{name}"]()
        print(f"(section {name} took {time.perf_counter() - t0:.1f}s)\n", flush=True)


# ---------------------------------------------------------------- 2b. windowed time-shift null
def windowed_shift(tr, rng, win):
    T, N, _ = tr.shape
    out = tr.copy()
    for s in range(0, T, win):
        seg = tr[s:s + win]
        length = seg.shape[0]
        sh = rng.integers(0, length, N)
        for i in range(N):
            out[s:s + length, i] = np.roll(seg[:, i], sh[i], axis=0)
    return out


def section_spatialw():
    print("## 2b. spatial confound with windowed time-shift null (SYNTHETIC)")
    for label, pairs in (("no social preference", 0), ("planted 50 leader-follower pairs", 50)):
        tr = simulate_tracks(np.random.default_rng(SEED), pairs=pairs)
        q_obs, s_obs, _, qw_obs = stats_from_W(coloc_matrix(tr))
        for win in (30,):
            qb, sb, qwb = [], [], []
            for k in range(100):
                tr2 = windowed_shift(tr, np.random.default_rng(SEED + 2000 + k), win)
                q2, s2, _, qw2 = stats_from_W(coloc_matrix(tr2), seed=k)
                qb.append(q2)
                sb.append(s2)
                qwb.append(qw2)
            qb, sb, qwb = map(np.array, (qb, sb, qwb))
            print(f"[{label}] window={win}: Q_obs={q_obs:.3f} null mean={qb.mean():.3f} "
                  f"sd={qb.std():.4f} p={perm_p(q_obs, qb):.3f} | "
                  f"weighted Q_obs={qw_obs:.3f} null mean={qwb.mean():.3f} "
                  f"p={perm_p(qw_obs, qwb):.3f} | S_obs={s_obs:.1f} "
                  f"null mean={sb.mean():.1f} max={sb.max():.1f} p={perm_p(s_obs, sb):.3f}",
                  flush=True)


if "spatialw" in SECTIONS:
    t0 = time.perf_counter()
    section_spatialw()
    print(f"(section spatialw took {time.perf_counter() - t0:.1f}s)\n", flush=True)


def section_spatialb(burn=50):
    print(f"## 2c. spatial confound after discarding a {burn}-tick burn-in "
          "(shared initial transient) (SYNTHETIC)")
    for label, pairs in (("no social preference", 0), ("planted 50 leader-follower pairs", 50)):
        tr = simulate_tracks(np.random.default_rng(SEED), pairs=pairs)[burn:]

        def full_shift(r, tr=tr):
            return np.stack([np.roll(tr[:, i], r.integers(0, tr.shape[0]), axis=0)
                             for i in range(tr.shape[1])], 1)

        def window_shift(r, tr=tr):
            return windowed_shift(tr, r, 30)

        q_obs, s_obs, _, qw_obs = stats_from_W(coloc_matrix(tr))
        for name, fn in (("full-track shift", full_shift),
                         ("windowed shift w=30", window_shift)):
            qb, sb, qwb = [], [], []
            for k in range(100):
                q2, s2, _, qw2 = stats_from_W(
                    coloc_matrix(fn(np.random.default_rng(SEED + 3000 + k))), seed=k)
                qb.append(q2)
                sb.append(s2)
                qwb.append(qw2)
            qb, sb, qwb = map(np.array, (qb, sb, qwb))
            print(f"[{label}] {name}: Q_obs={q_obs:.3f} null mean={qb.mean():.3f} "
                  f"p={perm_p(q_obs, qb):.3f} | weighted Q_obs={qw_obs:.3f} "
                  f"null mean={qwb.mean():.3f} p={perm_p(qw_obs, qwb):.3f} | "
                  f"S_obs={s_obs:.1f} null mean={sb.mean():.1f} max={sb.max():.1f} "
                  f"p={perm_p(s_obs, sb):.3f}", flush=True)


if "spatialb" in SECTIONS:
    t0 = time.perf_counter()
    section_spatialb()
    print(f"(section spatialb took {time.perf_counter() - t0:.1f}s)\n", flush=True)


def colocated_swap(tr, rng, centers):
    out = tr.copy()
    for t in range(tr.shape[0]):
        patch = np.argmin(((tr[t][:, None, :] - centers[None]) ** 2).sum(-1), 1)
        for k in range(len(centers)):
            idx = np.flatnonzero(patch == k)
            out[t, idx] = tr[t, rng.permutation(idx)]
    return out


def section_spatials():
    print("## 2d. co-located identity-swap null (permute agents among those in the same patch "
          "at each tick) (SYNTHETIC)")
    centers = np.array([[15, 15], [15, 45], [45, 15], [45, 45]], float)
    for label, pairs in (("no social preference", 0), ("planted 50 leader-follower pairs", 50)):
        tr = simulate_tracks(np.random.default_rng(SEED), pairs=pairs)
        s_obs = coloc_matrix(tr).max(1).mean()
        sb = np.array([
            coloc_matrix(colocated_swap(tr, np.random.default_rng(SEED + 4000 + k),
                                        centers)).max(1).mean() for k in range(100)])
        print(f"[{label}] S_obs={s_obs:.1f} null mean={sb.mean():.1f} "
              f"max={sb.max():.1f} p={perm_p(s_obs, sb):.3f}", flush=True)
    ps = []
    for w in range(10):
        tr = simulate_tracks(np.random.default_rng(SEED + 10 + w))
        s_obs = coloc_matrix(tr).max(1).mean()
        sb = np.array([
            coloc_matrix(colocated_swap(tr, np.random.default_rng(SEED + 5000 + 100 * w + k),
                                        centers)).max(1).mean() for k in range(50)])
        ps.append(perm_p(s_obs, sb))
    print(f"calibration, 10 independent no-social worlds, B=50: "
          f"share p<0.05 = {np.mean(np.array(ps) < 0.05):.2f}; "
          f"p-values={np.round(ps, 3).tolist()}", flush=True)


if "spatials" in SECTIONS:
    t0 = time.perf_counter()
    section_spatials()
    print(f"(section spatials took {time.perf_counter() - t0:.1f}s)\n", flush=True)
