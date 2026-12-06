# Analytics probe scripts

Standalone verification scripts for the SYNTHETIC numbers quoted in
`docs/analytics/methods.md`. Part A is information/communication statistics, Part B is social
structure, economics and culture. Every number these scripts print is synthetic fixture output
and every script says `SYNTHETIC` in its own output; none of it is a result from a GODSEED run.

Run every command from the repo root. `uv` fetches the pinned dependencies per command, so no
project extra is needed. Recorded transcript of each invocation (exact command, date, machine,
full stdout) lives in `outputs/<script>_<section>.txt`.

Re-run everything, sequentially:

```bash
for sec in events spatial spatialw spatialb spatials er reslim speed wl recip dol gini nbda curve
do uv run --python 3.11 --with numpy --with scipy --with networkx==3.6.1 --with igraph \
   --with leidenalg --with pynauty --with scikit-learn --with polars --with duckdb \
   python docs/analytics/probes/social_fixtures_probe.py "$sec"; done
```

## Scripts

Runtimes are wall clock on this machine (Linux, 2 vCPU, 7 GB, `nproc` = 2), including `uv`
startup, measured 2026-12-05 with nothing else running.

| Script | What it verifies | Command per section | Seed | Runtime | Numbers appear in |
|---|---|---|---|---|---|
| `mi_estimators_probe.py` | Plug-in / Miller–Madow / jackknife / Chao–Shen / shuffle-subtracted MI against the analytic bias `(kx-1)(ky-1)/2N` for a 17×9 table, plus a known positive (y = x mod 9 w.p. 0.5). `null`: FPR of the "statistic > 95th pct of B=1000 permutations" rule under independent i.i.d. and persistent sequences, and the binomial tails for 7/10 and 1/10. `timing`: cost of 1,000 batched i.i.d. permutations. | `uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py bias` (24.2 s)<br>`uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py null` (82.0 s)<br>`uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py timing` (3.0 s) | 20261206 (all sections) | 109 s total | Part A §1.3 (C1), §2.2 (C2), §1.3 implementation (C4) |
| `cic_probe.py` | One-step CIC (Lowe Alg. 1) for a listener that maps symbol → direction w.p. 0.9, under uniform / deterministic / 94%-one-symbol speakers, and the shuffle-influence KL; shows CIC ≤ H(speaker policy) and 0 for a deterministic speaker or a listener that ignores symbols. | `uv run -q --with numpy --with scipy python docs/analytics/probes/cic_probe.py` (0.5 s) | 20261208 | 0.5 s | Part A §3.1 (C3) |
| `cmi_probe.py` | Plug-in I(m; y\|o) against a within-strata permutation null and a global permutation null in redundant / complementary / random-message worlds (16 symbols, 8 directions, 9 receiver states, N = 3000 × 10 runs, B = 1000), then the leave-one-run-out multinomial-logistic decoder gain. | `uv run -q --with numpy --with scipy --with scikit-learn python docs/analytics/probes/cmi_probe.py` (56.1 s) | 20261207 | 56.1 s | Part A §4.1 and §4.2 (C5) |
| `shift_calibration_probe.py` | Type-I size of the circular track-shift null on 20 independent 4-patch membership chains with no space and no social term (T = 300 and T = 3000, 200 agents, 1% switch rate, B = 100/40): shows the shift null rejects for the max-type strongest-partner statistic when residence time is T/3 and stays nominal for the additive total co-location statistic. | `uv run --python 3.11 --with numpy python docs/analytics/probes/shift_calibration_probe.py` (117.0 s) | world seeds 100 + w, w = 0..19; shift-null seeds w·1000 + k | 117.0 s | Part B §2.2 and §2.4 |
| `social_fixtures_probe.py` | Graph nulls and statistics for part B, one section each: `events` (Polars/DuckDB edge aggregation cost), `spatial` (rewiring and full-track time-shift nulls), `spatialw` (windowed shift, w = 30), `spatialb` (50-tick burn-in dropped), `spatials` (co-located identity swap), `er` (Leiden Q on Erdős–Rényi), `reslim` (ring of 30 K5 cliques), `speed` (Louvain/Leiden/multilevel time, Q, NMI), `wl` (WL hash collision vs nauty certificate), `recip` (r, ρ, directed-swap null), `dol` (division of labour vs global and zone-matched nulls), `gini` (small-sample Gini bias and bootstrap CI), `nbda` (OADA ŝ and LRT with and without a resource ILV), `curve` (asocial 3-step vs 1-step acquisition curve). | `uv run --python 3.11 --with numpy --with scipy --with networkx==3.6.1 --with igraph --with leidenalg --with pynauty --with scikit-learn --with polars --with duckdb python docs/analytics/probes/social_fixtures_probe.py events` (4.7 s)<br>… ` spatial` (1092.3 s)<br>… ` spatialw` (101.2 s)<br>… ` spatialb` (163.1 s)<br>… ` spatials` (268.2 s)<br>… ` er` (9.3 s)<br>… ` reslim` (0.8 s)<br>… ` speed` (4.2 s)<br>… ` wl` (0.8 s)<br>… ` recip` (5.9 s)<br>… ` dol` (1.7 s)<br>… ` gini` (1.6 s)<br>… ` nbda` (1.7 s)<br>… ` curve` (0.8 s) | SEED = 20261206; per-replicate null seeds derived from it inside each section | 1656 s total | Part B §1 (`events`), §2.4 (`spatial`, `spatialw`, `spatialb`, `spatials`), §3 (`er`, `reslim`, `speed`), §4 (`recip`), §5 (`dol`, `gini`), §6 (`wl`), §7 (`nbda`, `curve`) |

`social_fixtures_probe.py` with no arguments runs every section except `spatialw`, `spatialb`
and `spatials`, which must be named explicitly because they are the expensive follow-ups to
`spatial`.

## Notes

- **Machine-dependent numbers.** Anything printed in seconds (C4 in Part A §1.3, the `speed`
  and `events` sections of Part B, the `took N s` trailer of each social section) is a
  measurement of the machine, not of the fixture. They were re-measured here and differ from
  the values quoted in the docs by 10–30%; every count, Q, NMI, p, statistic and CI is
  bit-identical to the docs. (The `spatials` p-value list prints ten 0.02 values; some viewers
  collapse repeated tokens to `[0.02, 0.02]`, and the doc's line was captured that way.)
- **`spatial` is slow by construction**: 2 × (100 NetworkX `double_edge_swap` rewirings of a
  12k-edge graph + 200 dense co-location recomputations) at 200 agents × 300 ticks. 18 minutes
  on 2 vCPU; the doc's "infeasible at 10k agents" projection refers to this section.
- **Expected warnings.** `wl` prints a NetworkX `UserWarning` that hashes changed in v3.5 — that
  version binding is exactly why the doc requires storing `networkx.__version__` with a
  canonical form. `uv` may build `pynauty` from source (C toolchain required, GPL-3).
- **Do not weaken the seeds.** Every printed value depends on the RNG call order in these
  scripts; reordering RNG draws silently changes the doc numbers even with the same seed.
