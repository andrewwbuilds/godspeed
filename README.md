# GODSEED

Emergent-intelligence artificial-life simulation: neural agents that learn and evolve from random initialization.

## Engineer 2 learning workstream (branch `eng2/learning`)

```bash
uv venv -p 3.11 .venv && uv pip install -p .venv -e ".[dev]"
.venv/bin/pytest tests/learning -q
```

- `contracts/`: learning-side contract, schema 0.1.0 (proposal awaiting Engineers 1 and 3).
- `mocks/`: small JAX mock gridworld for learning development (not a production simulation).
- `agents/baselines/`: random and HEURISTIC BASELINE policies.
- `benchmarks/learning/`, `experiments/synthetic/` (SYNTHETIC data), `docs/learning/`.
