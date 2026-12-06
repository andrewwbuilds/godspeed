"""Checkpoint serialisation of the physical world state.

A checkpoint is a plain dictionary:

    {
      "format": "godseed-world",
      "schema_version": int,
      "config": <json string of WorldConfig>,
      "arrays": {<pytree path>: numpy.ndarray, ...},
    }

It covers terrain, resources, objects, agent biology, ids and slot
assignments, counters, pending interventions, hazards and the simulation RNG
key. Neural parameters, optimiser and recurrent state belong to the learning
engine's checkpoint. Analytics history belongs to Engineer 3. Combine them by
nesting this dictionary.

``WorldState`` is a plain PyTree, so Orbax can also save it directly
(``orbax.checkpoint.PyTreeCheckpointer().save(path, state)``).

Determinism: restoring a checkpoint and continuing on the same backend and
JAX version reproduces the original trajectory bit for bit (see
tests/simulation/test_persistence.py). We don't promise bitwise equality
across devices (CPU vs GPU) or library versions.
"""

from __future__ import annotations

import json
from typing import Any

import jax
import numpy as np

from simulation import spec

from .config import WorldConfig

FORMAT = "godseed-world"


def _paths(tree) -> list[tuple[str, Any]]:
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return [(jax.tree_util.keystr(p), leaf) for p, leaf in flat]


def serialize(cfg: WorldConfig, state) -> dict:
    arrays = {k: np.asarray(v) for k, v in _paths(state)}
    return {
        "format": FORMAT,
        "schema_version": spec.SCHEMA_VERSION,
        "config": cfg.to_json(),
        "arrays": arrays,
    }


def restore(checkpoint: dict):
    if checkpoint.get("format") != FORMAT:
        raise ValueError("not a godseed world checkpoint")
    if int(checkpoint["schema_version"]) != spec.SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint schema {checkpoint['schema_version']} != {spec.SCHEMA_VERSION}"
        )
    cfg = WorldConfig.from_json(checkpoint["config"])
    from .env import _reset  # local import to avoid a cycle

    template = jax.eval_shape(lambda k: _reset(cfg, k), jax.random.PRNGKey(0))
    flat, treedef = jax.tree_util.tree_flatten_with_path(template)
    arrays = checkpoint["arrays"]
    leaves = []
    for path, shaped in flat:
        key = jax.tree_util.keystr(path)
        if key not in arrays:
            raise ValueError(f"checkpoint missing array {key}")
        arr = np.asarray(arrays[key])
        if arr.shape != shaped.shape or arr.dtype != shaped.dtype:
            raise ValueError(
                f"{key}: expected {shaped.shape}/{shaped.dtype}, got {arr.shape}/{arr.dtype}"
            )
        leaves.append(jax.numpy.asarray(arr))
    return cfg, jax.tree_util.tree_unflatten(treedef, leaves)


def save_checkpoint(path: str, cfg: WorldConfig, state) -> None:
    ckpt = serialize(cfg, state)
    meta = json.dumps({k: ckpt[k] for k in ("format", "schema_version", "config")})
    np.savez_compressed(path, __meta__=np.frombuffer(meta.encode(), np.uint8), **ckpt["arrays"])


def load_checkpoint(path: str):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(bytes(data["__meta__"]).decode())
        arrays = {k: data[k] for k in data.files if k != "__meta__"}
    meta["arrays"] = arrays
    return restore(meta)
