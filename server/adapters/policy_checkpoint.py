"""Trained-policy adapter: frozen inference from an Experiment 1 (``learning/``) checkpoint.

Engineer 2 owns training; the server only *loads* a checkpoint and runs the recurrent policy
forward pass, one batched call per tick for every slot of one world. Nothing here writes to a
checkpoint, computes gradients or touches the optimizer: ``learning.api.freeze`` drops the
optimizer state and ``learning.api.act`` is the same function the Exp 1 runner uses.

Checkpoint layout (written by ``learning.checkpoint.save``, i.e. ``experiments.exp1_run``)::

    <checkpoint>/state/            Orbax StandardCheckpoint of the TrainingState pytree
    <checkpoint>/config/           Orbax JSON item: TrainConfig (agent, ppo, reward)

A world selects one with ``policy="checkpoint:<name>"`` where ``<name>`` is either an entry of
the registry file (``GODSPEED_POLICY_CONFIG``, default ``configs/game/policies.yaml``) or a
directory path relative to ``GODSPEED_POLICY_CHECKPOINTS`` (default
``benchmarks/learning/results/exp1/checkpoints``). Paths are confined to that root.
"""

from __future__ import annotations

import dataclasses
import functools
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from server.adapters.base import PolicyInfo, StatePart, hash_files

PREFIX = "checkpoint:"
REGISTRY_SCHEMA = "policy-registry/1"
DEFAULT_CONFIG = Path("configs/game/policies.yaml")
DEFAULT_ROOT = Path("benchmarks/learning/results/exp1/checkpoints")


class CheckpointError(Exception):
    """The policy reference or the checkpoint itself cannot be used."""


@dataclasses.dataclass(frozen=True)
class PolicyRegistry:
    """Name -> checkpoint directory, plus the root every path must stay inside."""

    root: Path
    entries: Mapping[str, tuple[str, str]]  # name -> (relative path, description)

    def describe(self) -> dict[str, dict[str, str]]:
        return {
            name: {"path": rel, "description": desc}
            for name, (rel, desc) in sorted(self.entries.items())
        }


def _inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def load_registry(config_path: Path | str | None, root: Path | str | None) -> PolicyRegistry:
    root_p = Path(root or DEFAULT_ROOT)
    entries: dict[str, tuple[str, str]] = {}
    path = Path(config_path or DEFAULT_CONFIG)
    if path.is_file():
        import yaml

        data = yaml.safe_load(path.read_text()) or {}
        for name, spec in (data.get("checkpoints") or {}).items():
            if isinstance(spec, str):
                entries[str(name)] = (spec, "")
            else:
                entries[str(name)] = (
                    str(spec.get("path", "")),
                    str(spec.get("description", "")),
                )
    return PolicyRegistry(root=root_p, entries=entries)


@functools.lru_cache(maxsize=8)
def _registry_for(config: str, root: str) -> PolicyRegistry:
    return load_registry(config, root)


def registry_from_settings(settings: Any) -> PolicyRegistry:
    return _registry_for(
        str(getattr(settings, "policy_config", DEFAULT_CONFIG)),
        str(getattr(settings, "policy_checkpoints", DEFAULT_ROOT)),
    )


def resolve(ref: str, settings: Any) -> tuple[Path, str, str]:
    """``ref`` (the part after ``checkpoint:``) -> (directory, display name, description)."""
    reg = registry_from_settings(settings)
    if ref in reg.entries:
        rel, desc = reg.entries[ref]
        name = ref
    else:
        rel, desc, name = ref, "", ref.lstrip("./")
    if not rel:
        raise CheckpointError(f"policy {ref!r} has no checkpoint path in the registry")
    path = Path(rel)
    path = path if path.is_absolute() else reg.root / path
    if not _inside(reg.root, path):
        raise CheckpointError(
            f"policy checkpoint {ref!r} resolves outside {reg.root}; use a registry name or a "
            "path relative to that root"
        )
    if not path.is_dir():
        raise CheckpointError(
            f"policy checkpoint {ref!r} not found at {path}; run the Experiment 1 command in "
            "docs/game/integration.md to produce it"
        )
    if not (path / "config").exists():
        raise CheckpointError(f"{path} is not an Orbax learning checkpoint (no config/ item)")
    return path, name, desc


def _rel_path(path: Path, settings: Any) -> str:
    root = Path(getattr(settings, "policy_checkpoints", DEFAULT_ROOT)).resolve()
    try:
        return str(path.resolve().relative_to(root))
    except ValueError:
        return str(path.resolve())


class PolicyCheckpoint:
    """Frozen recurrent policy from a ``learning.checkpoint`` directory.

    Recurrent memory is kept per slot on the host and reset where the simulation reports a
    new occupant (``born``), exactly as the Exp 1 evaluation loop does. Action selection is
    deterministic (argmax over valid actions) so a replayed world is bit-identical; the RNG
    key is still threaded per tick so a stochastic ablation could be added without changing
    the checkpoint format. Checkpoint and fork restore the memory through
    ``save_state``/``load_state``.
    """

    kind = "trained"

    def __init__(self, ref: str, observation_format: str, settings: Any):
        import jax
        import jax.numpy as jnp

        from learning import api

        self._jax = jax
        self._jnp = jnp
        self._api = api
        self.ref = ref
        path, self.name, self.description = resolve(ref, settings)
        self.path = path
        self.relative_path = _rel_path(path, settings)
        self.observation_format = observation_format
        try:
            state = api.restore_training_state(str(path))
        except Exception as exc:  # noqa: BLE001
            raise CheckpointError(f"cannot restore checkpoint {path}: {exc}") from exc
        cfg = state.config
        self.frozen = api.freeze(state)
        self.trained = {
            "sharing": cfg.ppo.sharing,
            "num_policies": int(cfg.ppo.num_policies),
            "trained_slots": int(cfg.ppo.num_slots),
            "hidden_size": int(cfg.agent.hidden_size),
            "recurrent": bool(cfg.agent.recurrent),
            "reward": cfg.reward.kind,
            "update_step": int(state.update_step),
            "env_steps": int(state.env_steps),
            "agent_steps": int(state.agent_steps),
        }
        self.seed = 0
        self._slots: int | None = None
        self.memory = None
        self.policy_id = None
        self._rng = None

    # -- PolicyAdapter -----------------------------------------------------------

    def info(self) -> PolicyInfo:
        t = self.trained
        return PolicyInfo(
            policy_id=f"learning.checkpoint:{self.name}",
            kind="trained",
            version=f"exp1-{t['sharing']}-gru@update{t['update_step']}",
            observation_format=self.observation_format,
            supports_learning=False,
            is_baseline=False,
            notes=(
                "FROZEN TRAINED POLICY: Engineer 2 Experiment 1 recurrent PPO (GRU) checkpoint "
                f"{self.relative_path}; deterministic inference, no learning in the server."
            ),
            checkpoint_ref=f"{PREFIX}{self.name}",
            metadata={"checkpoint": self.relative_path, **t},
        )

    def reset(self, seed: int) -> None:
        import jax

        self.seed = int(seed)
        self._rng = jax.random.key(self.seed ^ 0x5EED)
        self._slots = None
        self.memory = None
        self.policy_id = None

    def set_learning(self, enabled: bool) -> None:
        if enabled:
            raise ValueError(
                "a checkpoint policy is frozen here; continued learning runs in learning/ "
                "(Experiment runner), not in the server"
            )

    def _configure(self, slots: int) -> None:
        import jax.numpy as jnp

        if self.memory is not None and self._slots == slots:
            return
        if self.memory is not None and self._slots != slots:
            raise CheckpointError(
                f"policy slot count changed from {self._slots} to {slots}; a frozen policy "
                "needs a fixed world shape"
            )
        sharing = self.trained["sharing"]
        if sharing != "shared" and slots != self.trained["trained_slots"]:
            raise CheckpointError(
                f"checkpoint {self.name} was trained with {sharing} policies over "
                f"{self.trained['trained_slots']} slots; this world has {slots}"
            )
        self._slots = slots
        self.memory = jnp.zeros((slots, self.trained["hidden_size"]), jnp.float32)
        self.policy_id = jnp.zeros((slots,), jnp.int32)

    def act(self, observation: Mapping[str, Any]) -> Any:
        import jax
        import jax.numpy as jnp

        obs = observation["obs"]
        slots = int(obs.spatial_grid.shape[0])
        self._configure(slots)
        if self._rng is not None:
            self._rng, key = jax.random.split(self._rng)
        else:
            key = jax.random.fold_in(jax.random.key(self.seed ^ 0x5EED), observation["tick"])
        born = observation.get("born")
        reset = (
            jnp.asarray(born, bool) if born is not None
            else jnp.zeros((slots,), bool)
        )
        state = self.frozen.replace(policy_id=self.policy_id)
        action, memory, _ = self._api.act(
            state, obs, self.memory, key, reset=reset, deterministic=True
        )
        self.memory = memory
        return action

    def save_state(self, directory: Path) -> StatePart:
        import numpy as np

        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "policy_id": f"learning.checkpoint:{self.name}",
            "checkpoint": self.relative_path,
            "seed": self.seed,
            "sharing": self.trained["sharing"],
            "trained": self.trained,
        }
        (directory / "policy.json").write_text(json.dumps(meta, sort_keys=True))
        if self.memory is not None:
            np.savez_compressed(
                directory / "memory.npz",
                memory=np.asarray(self.memory),
                policy_id=np.asarray(self.policy_id),
            )
        return StatePart(
            owner="policy",
            version=self.info().version,
            files=hash_files(directory),
            rng={"kind": "jax split(key(seed ^ 0x5EED)) per tick", "seed": self.seed},
        )

    def load_state(self, directory: Path, part: StatePart) -> None:
        import numpy as np

        meta = json.loads((directory / "policy.json").read_text())
        if meta.get("checkpoint") != self.relative_path:
            raise CheckpointError(
                f"checkpoint world was saved with policy {meta.get('checkpoint')!r}, not "
                f"{self.relative_path!r}; fork it with the same policy"
            )
        self.seed = int(meta["seed"])
        import jax

        self._rng = jax.random.key(self.seed ^ 0x5EED)
        npz = directory / "memory.npz"
        if npz.exists():
            with np.load(npz) as data:
                self.memory = self._jnp.asarray(data["memory"])
                self.policy_id = self._jnp.asarray(data["policy_id"])
            self._slots = int(self.memory.shape[0])
        else:
            self.memory = None
            self.policy_id = None
            self._slots = None


def available() -> tuple[bool, str]:
    """Cheap probe for ``/adapters``: never imports jax on the event loop."""
    import importlib.util

    spec = importlib.util.find_spec("learning.api")
    if spec is None:
        return False, "learning.api is not importable (learning/ missing?)"
    return True, (
        "frozen Experiment 1 checkpoints via policy='checkpoint:<name>' "
        "(registry configs/game/policies.yaml)"
    )


def registry_summary(settings: Any) -> dict[str, dict[str, str]]:
    reg = registry_from_settings(settings)
    out = {}
    for name, (rel, desc) in sorted(reg.entries.items()):
        path = Path(rel)
        path = path if path.is_absolute() else reg.root / path
        out[name] = {
            "path": rel,
            "description": desc,
            "present": path.is_dir(),
        }
    return out


__all__ = [
    "CheckpointError",
    "PolicyCheckpoint",
    "PolicyRegistry",
    "available",
    "load_registry",
    "registry_summary",
    "resolve",
]
