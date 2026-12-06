"""World snapshots for rendering and analytics (privileged global view)."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from simulation import spec
from simulation.types import WorldSnapshot

from .config import Trait, WorldConfig
from .state import F32, I32, WorldState

RESOURCE_LAYERS = (
    "vegetation", "wood", "stone", "ore",
    "ground_food", "ground_water", "ground_wood", "ground_stone", "ground_ore",
    "mark", "elevation", "temperature_offset",
)
AGENT_VISUAL_FIELDS = (
    "orientation", "energy", "hydration", "health", "age", "body_mass",
    "held_material", "emitted_symbol", "generation", "parent_id", "genome_id", "body_temp",
)
OBJECT_STATE_FIELDS = (
    "alive", "row", "col", "material", "geometry", "mass", "durability", "held_by",
    "joint_n", "joint_e", "joint_s", "joint_w",
)


def get_snapshot(cfg: WorldConfig, state: WorldState) -> WorldSnapshot:
    ter, res, ag, ob = state.terrain, state.resources, state.agents, state.objects
    resources = jnp.stack(
        [res.vegetation, res.wood, res.stone, res.ore]
        + [res.ground[..., k] for k in range(spec.NUM_ITEM_KINDS)]
        + [res.marks.astype(F32), ter.elevation, ter.temperature_offset],
        axis=-1,
    ).astype(F32)
    hi = jnp.maximum(ag.held_object, 0)
    held_mat = jnp.where(ag.held_object >= 0, ob.material[hi], 0)
    visual = jnp.stack(
        [
            ag.orientation.astype(F32), ag.energy, ag.hydration, ag.health, ag.age.astype(F32),
            ag.traits[:, Trait.BODY_MASS], held_mat.astype(F32), ag.signal.astype(F32),
            ag.generation.astype(F32), ag.parent_id.astype(F32), ag.genome_id.astype(F32),
            ag.body_temp,
        ],
        axis=-1,
    )
    visual = jnp.where(ag.alive[:, None], visual, 0.0).astype(F32)
    objects = jnp.concatenate(
        [
            jnp.stack(
                [ob.alive.astype(F32), ob.pos[:, 0].astype(F32), ob.pos[:, 1].astype(F32),
                 ob.material.astype(F32), ob.geometry.astype(F32), ob.mass, ob.durability,
                 ob.held_by.astype(F32)], axis=-1),
            ob.joints.astype(F32),
        ],
        axis=-1,
    )
    return WorldSnapshot(
        schema_version=jnp.asarray(spec.SCHEMA_VERSION, I32),
        world_id=state.world_id,
        tick=state.tick,
        terrain=ter.terrain,
        resources=resources,
        agent_ids=jnp.where(ag.alive, ag.agent_id, spec.INVALID_ID),
        agent_positions=jnp.where(ag.alive[:, None], ag.pos, spec.INVALID_ID),
        agent_visual_states=visual,
        object_states=objects,
        population=ag.alive.sum().astype(I32),
    )


def snapshot_to_dict(snap: WorldSnapshot) -> dict[str, Any]:
    """Host-side JSON-compatible representation (lists of numbers)."""
    s = {k: np.asarray(v) for k, v in snap._asdict().items()}
    alive = s["agent_ids"] >= 0
    agents = []
    for i in np.nonzero(alive)[0]:
        rec = {"slot": int(i), "agent_id": int(s["agent_ids"][i]),
               "position": [int(x) for x in s["agent_positions"][i]]}
        rec.update({f: float(s["agent_visual_states"][i, j])
                    for j, f in enumerate(AGENT_VISUAL_FIELDS)})
        agents.append(rec)
    objs = []
    for i in np.nonzero(s["object_states"][:, 0] > 0)[0]:
        objs.append({"slot": int(i), **{f: float(s["object_states"][i, j])
                                         for j, f in enumerate(OBJECT_STATE_FIELDS)}})
    return {
        "schema_version": int(s["schema_version"]),
        "world_id": int(s["world_id"]),
        "tick": int(s["tick"]),
        "population": int(s["population"]),
        "terrain": s["terrain"].tolist(),
        "resource_layers": list(RESOURCE_LAYERS),
        "resources": np.round(s["resources"], 4).tolist(),
        "agents": agents,
        "objects": objs,
    }
