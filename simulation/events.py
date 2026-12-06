"""Fixed-capacity event buffers and host-side conversion.

Inside compiled code, events are fixed-shape arrays (``SimulationEvent``) with a
``valid`` mask. Layout per tick (A = max_agents, P = pending interventions,
Z = hazard slots):

    rows [0, A)          action events (one per agent at most)
    rows [A, 2A)         DEATH
    rows [2A, 3A)        BIRTH
    rows [3A, 4A)        SIGNAL
    rows [4A, 4A+P)      INTERVENTION fired at the start of the next tick
    rows [4A+P, 4A+P+Z)  HAZARD started at the start of the next tick

Payload conventions (float32[4]):
    action events  [parameter, amount, direction, tool_broke]
    DEATH          [cause, age, energy, hydration]
    BIRTH          [parent_genome_id, offspring_slot, generation, parent_slot]
    SIGNAL         [symbol, 0, 0, 0]
    INTERVENTION   [intervention_type, parameters[0], parameters[1], applied_tick]
    HAZARD         [intensity, radius, duration, applied_tick]

``events_to_records`` turns valid rows into JSON-compatible dicts outside the
hot path.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from simulation import spec
from simulation.types import SimulationEvent

from .config import WorldConfig
from .state import F32, I32

AT = spec.ActionType
ET = spec.EventType

# ActionType -> EventType for successful actions (0 = no event).
ACTION_EVENT = np.zeros(spec.NUM_ACTION_TYPES, np.int32)
for _a, _e in [
    (AT.MOVE, ET.MOVE), (AT.CONSUME, ET.CONSUME), (AT.PICK_UP, ET.PICK_UP),
    (AT.DROP, ET.DROP), (AT.TRANSFER, ET.TRANSFER), (AT.PUSH, ET.PUSH),
    (AT.ATTACH, ET.ATTACH), (AT.DETACH, ET.DETACH), (AT.MODIFY, ET.MODIFY),
    (AT.WRITE, ET.WRITE), (AT.READ, ET.READ),
]:
    ACTION_EVENT[_a] = _e


def event_capacity(cfg: WorldConfig) -> int:
    return 4 * cfg.max_agents + cfg.max_pending_interventions + cfg.max_hazards


def build_events(
    cfg: WorldConfig, *, world_id, tick, action_rows: dict, death_rows: dict,
    birth_rows: dict, signal_rows: dict, intervention_rows: dict, hazard_rows: dict,
) -> SimulationEvent:
    blocks = [action_rows, death_rows, birth_rows, signal_rows, intervention_rows, hazard_rows]

    def cat(key, dtype):
        return jnp.concatenate([jnp.asarray(b[key], dtype) for b in blocks], axis=0)

    return SimulationEvent(
        valid=cat("valid", bool),
        schema_version=jnp.asarray(spec.SCHEMA_VERSION, I32),
        world_id=jnp.asarray(world_id, I32),
        tick=jnp.asarray(tick, I32),
        event_type=cat("event_type", I32),
        agent_id=cat("agent_id", I32),
        target_id=cat("target_id", I32),
        location=cat("location", I32),
        payload=cat("payload", F32),
    )


def rows(n: int, valid, event_type, agent_id=None, target_id=None, location=None, payload=None):
    inv = spec.INVALID_ID
    return dict(
        valid=valid,
        event_type=jnp.broadcast_to(jnp.asarray(event_type, I32), (n,)),
        agent_id=jnp.full((n,), inv, I32) if agent_id is None else agent_id,
        target_id=jnp.full((n,), inv, I32) if target_id is None else target_id,
        location=jnp.full((n, 2), inv, I32) if location is None else location,
        payload=jnp.zeros((n, spec.EVENT_PAYLOAD_SIZE), F32) if payload is None else payload,
    )


def events_to_records(events: SimulationEvent) -> list[dict[str, Any]]:
    """Host-side: convert one tick's buffer into a list of JSON-compatible dicts.

    Accepts single-world events. For batched events, index the world first,
    e.g. ``jax.tree.map(lambda x: x[w], events)``.
    """
    ev = {k: np.asarray(v) for k, v in events._asdict().items()}
    out = []
    for i in np.nonzero(ev["valid"])[0]:
        out.append(
            {
                "schema_version": int(ev["schema_version"]),
                "world_id": int(ev["world_id"]),
                "tick": int(ev["tick"]),
                "event_type": ET(int(ev["event_type"][i])).name,
                "agent_id": int(ev["agent_id"][i]),
                "target_id": int(ev["target_id"][i]),
                "location": [int(x) for x in ev["location"][i]],
                "payload": [float(x) for x in ev["payload"][i]],
            }
        )
    return out
