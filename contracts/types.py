"""Canonical PyTree containers for the GODSEED integration contracts.

All containers are ``typing.NamedTuple`` so they are native JAX PyTrees with no
extra dependency (they work unchanged with ``jax.vmap``, ``jax.jit``, Flax and
Orbax). Shapes below are written for a *single world*; batched execution adds
leading axes (``[W, ...]`` for worlds) on every leaf.

Symbols used in shapes:
    A  maximum agents per world (fixed capacity)
    O  maximum objects per world (fixed capacity)
    H, W  world height / width in tiles
    V  view size (default 11)
    C  ``spec.NUM_SPATIAL_CHANNELS``
    Ka, Ko, Ks  max nearby agents / objects / received signals
    E  event buffer capacity per tick
    P  pending intervention capacity
"""

from __future__ import annotations

from typing import Any, NamedTuple

Array = Any  # jax.Array or numpy.ndarray


class ActionMask(NamedTuple):
    """Conditional masks. ``True`` means *physically possible to attempt*.

    Masks are computed only from information the agent can observe; the
    simulation remains the authority and re-validates every action.

    action_type: bool[A, NUM_ACTION_TYPES]
    direction:   bool[A, NUM_ACTION_TYPES, NUM_DIRECTIONS]  (given action type)
    parameter:   bool[A, NUM_ACTION_TYPES, NUM_PARAMETERS]  (given action type)
    target:      bool[A, Ka]  valid TRANSFER recipients (adjacent agents)
    """

    action_type: Array
    direction: Array
    parameter: Array
    target: Array


class ReceivedSignals(NamedTuple):
    """Symbols emitted by nearby agents during the *previous* tick.

    symbols:  int32[A, Ks]  in [0, NUM_SYMBOLS) or NO_SYMBOL padding
    features: float32[A, Ks, NUM_SIGNAL_FEATURES]  sender relative position
    """

    symbols: Array
    features: Array


class Observation(NamedTuple):
    """Local, egocentric observation for every agent slot.

    Rows for dead slots are all-zero (masks False, symbols NO_SYMBOL).

    spatial_grid:     float32[A, V, V, C]
    biological_state: float32[A, NUM_BIO_FEATURES]
    inventory:        float32[A, NUM_ITEM_KINDS]  carried bulk units / capacity
    nearby_agents:    float32[A, Ka, NUM_AGENT_FEATURES]
    nearby_objects:   float32[A, Ko, NUM_OBJECT_FEATURES]
    received_signals: ReceivedSignals
    action_mask:      ActionMask
    """

    spatial_grid: Array
    biological_state: Array
    inventory: Array
    nearby_agents: Array
    nearby_objects: Array
    received_signals: ReceivedSignals
    action_mask: ActionMask


class AgentAction(NamedTuple):
    """One action per agent slot. Actions for dead slots are ignored.

    action_type:    int32[A]  ``ActionType``
    target_id:      int32[A]  local index into nearby_agents or INVALID_ID
    direction:      int32[A]  ``Direction`` (relative)
    parameter:      int32[A]  in [0, NUM_PARAMETERS)
    emitted_symbol: int32[A]  in [0, NUM_SYMBOLS) or NO_SYMBOL
    """

    action_type: Array
    target_id: Array
    direction: Array
    parameter: Array
    emitted_symbol: Array


class Transition(NamedTuple):
    """Per-slot information needed for rewards and trajectory bookkeeping.

    ``*_before`` refers to the state the observation was computed from; ``*_after``
    to the returned state.

    * ``died``: the agent occupying the slot before the step died during it.
      Its trajectory terminates (no bootstrapping).
    * ``born``: a *new* agent now occupies the slot. Its trajectory starts
      fresh; recurrent memory must be reset (never copied from the parent).
    * A slot freed by a death is never refilled in the same tick, so
      ``died & born`` is always False. Reuse is visible through
      ``agent_id_before != agent_id_after``.
    * ``terminated``: the world ended (extinction). ``truncated``: the world hit
      ``max_ticks``; surviving agents should bootstrap.

    agent_id_before, agent_id_after: int32[A]   (INVALID_ID if empty)
    alive_before, alive_after:       bool[A]
    died, born:                      bool[A]
    death_cause:                     int32[A]   ``DeathCause``
    energy_before, energy_after:     float32[A]
    hydration_before, hydration_after: float32[A]
    health_before, health_after:     float32[A]
    action_success:                  bool[A]
    terminated, truncated:           bool[]
    """

    agent_id_before: Array
    agent_id_after: Array
    alive_before: Array
    alive_after: Array
    died: Array
    born: Array
    death_cause: Array
    energy_before: Array
    energy_after: Array
    hydration_before: Array
    hydration_after: Array
    health_before: Array
    health_after: Array
    action_success: Array
    terminated: Array
    truncated: Array


class SimulationEvent(NamedTuple):
    """Fixed-capacity event buffer for one tick (compiled representation).

    Use ``simulation.events.events_to_records`` (host side) to convert valid
    rows to JSON-compatible dictionaries.

    valid:          bool[E]
    schema_version: int32[]
    world_id:       int32[]
    tick:           int32[]
    event_type:     int32[E]  ``EventType``
    agent_id:       int32[E]  persistent id or INVALID_ID
    target_id:      int32[E]  persistent agent id / object slot or INVALID_ID
    location:       int32[E, 2]  (row, col) or INVALID_ID
    payload:        float32[E, EVENT_PAYLOAD_SIZE]
    """

    valid: Array
    schema_version: Array
    world_id: Array
    tick: Array
    event_type: Array
    agent_id: Array
    target_id: Array
    location: Array
    payload: Array


class BirthEvent(NamedTuple):
    """Births this tick (fixed capacity A, padded with INVALID_ID).

    The learning engine uses these rows to run ``inherit`` and assign the
    offspring's genome / policy. The physical simulation initialises the
    offspring body with the parent's *physical traits* until the learning engine
    overrides them (see ``simulation.env.apply_inheritance``). Recurrent
    memory is never copied.

    valid:            bool[A]
    parent_id:        int32[A]
    offspring_id:     int32[A]
    parent_genome_id: int32[A]
    offspring_slot:   int32[A]
    """

    valid: Array
    parent_id: Array
    offspring_id: Array
    parent_genome_id: Array
    offspring_slot: Array


class WorldSnapshot(NamedTuple):
    """Render/analytics view of one world. Contains privileged global state:
    it must NEVER be fed to decentralised policies.

    terrain:            int32[H, W]  ``TerrainType``
    resources:          float32[H, W, R]  see ``simulation.snapshot.RESOURCE_LAYERS``
    agent_ids:          int32[A]  INVALID_ID for empty slots
    agent_positions:    int32[A, 2]
    agent_visual_states: float32[A, S]  see ``simulation.snapshot.AGENT_VISUAL_FIELDS``
    object_states:      float32[O, F]  see ``simulation.snapshot.OBJECT_STATE_FIELDS``
    population:         int32[]
    """

    schema_version: Array
    world_id: Array
    tick: Array
    terrain: Array
    resources: Array
    agent_ids: Array
    agent_positions: Array
    agent_visual_states: Array
    object_states: Array
    population: Array


class WorldIntervention(NamedTuple):
    """A scheduled environment change. Region is inclusive-exclusive
    ``(row0, col0, row1, col1)``.

    world_id:          int32[]
    scheduled_tick:    int32[]  applied at the start of this tick
    intervention_type: int32[]  ``InterventionType``
    region:            int32[4]
    parameters:        float32[NUM_INTERVENTION_PARAMS]
    """

    world_id: Array
    scheduled_tick: Array
    intervention_type: Array
    region: Array
    parameters: Array
