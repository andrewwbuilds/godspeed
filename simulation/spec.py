"""Constants and enumerations of the world simulation interface.

These are the engine's native codes. The shared cross-team contract lives in
``contracts/`` and is owned jointly. Adapters in ``simulation/`` translate
between the two, so the physics never depends on the contract's encoding.

Conventions
-----------
* All integer arrays are ``int32`` and all real-valued arrays are ``float32``
  unless stated otherwise.
* ``INVALID_ID`` (-1) marks an absent agent, object or target, and padding rows.
* Agent identity: ``agent_id`` is a persistent, never-reused integer. An array
  *slot* is only a storage location; slots are reused after deaths. Consumers
  must never assume ``slot == identity``.
* Symbols carry no predefined meaning. ``NO_SYMBOL`` is the sentinel for
  "no message" and is deliberately outside ``[0, NUM_SYMBOLS)`` so it can be
  used directly as an embedding index (embedding table size ``NUM_SYMBOLS + 1``).
"""

from __future__ import annotations

from enum import IntEnum

SCHEMA_VERSION = 1

INVALID_ID = -1

# Communication ---------------------------------------------------------------
NUM_SYMBOLS = 16
NO_SYMBOL = NUM_SYMBOLS  # sentinel: "nothing emitted / nothing received"

# Discrete action parameter range. Semantics depend on the action type and are
# documented in ``ActionType``.
NUM_PARAMETERS = 8


class ActionType(IntEnum):
    """Primitive physical actions. Higher-level behaviours must be composed.

    ``direction`` is always *relative to the agent's orientation* (see
    ``Direction``). ``target_id`` is a *local index* into the agent's own
    ``Observation.nearby_agents`` rows (never a global id), which makes remote
    manipulation and identity leakage impossible by construction.

    =============  ==============================================================
    NO_OP          Do nothing (base metabolism only).
    MOVE           Step one tile in ``direction`` (HERE is invalid).
    TURN           Rotate: RIGHT (+90), BACK (180), LEFT (-90).
    REST           Reduced metabolism, increased health recovery.
    CONSUME        ``parameter``: 0 eat carried food, 1 drink carried water,
                   2 graze vegetation/ground food on the tile in ``direction``,
                   3 drink from a water tile in ``direction``.
    PICK_UP        Object on tile in ``direction`` -> held (if movable).
                   If no object: take one unit of bulk item kind ``parameter``
                   from the ground, or harvest it from the terrain source.
    DROP           ``parameter`` < NUM_ITEM_KINDS: drop one unit of that bulk
                   kind on the tile in ``direction``.
                   ``parameter == PARAM_HELD_OBJECT``: place the held object.
    TRANSFER       Give one unit of kind ``parameter`` (or the held object when
                   ``parameter == PARAM_HELD_OBJECT``) to adjacent agent
                   ``target_id``.
    PUSH           Apply force to the object (and its attached group) on the
                   tile in ``direction``, along ``direction``.
    ATTACH         Join the object on the tile in ``direction`` to its neighbour
                   object in relative direction ``parameter`` (1..4).
    DETACH         Break that joint (same addressing as ATTACH).
    MODIFY         Object on tile in ``direction``: ``parameter`` < NUM_GEOMETRIES
                   reshapes it to that geometry; ``parameter == PARAM_DISASSEMBLE``
                   breaks it back into bulk material. Empty tile: form a new
                   object from carried material ``parameter`` (a MaterialId).
    REPRODUCE      Attempt asexual reproduction (physical eligibility enforced).
    WRITE          Store mark value ``parameter`` + 1 on the tile in ``direction``.
    READ           Read the mark on the tile in ``direction``; result appears in
                   the next observation's biological state.
    =============  ==============================================================
    """

    NO_OP = 0
    MOVE = 1
    TURN = 2
    REST = 3
    CONSUME = 4
    PICK_UP = 5
    DROP = 6
    TRANSFER = 7
    PUSH = 8
    ATTACH = 9
    DETACH = 10
    MODIFY = 11
    REPRODUCE = 12
    WRITE = 13
    READ = 14


NUM_ACTION_TYPES = len(ActionType)


class Direction(IntEnum):
    """Direction relative to the acting agent's current orientation."""

    HERE = 0
    FORWARD = 1
    RIGHT = 2
    BACK = 3
    LEFT = 4


NUM_DIRECTIONS = len(Direction)


class Orientation(IntEnum):
    """Absolute heading in world coordinates (row index grows to the SOUTH)."""

    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3


class ItemKind(IntEnum):
    """Bulk (divisible) inventory / ground item kinds."""

    FOOD = 0
    WATER = 1
    WOOD = 2
    STONE = 3
    ORE = 4


NUM_ITEM_KINDS = len(ItemKind)

# Special parameter codes.
PARAM_HELD_OBJECT = NUM_PARAMETERS - 1  # 7
PARAM_DISASSEMBLE = NUM_PARAMETERS - 1  # 7 (MODIFY only)


class MaterialId(IntEnum):
    """Object materials. Physical properties live in the simulation config."""

    NONE = 0
    WOOD = 1
    STONE = 2
    ORE = 3


NUM_MATERIALS = len(MaterialId)


class Geometry(IntEnum):
    """Coarse object shapes. Function arises from physics, not from labels."""

    BLOCK = 0
    ROD = 1
    PLATE = 2
    WEDGE = 3


NUM_GEOMETRIES = len(Geometry)


class TerrainType(IntEnum):
    DEEP_WATER = 0
    SHALLOW_WATER = 1
    SAND = 2
    GRASSLAND = 3
    FOREST = 4
    MOUNTAIN = 5
    SNOW = 6


NUM_TERRAIN_TYPES = len(TerrainType)


class EventType(IntEnum):
    NONE = 0
    BIRTH = 1
    DEATH = 2
    MOVE = 3
    CONSUME = 4
    PICK_UP = 5
    DROP = 6
    TRANSFER = 7
    PUSH = 8
    ATTACH = 9
    DETACH = 10
    MODIFY = 11
    WRITE = 12
    READ = 13
    SIGNAL = 14
    HAZARD = 15
    INTERVENTION = 16
    OBJECT_DESTROYED = 17


class DeathCause(IntEnum):
    NONE = 0
    STARVATION = 1  # health exhausted while energy was depleted
    DEHYDRATION = 2
    EXPOSURE = 3  # thermal stress or hazards
    SENESCENCE = 4  # reached lifespan
    OTHER = 5


class InterventionType(IntEnum):
    """Environment-level controls available to the player / experimenter."""

    NONE = 0
    SCALE_VEGETATION = 1  # parameters[0] = multiplicative factor
    TEMPERATURE_OFFSET = 2  # parameters[0] = additive degrees (persistent)
    SPAWN_HAZARD = 3  # parameters[0] = intensity, parameters[1] = duration
    SET_TERRAIN = 4  # parameters[0] = TerrainType code
    SCALE_FERTILITY = 5  # parameters[0] = multiplicative factor (persistent)


NUM_INTERVENTION_PARAMS = 4

# ---------------------------------------------------------------------------
# Default observation geometry. The simulation config may override these; the
# exact values in use are reported by ``simulation.env.observation_spec``.
VIEW_RADIUS = 5
VIEW_SIZE = 2 * VIEW_RADIUS + 1  # 11
MAX_NEARBY_AGENTS = 8
MAX_NEARBY_OBJECTS = 8
MAX_RECEIVED_SIGNALS = 4


class SpatialChannel(IntEnum):
    """Channel layout of ``Observation.spatial_grid`` (VIEW, VIEW, C).

    The grid is egocentric and rotated so that the agent's FORWARD is row 0
    (up) and RIGHT is the last column. The agent is at the centre cell.
    Every channel is zero where ``VISIBLE`` is zero.
    """

    VISIBLE = 0  # 1 inside the map and within current light radius
    TERRAIN_DEEP_WATER = 1
    TERRAIN_SHALLOW_WATER = 2
    TERRAIN_SAND = 3
    TERRAIN_GRASSLAND = 4
    TERRAIN_FOREST = 5
    TERRAIN_MOUNTAIN = 6
    TERRAIN_SNOW = 7
    ELEVATION_REL = 8  # elevation minus own elevation
    VEGETATION = 9  # normalised standing vegetation
    WOOD_STOCK = 10  # normalised harvestable wood
    MINERAL = 11  # normalised visible stone+ore deposit
    GROUND_FOOD = 12
    GROUND_MATERIAL = 13  # loose wood + stone + ore on the ground
    OBJECT_PRESENT = 14
    OBJECT_WOOD = 15
    OBJECT_STONE = 16
    OBJECT_ORE = 17
    OBJECT_ATTACHED = 18
    AGENT_PRESENT = 19  # another agent (self excluded)
    TEMPERATURE = 20  # felt ambient temperature, normalised
    HAZARD = 21  # active hazard intensity on the tile
    MARK_PRESENT = 22  # a tile carries a written mark (value needs READ)


NUM_SPATIAL_CHANNELS = len(SpatialChannel)


class BioFeature(IntEnum):
    """Layout of ``Observation.biological_state``. Only the agent's own body."""

    ENERGY = 0
    HYDRATION = 1
    HEALTH = 2
    AGE = 3  # age / lifespan
    BODY_TEMPERATURE = 4  # normalised deviation from comfort
    LIGHT = 5  # ambient light level in [0, 1]
    HELD_OBJECT = 6  # 1 if holding an object
    CARRY_LOAD = 7  # carried mass / capacity
    LAST_ACTION_OK = 8  # 1 if the previous action succeeded physically
    READ_PRESENT = 9  # 1 if the last READ found a mark
    READ_VALUE = 10  # (mark value) / NUM_PARAMETERS, 0 when absent
    REPRODUCTION_READY = 11  # physiologically eligible (energy, age, cooldown)


NUM_BIO_FEATURES = len(BioFeature)


class AgentFeature(IntEnum):
    """Row layout of ``Observation.nearby_agents`` (MAX_NEARBY_AGENTS, F)."""

    PRESENT = 0
    REL_FORWARD = 1  # tiles ahead (negative = behind) / VIEW_RADIUS
    REL_RIGHT = 2  # tiles to the right / VIEW_RADIUS
    DISTANCE = 3  # Chebyshev distance / VIEW_RADIUS
    REL_ORIENT_SIN = 4
    REL_ORIENT_COS = 5
    BODY_MASS = 6  # visible body size
    HOLDING = 7  # visibly holding an object
    ADJACENT = 8  # within interaction range (Chebyshev 1)


NUM_AGENT_FEATURES = len(AgentFeature)


class ObjectFeature(IntEnum):
    """Row layout of ``Observation.nearby_objects`` (MAX_NEARBY_OBJECTS, F)."""

    PRESENT = 0
    REL_FORWARD = 1
    REL_RIGHT = 2
    DISTANCE = 3
    MATERIAL_WOOD = 4
    MATERIAL_STONE = 5
    MATERIAL_ORE = 6
    GEOMETRY_BLOCK = 7
    GEOMETRY_ROD = 8
    GEOMETRY_PLATE = 9
    GEOMETRY_WEDGE = 10
    MASS = 11
    DURABILITY = 12  # fraction of maximum
    ATTACHED = 13  # has at least one joint
    ADJACENT = 14


NUM_OBJECT_FEATURES = len(ObjectFeature)


class SignalFeature(IntEnum):
    """Float row layout of ``Observation.received_signals`` metadata."""

    PRESENT = 0
    REL_FORWARD = 1
    REL_RIGHT = 2
    DISTANCE = 3


NUM_SIGNAL_FEATURES = len(SignalFeature)

# Event payload width (floats). Meaning per EventType is documented in
# docs/simulation/events.md.
EVENT_PAYLOAD_SIZE = 4
