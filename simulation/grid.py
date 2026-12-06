"""Grid-based spatial indexing shared by observation and action resolution.

Neighbour queries never compare all agent pairs. Agents and objects are
scattered into occupancy grids (one entity per tile), so any local query is a
fixed-size window gather: O(A * V^2) rather than O(A^2).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from simulation import spec

from .config import WorldConfig
from .state import F32, I32, ORIENT_DELTA, WorldState

T = spec.TerrainType


def scatter_grid(cfg: WorldConfig, pos: jax.Array, active: jax.Array) -> jax.Array:
    """int32[H, W] holding the entity index at each occupied tile, else -1.

    Inactive entities are routed out of bounds and dropped. Callers guarantee
    one active entity per tile.
    """
    idx = jnp.arange(pos.shape[0], dtype=I32)
    r = jnp.where(active, pos[:, 0], cfg.height)
    c = jnp.where(active, pos[:, 1], cfg.width)
    grid = jnp.full((cfg.height, cfg.width), -1, I32)
    return grid.at[r, c].set(idx, mode="drop")


def agent_grid(cfg: WorldConfig, state: WorldState) -> jax.Array:
    return scatter_grid(cfg, state.agents.pos, state.agents.alive)


def objects_on_map(state: WorldState) -> jax.Array:
    o = state.objects
    return o.alive & (o.held_by < 0)


def object_grid(cfg: WorldConfig, state: WorldState) -> jax.Array:
    return scatter_grid(cfg, state.objects.pos, objects_on_map(state))


def object_floats(cfg: WorldConfig, material: jax.Array, geometry: jax.Array) -> jax.Array:
    density = jnp.asarray(cfg.materials.density, F32)[material]
    buoy = jnp.asarray(cfg.geometries.buoyancy, F32)[geometry]
    return density * buoy < 1.0


def lookup(grid: jax.Array, pos: jax.Array, fill) -> jax.Array:
    """Read ``grid`` at ``pos`` (..., 2); out-of-bounds positions return ``fill``."""
    h, w = grid.shape[:2]
    ok = (pos[..., 0] >= 0) & (pos[..., 0] < h) & (pos[..., 1] >= 0) & (pos[..., 1] < w)
    r = jnp.clip(pos[..., 0], 0, h - 1)
    c = jnp.clip(pos[..., 1], 0, w - 1)
    val = grid[r, c]
    ok = ok.reshape(ok.shape + (1,) * (val.ndim - ok.ndim))
    return jnp.where(ok, val, fill)


class Occupancy(NamedTuple):
    agents: jax.Array  # int32[H, W]
    objects: jax.Array  # int32[H, W]
    walkable: jax.Array  # bool[H, W] ignoring agents
    placeable_floating: jax.Array  # bool[H, W] object-free tile that accepts a floating object
    placeable_sinking: jax.Array  # bool[H, W] object-free tile that accepts a sinking object


def occupancy(cfg: WorldConfig, state: WorldState) -> Occupancy:
    ag = agent_grid(cfg, state)
    og = object_grid(cfg, state)
    terrain = state.terrain.terrain
    deep = terrain == T.DEEP_WATER
    has_obj = og >= 0
    o = state.objects
    floats_tile = object_floats(cfg, o.material[jnp.maximum(og, 0)], o.geometry[jnp.maximum(og, 0)])
    bridge = deep & has_obj & floats_tile
    walkable = (~deep & ~has_obj) | bridge
    free = ~has_obj & (ag < 0)
    return Occupancy(
        agents=ag,
        objects=og,
        walkable=walkable,
        placeable_floating=free,
        placeable_sinking=free & ~deep,
    )


# ---------------------------------------------------------------------------
# Egocentric windows.


def view_offsets(radius: int) -> np.ndarray:
    """int32[4, V, V, 2]: world (drow, dcol) of each view cell per orientation.

    View row 0 is the farthest-forward row; the last column is to the right.
    """
    v = 2 * radius + 1
    out = np.zeros((4, v, v, 2), np.int32)
    deltas = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])
    for o in range(4):
        fwd, right = deltas[o], deltas[(o + 1) % 4]
        for i in range(v):
            for j in range(v):
                f, r = radius - i, j - radius
                out[o, i, j] = f * fwd + r * right
    return out


def view_rel(radius: int) -> tuple[np.ndarray, np.ndarray]:
    """(forward, right) relative coordinates of each view cell, float32[V, V]."""
    v = 2 * radius + 1
    i, j = np.meshgrid(np.arange(v), np.arange(v), indexing="ij")
    return (radius - i).astype(np.float32), (j - radius).astype(np.float32)


def window_positions(cfg: WorldConfig, pos: jax.Array, orientation: jax.Array) -> jax.Array:
    """int32[A, V, V, 2] world coordinates of every view cell (may be OOB)."""
    offs = jnp.asarray(view_offsets(cfg.view_radius))
    return pos[:, None, None, :] + offs[orientation]


def gather_window(grid: jax.Array, wpos: jax.Array, fill) -> jax.Array:
    return lookup(grid, wpos, fill)


def neighbor_positions(pos: jax.Array, orientation: jax.Array) -> jax.Array:
    """int32[A, 5, 2]: tiles for Direction HERE, FORWARD, RIGHT, BACK, LEFT."""
    rel = jnp.arange(5)
    absolute = (orientation[:, None] + rel[None, :] - 1) % 4
    delta = ORIENT_DELTA[absolute]
    delta = delta.at[:, 0, :].set(0)
    return pos[:, None, :] + delta


def nearest_in_window(
    cfg: WorldConfig, ids: jax.Array, valid: jax.Array, k: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pick the ``k`` nearest valid cells in each agent's window.

    ids, valid: [A, V, V]. Ties are broken by a fixed cell order (forward
    first, then left to right), so selection is deterministic.

    Returns (selected ids int32[A, k] (-1 padded), cell index int32[A, k],
    present bool[A, k]).
    """
    a = ids.shape[0]
    v = cfg.view_size
    fwd, right = view_rel(cfg.view_radius)
    dist = np.maximum(np.abs(fwd), np.abs(right)).reshape(-1)
    order = np.arange(v * v)
    base = -(dist * (v * v) + order).astype(np.float32)  # unique, nearest first
    score = jnp.where(valid.reshape(a, -1), jnp.asarray(base)[None], -jnp.inf)
    top, cell = jax.lax.top_k(score, k)
    present = jnp.isfinite(top)
    sel = jnp.take_along_axis(ids.reshape(a, -1), cell, axis=1)
    return jnp.where(present, sel, -1), cell.astype(I32), present


def chebyshev_window(cfg: WorldConfig) -> np.ndarray:
    fwd, right = view_rel(cfg.view_radius)
    return np.maximum(np.abs(fwd), np.abs(right)).astype(np.int32)


def nearby_agent_slots(cfg: WorldConfig, state: WorldState, vis_radius: jax.Array):
    """Slots of the nearest visible agents (the ``target_id`` space for TRANSFER).

    Shared by ``observe`` and ``step`` so a target index always refers to the
    same agent the actor observed.
    """
    ag = agent_grid(cfg, state)
    wpos = window_positions(cfg, state.agents.pos, state.agents.orientation)
    ids = gather_window(ag, wpos, -1)
    cheb = jnp.asarray(chebyshev_window(cfg))
    self_slot = jnp.arange(cfg.max_agents)[:, None, None]
    valid = (ids >= 0) & (ids != self_slot) & (cheb[None] <= vis_radius)
    valid = valid & state.agents.alive[:, None, None]
    return nearest_in_window(cfg, ids, valid, cfg.max_nearby_agents)
