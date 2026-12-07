"""Mock multi-agent gridworld for learning development. NOT a production simulation.

Pure JAX, functional: ``reset(key)`` and ``step(state, action, key)`` act on one world with
``A = cfg.num_slots`` agent slots; ``jax.vmap`` over keys/states gives ``[W, A]`` batches
(``reset_batch`` / ``step_batch`` / ``step_autoreset_batch`` do this for you). Everything is
jit-compatible and there are no Python loops over agents.

Physics is deliberately primitive: energy decays every tick, eating food restores energy,
an agent dies when its energy reaches zero. The env emits no reward; it returns the contract
``StepInfo`` primitives and rewards are computed by learning-side code. See mocks/README.md
for every observation channel, feature slot and action semantic.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from contracts.config import DIRECTION_DELTAS, DIRECTION_NONE, SILENT, ActionType
from contracts.types import ActionMask, AgentAction, Observation, StepInfo
from contracts.validation import action_is_valid
from mocks.config import MockEnvConfig

_DELTAS = jnp.array(DIRECTION_DELTAS, jnp.int32)

CH_WALL, CH_OOB, CH_FOOD, CH_AGENTS, CH_SIGNALERS, CH_SELF, CH_CUE, CH_SITE = range(8)
BIO_ENERGY, BIO_HYDRATION, BIO_HEALTH, BIO_AGE, BIO_ENERGY_DELTA, BIO_CAN_MOVE = range(6)
INV_FOOD = 0
FOOD_NORM = 4.0
AGENT_NORM = 4.0
_BIG = 1e9


@struct.dataclass
class EnvState:
    tick: jax.Array  # i32 []
    walls: jax.Array  # bool [H, W]
    food: jax.Array  # i32 [H, W]
    pos: jax.Array  # i32 [A, 2] (row, col)
    alive: jax.Array  # bool [A]
    energy: jax.Array  # f32 [A]
    agent_id: jax.Array  # i32 [A], -1 empty
    age: jax.Array  # i32 [A]
    inventory: jax.Array  # i32 [A] food units carried
    pending: jax.Array  # f32 [A, D] delayed energy, index 0 arrives next tick
    last_symbol: jax.Array  # i32 [A] symbol emitted at the previous tick (SILENT if none)
    last_energy_delta: jax.Array  # f32 [A]
    food_visible: jax.Array  # bool [A] whether food is visible to the agent in the current obs
    seer: jax.Array  # bool [A] information-sharing speaker role (privileged)
    patch_center: jax.Array  # i32 [2] information-sharing food patch centre (privileged)
    cue_site: jax.Array  # i32 [] cue-memory: index of the real food site (privileged)
    cue_site2: jax.Array  # i32 [] cue-memory: second site after a mid-episode cue switch
    parent_id: jax.Array  # i32 [A] agent_id of the occupant's parent, -1 if none
    next_agent_id: jax.Array  # i32 []
    obs_agent_slots: jax.Array  # i32 [A, Ka] slot of nearby_agents[k] in current obs, -1
    action_mask: ActionMask  # [A, ...] mask returned with the current obs


@dataclasses.dataclass(frozen=True)
class MockGridWorld:
    cfg: MockEnvConfig = MockEnvConfig()

    # ------------------------------------------------------------------ public API
    def reset(self, key: jax.Array) -> tuple[EnvState, Observation, StepInfo]:
        cfg = self.cfg
        A, H, W = cfg.num_slots, cfg.height, cfg.width
        k_wall, k_pos, k_patch, k_vis = jax.random.split(key, 4)

        seer = self._seer_slots()
        centre = jnp.array([H // 2, W // 2], jnp.int32)
        walls = jnp.zeros((H, W), bool)
        if cfg.wall_density > 0:
            walls = jax.random.uniform(k_wall, (H, W)) < cfg.wall_density
        if cfg.info_roles:
            walls = walls.at[centre[0], centre[1]].set(False)

        free = (~walls).reshape(-1).astype(jnp.float32)
        if cfg.info_roles:
            free = free.at[centre[0] * W + centre[1]].set(0.0)
        n_pick = A + cfg.initial_food
        cells = jax.random.choice(k_pos, H * W, (n_pick,), replace=False, p=free / free.sum())
        pos = jnp.stack([cells[:A] // W, cells[:A] % W], axis=-1).astype(jnp.int32)
        if not cfg.speaker_can_move:
            pos = jnp.where(seer[:, None], centre[None, :], pos)
        food = jnp.zeros(H * W, jnp.int32).at[cells[A:]].add(1).reshape(H, W)
        food = jnp.minimum(food, 1)
        patch_center = jnp.zeros(2, jnp.int32)
        if cfg.info_roles:
            patch_center = self._sample_patch_center(k_patch)
            food = self._patch_food(patch_center, walls)
        cue_site = jnp.int32(0)
        cue_site2 = jnp.int32(0)
        if cfg.cue_memory:
            n_sites = cfg.cue_num_sites
            cue_site = jax.random.randint(k_patch, (), 0, n_sites).astype(jnp.int32)
            # the second cue always names a different site, so a policy that remembers only the
            # first one is strictly wrong after the switch
            k_sw = jax.random.fold_in(k_patch, 1)
            cue_site2 = (cue_site + 1 + jax.random.randint(k_sw, (), 0, n_sites - 1)).astype(
                jnp.int32
            ) % n_sites
            sites = self._cue_sites()
            food = jnp.zeros((H, W), jnp.int32).at[sites[cue_site, 0], sites[cue_site, 1]].set(1)
            pos = jnp.broadcast_to(jnp.array([H - 1, W // 2], jnp.int32), (A, 2))

        alive = jnp.arange(A) < cfg.initial_agents
        if cfg.initial_energy_schedule is not None:
            energy0 = jnp.array(cfg.initial_energy_schedule, jnp.float32)
        else:
            energy0 = jnp.full((A,), cfg.initial_energy, jnp.float32)
        energy = jnp.where(alive, energy0, 0.0)
        agent_id = jnp.where(alive, jnp.arange(A, dtype=jnp.int32), -1)

        state = EnvState(
            tick=jnp.int32(0),
            walls=walls,
            food=food,
            pos=pos,
            alive=alive,
            energy=energy,
            agent_id=agent_id,
            age=jnp.zeros(A, jnp.int32),
            inventory=jnp.zeros(A, jnp.int32),
            pending=jnp.zeros((A, cfg.pending_len), jnp.float32),
            last_symbol=jnp.full(A, SILENT, jnp.int32),
            last_energy_delta=jnp.zeros(A, jnp.float32),
            food_visible=self._sample_visibility(k_vis, seer),
            seer=seer,
            patch_center=patch_center,
            cue_site=cue_site,
            cue_site2=cue_site2,
            parent_id=jnp.full(A, -1, jnp.int32),
            next_agent_id=jnp.int32(cfg.initial_agents),
            obs_agent_slots=jnp.full((A, cfg.contract.max_nearby_agents), -1, jnp.int32),
            action_mask=_dummy_mask(cfg),
        )
        obs, slots, mask = self._observe(state)
        state = state.replace(obs_agent_slots=slots, action_mask=mask)
        info = StepInfo(
            alive=alive,
            agent_id=agent_id,
            born=alive,
            energy=energy,
            age=state.age,
            terminated=jnp.zeros(A, bool),
            truncated=jnp.zeros(A, bool),
            energy_delta=jnp.zeros(A, jnp.float32),
            food_consumed=jnp.zeros(A, jnp.float32),
        )
        return state, obs, info

    def step(
        self, state: EnvState, action: AgentAction, key: jax.Array
    ) -> tuple[EnvState, Observation, StepInfo]:
        """One tick. No auto-reset: after truncation call ``reset`` (or use ``step_autoreset``)."""
        cfg = self.cfg
        c = cfg.contract
        A, H, W = cfg.num_slots, cfg.height, cfg.width
        k_prio, k_birth, k_spawn, k_vis = jax.random.split(key, 4)

        alive0 = state.alive
        ok = action_is_valid(action, state.action_mask) & alive0
        at = jnp.where(ok, action.action_type, ActionType.NOOP)
        direction = jnp.where(ok, action.direction, DIRECTION_NONE)
        param = jnp.where(ok, action.parameter, 0)
        target = jnp.where(ok, action.target_id, c.no_target)
        emitted = jnp.where(ok, action.emitted_symbol, SILENT)

        # movement
        is_move = at == ActionType.MOVE
        new = state.pos + _DELTAS[direction]
        in_b = (new[:, 0] >= 0) & (new[:, 0] < H) & (new[:, 1] >= 0) & (new[:, 1] < W)
        newc = jnp.clip(new, 0, jnp.array([H - 1, W - 1]))
        can = in_b & ~state.walls[newc[:, 0], newc[:, 1]] & is_move
        pos1 = jnp.where(can[:, None], newc, state.pos)

        # food taken from own cell (contested: random priority among takers on the same cell)
        cell = state.pos[:, 0] * W + state.pos[:, 1]
        food_flat = state.food.reshape(-1)
        food_here = food_flat[cell]
        inv = state.inventory
        cap = cfg.inventory_capacity
        wants_cell = ((at == ActionType.CONSUME) & (food_here > 0)) | (
            (at == ActionType.PICKUP) & (inv < cap)
        )
        prio = jax.random.permutation(k_prio, A)
        same = cell[:, None] == cell[None, :]
        rank = jnp.sum(same & wants_cell[None, :] & (prio[None, :] < prio[:, None]), axis=1)
        if cfg.info_roles and not cfg.patch_rival:
            got = wants_cell & (at == ActionType.CONSUME)
            taken = jnp.zeros(H * W, jnp.int32)
        else:
            got = wants_cell & (rank < food_here)
            taken = jax.ops.segment_sum(got.astype(jnp.int32), cell, H * W)
        ate_cell = got & (at == ActionType.CONSUME)
        picked = got & (at == ActionType.PICKUP)
        ate_inv = (at == ActionType.CONSUME) & (food_here == 0) & (inv > 0)
        eaten = (ate_cell | ate_inv).astype(jnp.float32)

        # drop / give (amount = parameter + 1, capped by inventory)
        amount = jnp.minimum(param + 1, inv)
        dropping = at == ActionType.DROP
        dropped = jnp.where(dropping, amount, 0)
        tgt_slot = jnp.where(
            target < c.max_nearby_agents,
            jnp.take_along_axis(
                state.obs_agent_slots, jnp.clip(target, 0, c.max_nearby_agents - 1)[:, None], 1
            )[:, 0],
            -1,
        )
        has_tgt = tgt_slot >= 0
        giving = (at == ActionType.GIVE) & has_tgt
        given = jnp.where(giving, amount, 0)
        received = jax.ops.segment_sum(given, jnp.where(giving, tgt_slot, A), A + 1)[:A]
        inv1 = inv + picked - ate_inv - dropped - given + received
        inv1 = jnp.clip(inv1, 0, cap)
        drop_cells = jax.ops.segment_sum(dropped, cell, H * W)
        food1 = (food_flat - taken + drop_cells).reshape(H, W)
        if cfg.cue_memory:
            sites = self._cue_sites()
            now = self._cue_now(state)
            on_site = (state.pos[:, :1] == sites[None, :, 0]) & (
                state.pos[:, 1:] == sites[None, :, 1]
            )
            wrong_site = on_site & (jnp.arange(sites.shape[0])[None, :] != now)
            on_decoy = wrong_site.any(-1)
            hit_decoy = jnp.any((at == ActionType.CONSUME) & on_decoy)
            food1 = jnp.where(hit_decoy, 0, food1)

        if cfg.cue_memory and cfg.cue_switch_tick > 0:
            # the food moves to the freshly cued site on the tick the second cue appears
            sites = self._cue_sites()
            before = sites[state.cue_site]
            after = sites[state.cue_site2]
            switched = food1.at[before[0], before[1]].set(0).at[after[0], after[1]].set(1)
            food1 = jnp.where(state.tick + 1 == cfg.cue_switch_tick, switched, food1)

        # attack
        attacking = (at == ActionType.ATTACK) & has_tgt
        damage = jax.ops.segment_sum(
            jnp.where(attacking, cfg.attack_damage, 0.0), jnp.where(attacking, tgt_slot, A), A + 1
        )[:A]

        # energy
        gain = eaten * cfg.food_energy
        if cfg.patch_feed:
            # Information-sharing patch as a feeding station: a living agent standing on a
            # patch cell gains food_energy per tick without an action. The patch itself never
            # depletes in the non-rival task, so this is a location benefit, not a resource race.
            fed = (food_here > 0) & alive0
            gain = gain + fed.astype(jnp.float32) * cfg.food_energy
            eaten = eaten + fed.astype(jnp.float32)
        if cfg.food_delay > 0:
            arrive = state.pending[:, 0]
            pending = jnp.concatenate(
                [state.pending[:, 1:], jnp.zeros((A, 1), jnp.float32)], axis=1
            )
            pending = pending.at[:, cfg.food_delay - 1].add(gain)
            gain = arrive
        else:
            pending = state.pending
        on_decoy = jnp.zeros(A, bool)
        if cfg.cue_memory and cfg.cue_wrong_site_penalty > 0.0:
            sites = self._cue_sites()
            now = self._cue_now(state)
            on_site = (state.pos[:, :1] == sites[None, :, 0]) & (
                state.pos[:, 1:] == sites[None, :, 1]
            )
            on_decoy = (on_site & (jnp.arange(sites.shape[0])[None, :] != now)).any(-1)
        cost = (
            cfg.energy_decay
            + cfg.move_cost * can
            + cfg.comm_cost * (emitted != SILENT)
            + cfg.attack_cost * attacking
            + cfg.cue_wrong_site_penalty * on_decoy
            + damage
        )
        e1 = jnp.minimum(state.energy + gain - cost, cfg.max_energy)
        dies = alive0 & (e1 <= 0.0)
        e1 = jnp.where(alive0, jnp.maximum(e1, 0.0), 0.0)
        alive1 = alive0 & ~dies

        tick1 = state.tick + 1
        truncated = alive1 & (tick1 >= cfg.max_steps)

        # births: into slots empty at the start of the tick (or also freed this tick when
        # rebirth_same_tick); reproduction first, then the periodic spontaneous birth
        free = ~alive1 if cfg.rebirth_same_tick else ~alive0
        born = jnp.zeros(A, bool)
        parent_of = jnp.full(A, -1, jnp.int32)
        if cfg.reproduction:
            rep_ = alive1 & (e1 >= cfg.reproduce_threshold)
            rr = jnp.cumsum(rep_) - 1
            fr = jnp.cumsum(free) - 1
            match = rep_[:, None] & free[None, :] & (rr[:, None] == fr[None, :])
            born = match.any(0)
            parent_of = jnp.where(born, jnp.argmax(match, axis=0), -1).astype(jnp.int32)
            e1 = e1 - cfg.reproduce_cost * match.any(1)
            free = free & ~born
        if cfg.birth_interval > 0:
            birth_now = (tick1 % cfg.birth_interval) == 0
            first = jnp.argmax(free)
            born = born | ((jnp.arange(A) == first) & free[first] & birth_now)
        energy_delta = jnp.where(alive0, e1 - state.energy, 0.0)

        free_cells = (~state.walls).reshape(-1)
        bcell = jax.random.categorical(k_birth, jnp.where(free_cells, 0.0, -jnp.inf))
        bpos = jnp.broadcast_to(jnp.array([bcell // W, bcell % W], jnp.int32), (A, 2))
        if not cfg.speaker_can_move:
            bpos = jnp.where(state.seer[:, None], jnp.array([H // 2, W // 2]), bpos)
        if cfg.cue_memory:
            bpos = jnp.broadcast_to(jnp.array([H - 1, W // 2], jnp.int32), (A, 2))
        bpos = jnp.where((parent_of >= 0)[:, None], pos1[jnp.maximum(parent_of, 0)], bpos)
        pos2 = jnp.where(born[:, None], bpos, pos1)
        alive2 = alive1 | born
        new_ids = state.next_agent_id + jnp.cumsum(born) - 1
        agent_id = jnp.where(born, new_ids, jnp.where(alive1, state.agent_id, -1))
        next_id = state.next_agent_id + born.sum(dtype=jnp.int32)
        newborn_energy = jnp.where(parent_of >= 0, cfg.offspring_energy, cfg.birth_energy)
        energy2 = jnp.where(born, newborn_energy, jnp.where(alive1, e1, 0.0))
        age2 = jnp.where(born, 0, jnp.where(alive1, state.age + 1, 0))
        inv2 = jnp.where(alive1 & ~born, inv1, 0)
        pending2 = jnp.where((alive1 & ~born)[:, None], pending, 0.0)
        parent_ids = jnp.where(parent_of >= 0, state.agent_id[jnp.maximum(parent_of, 0)], -1)
        parent2 = jnp.where(born, parent_ids, jnp.where(alive1, state.parent_id, -1))

        food2 = self._spawn_food(k_spawn, food1, state.walls)
        patch_center = state.patch_center
        if cfg.info_roles:
            relocate = food1.sum() == 0
            if cfg.patch_duration > 0:
                relocate = relocate | (tick1 % cfg.patch_duration == 0)
            new_center = self._sample_patch_center(k_spawn)
            patch_center = jnp.where(relocate, new_center, patch_center)
            food2 = jnp.where(relocate, self._patch_food(new_center, state.walls), food1)

        state1 = state.replace(
            tick=tick1,
            food=food2,
            pos=pos2,
            alive=alive2,
            energy=energy2,
            agent_id=agent_id,
            age=age2,
            inventory=inv2,
            pending=pending2,
            last_symbol=jnp.where(alive0, emitted, SILENT),
            last_energy_delta=jnp.where(alive1 & ~born, energy_delta, 0.0),
            food_visible=self._sample_visibility(k_vis, state.seer),
            next_agent_id=next_id,
            patch_center=patch_center,
            parent_id=parent2,
        )
        obs, slots, mask = self._observe(state1)
        state1 = state1.replace(obs_agent_slots=slots, action_mask=mask)
        info = StepInfo(
            alive=alive2,
            agent_id=agent_id,
            born=born,
            energy=energy2,
            age=age2,
            terminated=dies,
            truncated=truncated,
            energy_delta=energy_delta,
            food_consumed=eaten * alive0,
        )
        return state1, obs, info

    def refresh(self, state: EnvState) -> tuple[EnvState, Observation]:
        """Recompute the observation and masks of a (hand-edited) state, e.g. in test fixtures."""
        obs, slots, mask = self._observe(state)
        return state.replace(obs_agent_slots=slots, action_mask=mask), obs

    def world_done(self, state: EnvState) -> jax.Array:
        done = state.tick >= self.cfg.max_steps
        if self.cfg.birth_interval == 0:
            done = done | ~jnp.any(state.alive)
        return done

    def step_autoreset(
        self, state: EnvState, action: AgentAction, key: jax.Array
    ) -> tuple[EnvState, Observation, StepInfo, Observation]:
        """Step, then reset the world if it hit the time limit (or went extinct with no births).

        Returns ``(state, obs, info, final_obs)``. ``final_obs`` is the pre-reset observation
        (bootstrap target for ``truncated`` slots). On a reset, occupant fields of ``info``
        come from the new world (``born`` true for its agents) and transition fields from the
        finished one, per the contract. The reset runs under ``lax.cond`` so it costs nothing
        on ticks without a reset; prefer ``step_autoreset_batch`` over ``vmap`` of this method
        (``vmap`` turns the cond into a select that computes the reset every tick).
        """
        k_step, k_reset = jax.random.split(key)
        s1, o1, i1 = self.step(state, action, k_step)
        done = self.world_done(s1)
        s, o, i = jax.lax.cond(
            done,
            lambda: _merge_reset(jnp.bool_(True), (s1, o1, i1), self.reset(k_reset)),
            lambda: (s1, o1, i1),
        )
        return s, o, i, o1

    def reset_batch(self, key: jax.Array, num_worlds: int):
        return jax.vmap(self.reset)(jax.random.split(key, num_worlds))

    def step_batch(self, state: EnvState, action: AgentAction, key: jax.Array):
        n = state.tick.shape[0]
        return jax.vmap(self.step)(state, action, jax.random.split(key, n))

    def step_autoreset_batch(self, state: EnvState, action: AgentAction, key: jax.Array):
        """Batched ``step_autoreset``; resets are computed only on ticks where any world ends."""
        n = state.tick.shape[0]
        keys = jax.vmap(jax.random.split)(jax.random.split(key, n))
        s1, o1, i1 = jax.vmap(self.step)(state, action, keys[:, 0])
        done = jax.vmap(self.world_done)(s1)

        def do_reset():
            fresh = jax.vmap(self.reset)(keys[:, 1])
            return jax.vmap(_merge_reset)(done, (s1, o1, i1), fresh)

        s, o, i = jax.lax.cond(jnp.any(done), do_reset, lambda: (s1, o1, i1))
        return s, o, i, o1

    # ------------------------------------------------------------------ internals
    def _seer_slots(self) -> jax.Array:
        A = self.cfg.num_slots
        if self.cfg.info_roles:
            return jnp.arange(A) % 2 == 0
        return jnp.zeros(A, bool)

    def _cue_sites(self) -> jax.Array:
        n = self.cfg.cue_num_sites
        m = self.cfg.cue_site_margin
        cols = jnp.linspace(m, self.cfg.width - 1 - m, n).astype(jnp.int32)
        return jnp.stack([jnp.zeros(n, jnp.int32), cols], axis=-1)

    def _cue_now(self, state: EnvState) -> jax.Array:
        """Index of the site the latest cue marks: `cue_site`, or `cue_site2` after a switch."""
        if self.cfg.cue_switch_tick <= 0:
            return state.cue_site
        return jnp.where(state.tick >= self.cfg.cue_switch_tick, state.cue_site2, state.cue_site)

    def _sample_patch_center(self, key) -> jax.Array:
        cfg = self.cfg
        r = cfg.patch_radius
        lo = jnp.array([r, r])
        hi = jnp.array([cfg.height - r, cfg.width - r])
        return jax.random.randint(key, (2,), lo, hi).astype(jnp.int32)

    def _patch_food(self, center, walls) -> jax.Array:
        cfg = self.cfg
        rr = jnp.arange(cfg.height)[:, None]
        cc = jnp.arange(cfg.width)[None, :]
        inside = (jnp.abs(rr - center[0]) <= cfg.patch_radius) & (
            jnp.abs(cc - center[1]) <= cfg.patch_radius
        )
        inside = inside & ~walls
        if not cfg.speaker_can_move:
            inside = inside.at[cfg.height // 2, cfg.width // 2].set(False)
        return inside.astype(jnp.int32)

    def _sample_visibility(self, key, seer) -> jax.Array:
        cfg = self.cfg
        if cfg.cue_memory:
            return jnp.zeros(cfg.num_slots, bool)
        if cfg.info_roles:
            return seer
        if cfg.food_visible_prob >= 1.0:
            return jnp.ones(cfg.num_slots, bool)
        return jax.random.uniform(key, (cfg.num_slots,)) < cfg.food_visible_prob

    def _spawn_food(self, key, food, walls) -> jax.Array:
        cfg = self.cfg
        H, W = cfg.height, cfg.width
        keys = jax.random.split(key, 2 * cfg.food_spawn_attempts)
        for i in range(cfg.food_spawn_attempts):
            cell = jax.random.randint(keys[2 * i], (), 0, H * W)
            r, col = cell // W, cell % W
            place = (
                (jax.random.uniform(keys[2 * i + 1]) < cfg.food_spawn_prob)
                & ~walls[r, col]
                & (food[r, col] == 0)
                & (food.sum() < cfg.max_food)
            )
            if cfg.info_roles:
                place = place & ~((r == H // 2) & (col == W // 2))
            food = food.at[r, col].add(place.astype(jnp.int32))
        return food

    def _observe(self, s: EnvState) -> tuple[Observation, jax.Array, ActionMask]:
        cfg = self.cfg
        c = cfg.contract
        A, H, W = cfg.num_slots, cfg.height, cfg.width
        R, G = c.view_radius, c.grid_size
        Ka, Ko, M = c.max_nearby_agents, c.max_nearby_objects, c.max_received_signals
        alive = s.alive
        aliveF = alive.astype(jnp.float32)
        signaling = alive & (s.last_symbol != SILENT)

        # ---- spatial grid
        agents_grid = jnp.zeros((H, W), jnp.float32).at[s.pos[:, 0], s.pos[:, 1]].add(aliveF)
        sig_grid = (
            jnp.zeros((H, W), jnp.float32)
            .at[s.pos[:, 0], s.pos[:, 1]]
            .add(signaling.astype(jnp.float32))
        )
        cue = jnp.zeros((H, W), jnp.float32)
        site = jnp.zeros((H, W), jnp.float32)
        if cfg.cue_memory:
            sites = self._cue_sites()
            site = site.at[sites[:, 0], sites[:, 1]].set(1.0)
            if cfg.cue_switch_tick > 0:
                first = sites[s.cue_site]
                second = sites[s.cue_site2]
                cue = cue.at[first[0], first[1]].set((s.tick == 0).astype(jnp.float32))
                cue = cue.at[second[0], second[1]].set(
                    (s.tick == cfg.cue_switch_tick).astype(jnp.float32)
                )
            else:
                real = sites[s.cue_site]
                shown = jnp.ones((), jnp.float32) if cfg.cue_every_tick else (s.tick == 0)
                cue = cue.at[real[0], real[1]].set(shown.astype(jnp.float32))
        base = jnp.stack(
            [
                s.walls.astype(jnp.float32),
                jnp.zeros((H, W), jnp.float32),
                s.food.astype(jnp.float32),
                agents_grid,
                sig_grid,
                cue,
                site,
            ],
            axis=-1,
        )
        padded = jnp.pad(base, ((R, R), (R, R), (0, 0)))
        oob = jnp.pad(jnp.zeros((H, W), jnp.float32), R, constant_values=1.0)
        padded = padded.at[:, :, CH_OOB].set(oob)
        padded = padded.at[:, :, CH_WALL].max(oob)

        def window(p):
            return jax.lax.dynamic_slice(padded, (p[0], p[1], 0), (G, G, base.shape[-1]))

        win = jax.vmap(window)(s.pos)  # [A, G, G, 5]
        food_win = win[..., CH_FOOD] * s.food_visible[:, None, None]
        own_sig = signaling.astype(jnp.float32)
        agents_win = win[..., CH_AGENTS].at[:, R, R].add(-aliveF)
        sig_win = win[..., CH_SIGNALERS].at[:, R, R].add(-own_sig)
        self_ch = jnp.zeros((A, G, G), jnp.float32).at[:, R, R].set(1.0)
        zeros_ch = jnp.zeros((A, G, G), jnp.float32)
        chans = [
            win[..., CH_WALL],
            win[..., CH_OOB],
            jnp.minimum(food_win, FOOD_NORM) / FOOD_NORM,
            jnp.minimum(agents_win, AGENT_NORM) / AGENT_NORM,
            jnp.minimum(sig_win, AGENT_NORM) / AGENT_NORM,
            self_ch,
            win[..., 5],
            win[..., 6],
        ]
        chans += [zeros_ch] * (c.grid_channels - len(chans))
        spatial = jnp.stack(chans[: c.grid_channels], axis=-1) * aliveF[:, None, None, None]

        # ---- biological state and inventory
        bio = jnp.zeros((A, c.bio_dim), jnp.float32)
        bio = bio.at[:, BIO_ENERGY].set(s.energy / cfg.max_energy)
        bio = bio.at[:, BIO_HYDRATION].set(1.0)
        bio = bio.at[:, BIO_HEALTH].set(1.0)
        bio = bio.at[:, BIO_AGE].set(jnp.minimum(s.age / cfg.max_steps, 1.0))
        bio = bio.at[:, BIO_ENERGY_DELTA].set(
            jnp.clip(s.last_energy_delta / cfg.food_energy, -1.0, 1.0)
        )
        immobile = s.seer & (not cfg.speaker_can_move)
        bio = bio.at[:, BIO_CAN_MOVE].set((~immobile).astype(jnp.float32))
        bio = bio * aliveF[:, None]
        inventory = jnp.zeros((A, c.inventory_dim), jnp.float32)
        inventory = inventory.at[:, INV_FOOD].set(s.inventory / cfg.inventory_capacity)
        inventory = inventory * aliveF[:, None]

        # ---- nearby agents (nearest first, ties by slot)
        d = s.pos[None, :, :] - s.pos[:, None, :]  # [i, j, 2] j relative to i
        cheb = jnp.max(jnp.abs(d), axis=-1)
        d2 = jnp.sum(d * d, axis=-1).astype(jnp.float32)
        idx = jnp.arange(A)
        others = alive[:, None] & alive[None, :] & (idx[:, None] != idx[None, :])
        vis = others & (cheb <= R)
        slots, valid_a = _nearest(d2, vis, Ka)
        sel = lambda x: jnp.take_along_axis(x, jnp.maximum(slots, 0), axis=1)  # noqa: E731
        drow, dcol = sel(d[..., 0]).astype(jnp.float32), sel(d[..., 1]).astype(jnp.float32)
        dist = jnp.sqrt(sel(d2))
        tj = jnp.maximum(slots, 0)
        feats = [
            drow / R,
            dcol / R,
            dist / R,
            s.energy[tj] / cfg.max_energy,
            (s.inventory[tj] > 0).astype(jnp.float32),
            signaling[tj].astype(jnp.float32),
            (sel(cheb) <= cfg.interact_range).astype(jnp.float32),
        ]
        na = jnp.stack(feats, -1)
        na = jnp.pad(na, ((0, 0), (0, 0), (0, c.agent_feature_dim - na.shape[-1])))
        na = na * valid_a[..., None]
        obs_slots = jnp.where(valid_a, slots, -1)

        # ---- nearby objects: visible food cells in the window
        rr, cc = jnp.meshgrid(jnp.arange(G) - R, jnp.arange(G) - R, indexing="ij")
        rr, cc = rr.reshape(-1), cc.reshape(-1)
        od2 = (rr * rr + cc * cc).astype(jnp.float32)
        fw = food_win.reshape(A, G * G)
        ovalid = (fw > 0) & alive[:, None]
        nr, nc = np.meshgrid(np.arange(G) - R, np.arange(G) - R, indexing="ij")
        order = np.lexsort((np.arange(G * G), (nr * nr + nc * nc).reshape(-1)))
        oidx, valid_o = _nearest_static(ovalid, order, Ko)
        oi = jnp.maximum(oidx, 0)
        ofeat = jnp.stack(
            [
                rr[oi] / R,
                cc[oi] / R,
                jnp.sqrt(od2[oi]) / R,
                jnp.ones_like(od2[oi]),
                jnp.minimum(jnp.take_along_axis(fw, oi, 1), FOOD_NORM) / FOOD_NORM,
            ],
            -1,
        )
        no = jnp.pad(ofeat, ((0, 0), (0, 0), (0, c.object_feature_dim - ofeat.shape[-1])))
        no = no * valid_o[..., None]

        # ---- received signals (emitted last tick, within comm range, nearest first)
        if cfg.comm_enabled:
            Rc = cfg.comm_range
            hear = signaling[None, :] & others & (cheb <= Rc)
            sslots, valid_s = _nearest(d2, hear, M)
            ss = jnp.maximum(sslots, 0)
            sym = jnp.where(valid_s, s.last_symbol[ss], SILENT)
            sd = jnp.take_along_axis(d, ss[..., None], axis=1)
            sf = jnp.stack(
                [
                    sd[..., 0] / Rc,
                    sd[..., 1] / Rc,
                    jnp.sqrt(jnp.take_along_axis(d2, ss, 1)) / Rc,
                    jnp.ones(ss.shape, jnp.float32),
                ],
                -1,
            )
            sf = jnp.pad(sf, ((0, 0), (0, 0), (0, c.signal_feature_dim - sf.shape[-1])))
            sf = sf * valid_s[..., None]
        else:
            sym = jnp.full((A, M), SILENT, jnp.int32)
            sf = jnp.zeros((A, M, c.signal_feature_dim), jnp.float32)

        if cfg.oracle_messages and cfg.info_roles:
            sym, sf = self._oracle(s, sym, sf)

        mask = self._action_mask(s, valid_a, sel(cheb))
        obs = Observation(
            spatial_grid=spatial,
            biological_state=bio,
            inventory=inventory,
            nearby_agents=na,
            nearby_agents_mask=valid_a,
            nearby_objects=no,
            nearby_objects_mask=valid_o,
            received_signals=sym.astype(jnp.int32),
            received_signal_features=sf,
            action_mask=mask,
        )
        return obs, obs_slots.astype(jnp.int32), mask

    def _oracle(self, s: EnvState, sym, sf):
        """PRIVILEGED BASELINE (oracle-message arm): listeners receive the true patch direction
        as received_signals[0], with zero relative-position features and valid flag 1."""
        listener = s.alive & ~s.seer
        osym = oracle_symbol(s.pos, s.patch_center[None, :])
        ofeat = jnp.zeros((sf.shape[0], 1, sf.shape[-1]), jnp.float32).at[..., 3].set(1.0)
        sym2 = jnp.concatenate([osym[:, None], sym[:, :-1]], axis=1)
        sf2 = jnp.concatenate([ofeat, sf[:, :-1]], axis=1)
        return (
            jnp.where(listener[:, None], sym2, sym),
            jnp.where(listener[:, None, None], sf2, sf),
        )

    def _action_mask(self, s: EnvState, valid_a, cheb_a) -> ActionMask:
        cfg = self.cfg
        c = cfg.contract
        A, H, W = cfg.num_slots, cfg.height, cfg.width
        nA, P = c.num_action_types, c.num_parameters
        alive = s.alive
        cap = cfg.inventory_capacity

        new = s.pos[:, None, :] + _DELTAS[None, :8, :]
        in_b = (new[..., 0] >= 0) & (new[..., 0] < H) & (new[..., 1] >= 0) & (new[..., 1] < W)
        newc = jnp.clip(new, 0, jnp.array([H - 1, W - 1]))
        dir_ok = in_b & ~s.walls[newc[..., 0], newc[..., 1]]
        if not cfg.speaker_can_move:
            dir_ok = dir_ok & ~s.seer[:, None]
        if cfg.cue_memory:
            dir_ok = dir_ok & (s.tick >= cfg.cue_delay)
        food_here = s.food[s.pos[:, 0], s.pos[:, 1]] > 0
        hidden = ~s.food_visible
        inv = s.inventory
        near = valid_a & (cheb_a <= cfg.interact_range)

        move_v = dir_ok.any(-1)
        consume_v = food_here | hidden | (inv > 0)
        pickup_v = cfg.enable_inventory_actions & (inv < cap) & (food_here | hidden)
        drop_v = cfg.enable_inventory_actions & (inv > 0)
        give_v = cfg.enable_inventory_actions & (inv > 0) & near.any(-1)
        attack_v = cfg.enable_attack & near.any(-1)
        at = jnp.stack(
            [
                jnp.ones(A, bool),
                move_v,
                consume_v,
                pickup_v,
                drop_v,
                give_v,
                attack_v,
                jnp.zeros(A, bool),
            ],
            -1,
        )
        at = at & alive[:, None]
        at = at.at[:, ActionType.NOOP].set(True)

        def sentinel_rows(n, default):
            return jnp.zeros((A, nA, n), bool).at[:, :, default].set(True)

        tgt = sentinel_rows(c.num_targets, c.no_target)
        agent_tgt = jnp.concatenate(
            [near, jnp.zeros((A, c.num_targets - c.max_nearby_agents), bool)], -1
        )
        for a in (ActionType.GIVE, ActionType.ATTACK):
            tgt = tgt.at[:, a].set(jnp.where(at[:, a, None], agent_tgt, tgt[:, a]))

        drn = sentinel_rows(c.num_directions, DIRECTION_NONE)
        move_row = jnp.concatenate([dir_ok, jnp.zeros((A, 1), bool)], -1)
        drn = drn.at[:, ActionType.MOVE].set(
            jnp.where(at[:, ActionType.MOVE, None], move_row, drn[:, ActionType.MOVE])
        )

        prm = sentinel_rows(P, 0)
        amount_row = (jnp.arange(P)[None, :] + 1) <= jnp.maximum(inv, 1)[:, None]
        for a in (ActionType.DROP, ActionType.GIVE):
            prm = prm.at[:, a].set(jnp.where(at[:, a, None], amount_row, prm[:, a]))

        speak = alive & (s.energy >= cfg.comm_cost) & cfg.comm_enabled
        sym = jnp.zeros((A, c.num_emitted_symbols), bool).at[:, SILENT].set(True)
        sym = sym.at[:, :SILENT].set(speak[:, None])
        return ActionMask(
            action_type=at, target_id=tgt, direction=drn, parameter=prm, emitted_symbol=sym
        )


def _merge_reset(done, stepped, fresh):
    """Select the fresh world where ``done``; occupant info fields from it, transition fields
    from the finished step."""
    s1, o1, i1 = stepped
    s0, o0, i0 = fresh
    pick = lambda a, b: jax.tree.map(lambda x, y: jnp.where(done, x, y), a, b)  # noqa: E731
    info = i1.replace(
        alive=jnp.where(done, i0.alive, i1.alive),
        agent_id=jnp.where(done, i0.agent_id, i1.agent_id),
        born=jnp.where(done, i0.born, i1.born),
        energy=jnp.where(done, i0.energy, i1.energy),
        age=jnp.where(done, i0.age, i1.age),
    )
    return pick(s0, s1), pick(o0, o1), info


def oracle_symbol(pos: jax.Array, center: jax.Array) -> jax.Array:
    """PRIVILEGED BASELINE: compass direction (0..7 = N..NW) from pos to center, 8 = on it."""
    d = (center - pos).astype(jnp.float32)
    ang = jnp.arctan2(d[..., 1], -d[..., 0])
    idx = jnp.round(ang / (jnp.pi / 4)).astype(jnp.int32) % 8
    here = jnp.all(d == 0, axis=-1)
    return jnp.where(here, 8, idx).astype(jnp.int32)


def _nearest(d2: jax.Array, valid: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
    """Indices of the k nearest valid candidates per row (ties by index), and their validity.

    Uses pairwise rank counting instead of top_k/sort (much faster on XLA CPU for small n).
    """
    n = d2.shape[-1]
    score = jnp.where(valid, d2 * n + jnp.arange(n, dtype=jnp.float32), _BIG)
    rank = jnp.sum(score[..., None, :] < score[..., :, None], axis=-1)  # [..., n]
    return _select_ranked(rank, valid, k)


def _nearest_static(valid: jax.Array, order: np.ndarray, k: int) -> tuple[jax.Array, jax.Array]:
    """Like ``_nearest`` when candidate distances are fixed: ``order`` sorts them statically."""
    n = order.shape[0]
    vs = valid[..., order]
    upper = jnp.asarray(np.triu(np.ones((n, n), np.float32)))
    rank = (vs.astype(jnp.float32) @ upper).astype(jnp.int32) - 1
    dest = jnp.where(vs & (rank < k), rank, k)
    src = jnp.broadcast_to(jnp.asarray(order, jnp.int32), vs.shape)

    def scatter(d, v):
        return jnp.full(k + 1, -1, jnp.int32).at[d].set(v, mode="drop")[:k]

    flat_d = dest.reshape(-1, n)
    flat_s = src.reshape(-1, n)
    idx = jax.vmap(scatter)(flat_d, flat_s).reshape(vs.shape[:-1] + (k,))
    return idx, idx >= 0


def _select_ranked(rank, valid, k):
    n = rank.shape[-1]
    hit = valid[..., None, :] & (rank[..., None, :] == jnp.arange(k)[:, None])  # [..., k, n]
    ok = hit.any(-1)
    idx = jnp.sum(jnp.where(hit, jnp.arange(n, dtype=jnp.int32), 0), axis=-1)
    return jnp.where(ok, idx, -1).astype(jnp.int32), ok


def _dummy_mask(cfg: MockEnvConfig) -> ActionMask:
    from contracts.types import sentinel_action_mask

    return sentinel_action_mask((cfg.num_slots,), cfg.contract)
