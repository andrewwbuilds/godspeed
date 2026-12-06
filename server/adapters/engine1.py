"""Placeholder for Engineer 1's authoritative simulation.

Engineer 1 owns the production world simulation; Engineer 3 never implements it. This module
documents the integration contract the orchestrator expects (see docs/game/server.md,
"Connecting the real simulation"). Until a real implementation exists, creating a world with
``adapter="engine1"`` fails with ``adapter_unavailable``.

Integration contract (implement ``server.adapters.base.SimulationAdapter``):

* ``capabilities()``: adapter name, sim version, ``mock=False``, ``data_label="REAL"``, the
  observation format the policies consume (``contract-0.1.0`` = ``contracts.Observation``
  batches), and the exact list of supported interventions with parameter specs. Only declared
  interventions are exposed to players; everything else is rejected with 422.
* ``reset(seed) -> TickResult`` with the initial ``BirthBatch`` (parent null) at tick 0.
* ``observe()`` -> ``contracts.Observation`` batch plus slot/agent id mapping;
  ``step(actions)`` consumes ``contracts.AgentAction`` and returns ``TickResult`` with
  ``SimulationEvent``/``BirthEvent`` rows (contract columns, ids are agent ids, not slots).
* ``render_state()`` -> ``RenderState`` (render view only; never used for checkpoints).
* ``agent_info(agent_id)`` -> permitted observable fields only (no neural internals).
* ``apply_intervention(type, region, parameters)`` called by the orchestrator in the worker
  thread at a tick boundary, before the step that leaves that tick.
* ``save_state(dir)`` / ``load_state(dir, part)``: the simulation serializes its own physical
  state, biological agent state and RNG into ``dir``; the orchestrator hashes the files and
  records them in the checkpoint manifest. Restoring then stepping must be bit-identical to
  continuing without the checkpoint.
* All methods are called from one worker thread; they may block, release the GIL, or use
  their own processes/devices.
"""

from __future__ import annotations

ENGINE1_AVAILABLE = False
UNAVAILABLE_REASON = (
    "Engineer 1's simulation is not integrated yet; implement SimulationAdapter "
    "(server/adapters/engine1.py) and register it."
)
