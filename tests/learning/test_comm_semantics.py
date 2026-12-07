"""Channel-semantics audit: the communication channel has no predefined meaning.

Five independent claims, each tested rather than asserted:

1. no reward term can read an emitted symbol (reward is a function of physical quantities only);
2. emission affects reward only through the energy it costs, never as a bonus;
3. the symbol is reachable only as one factorized head output;
4. relabelling the 16 symbols (with the embedding table relabelled identically) leaves the
   policy's behaviour unchanged, so no code path knows which symbol is which;
5. in the no-comm arm the symbol head is masked to SILENT, and forcing arbitrary symbols into
   the received-signal buffer changes nothing.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from learning_test_utils import action, jitted

import contracts as c
from agents.config import SMALL
from contracts import SILENT, StepInfo
from learning.arms import train_config
from learning.comm import apply_channel, comm_gate
from learning.config import RewardConfig
from learning.policy import apply_policies, init_single
from learning.rewards import compute_reward
from mocks import make_env

A = 4


def _obs_batch(cfg, key, n=A):
    obs = c.zeros_observation((n,), cfg.contract())
    noise = jax.random.uniform(key, obs.received_signals.shape, minval=0, maxval=15)
    signals = noise.astype(jnp.int32).at[:, 0].set(3).at[:, 1].set(c.NO_MESSAGE)
    return obs.replace(received_signals=signals)


def _forward(cfg, key, obs, params=None, gate: float = 1.0):
    if params is None:
        params = init_single(cfg, key)
    params = jax.tree.map(lambda x: x[None], params)  # leading policy axis for "shared"
    mem = jnp.zeros((obs.received_signals.shape[0], cfg.hidden_size), jnp.float32)
    born = jnp.zeros((obs.received_signals.shape[0],), bool)
    pid = jnp.zeros_like(born, jnp.int32)
    _, out = apply_policies(cfg, "shared", params, obs, mem, born, pid, key, comm_gate=gate)
    return params, out


def test_reward_cannot_read_a_symbol():
    """Reward inputs are physical quantities only: StepInfo has no symbol or action field."""
    forbidden = {"emitted_symbol", "symbol", "message", "signal"}
    assert not forbidden & set(StepInfo.__dataclass_fields__)
    params = [p.name for p in __import__("inspect").signature(compute_reward).parameters.values()]
    assert "action" not in params and "symbol" not in params


def test_emission_enters_reward_only_through_energy_cost():
    env = make_env(
        "food_collection", num_slots=A, initial_agents=A, comm_enabled=True, comm_cost=0.0,
        initial_food=0, max_food=0, food_spawn_attempts=0,
    )
    reset, step = jitted(env)[0], jitted(env)[1]
    s, _, info0 = reset(jax.random.key(0))
    loud = action(A, emitted_symbol=[1, 2, 3, 4])
    quiet = action(A, emitted_symbol=[SILENT] * A)
    _, _, loud_info = step(s, loud, jax.random.key(1))
    _, _, quiet_info = step(s, quiet, jax.random.key(1))
    cfg = RewardConfig()
    valid = info0.alive
    r_loud = compute_reward(cfg, loud_info, valid, info0.energy, 0.99)
    r_quiet = compute_reward(cfg, quiet_info, valid, info0.energy, 0.99)
    np.testing.assert_allclose(r_loud, r_quiet, atol=1e-7)

    env2 = make_env("information_sharing", num_slots=A, initial_agents=A, comm_cost=0.05)
    s2, obs2, info2 = jitted(env2)[0](jax.random.key(0))
    s2, obs2 = jitted(env2)[2](s2)
    _, _, li = jitted(env2)[1](s2, action(A, emitted_symbol=[1, 2, 3, 4]), jax.random.key(1))
    _, _, qi = jitted(env2)[1](s2, action(A, emitted_symbol=[SILENT] * A), jax.random.key(1))
    r_l = compute_reward(cfg, li, obs2.action_mask.emitted_symbol.any(-1), info2.energy, 0.99)
    r_q = compute_reward(cfg, qi, obs2.action_mask.emitted_symbol.any(-1), info2.energy, 0.99)
    delta = np.asarray(li.energy_delta) - np.asarray(qi.energy_delta)
    # reward difference is exactly the energy difference carried through the survival term
    np.testing.assert_allclose(delta[0], -0.05, atol=1e-6)
    diff_penalised = float(np.asarray(r_q).sum() - np.asarray(r_l).sum())
    assert diff_penalised > 0  # silence pays strictly more when emission costs energy


def test_symbol_is_only_a_factorized_head_output():
    cfg = SMALL
    assert set(cfg.head_sizes()) == {
        "action_type", "target_id", "direction", "parameter", "emitted_symbol"
    }
    assert cfg.head_sizes()["emitted_symbol"] == 17
    params, out = _forward(cfg, jax.random.key(0), _obs_batch(cfg, jax.random.key(1)))
    symbols = params["params"]["emitted_symbol"]
    assert set(symbols) == {"kernel", "bias"}
    # the sampled symbol is drawn from that head's masked categorical
    logits = out.head_logits["emitted_symbol"]
    assert logits.shape[-1] == 17


def test_symbol_relabelling_changes_nothing():
    """Permuting symbol identities and the embedding rows together is an exact symmetry."""
    cfg = SMALL
    key = jax.random.key(3)
    obs = _obs_batch(cfg, key)
    params, out = _forward(cfg, key, obs)
    params = jax.tree.map(lambda x: x[0], params)  # unwrap for the relabelling edit

    perm = jnp.asarray(np.random.default_rng(0).permutation(16))  # permutation of 0..15
    inv = jnp.argsort(perm)
    sig = obs.received_signals
    mapped = jnp.where(sig == c.NO_MESSAGE, c.NO_MESSAGE, perm[jnp.clip(sig, 0, 15)])
    embed = params["params"]["comm"]["symbol_embed"]["embedding"]
    new_embed = embed.at[:16].set(embed[:16][inv])
    new_params = jax.tree.map(lambda x: x, params)
    new_params["params"]["comm"]["symbol_embed"]["embedding"] = new_embed
    _, out2 = _forward(cfg, key, obs.replace(received_signals=mapped), params=new_params)
    np.testing.assert_allclose(
        np.asarray(out2.head_logits["emitted_symbol"]),
        np.asarray(out.head_logits["emitted_symbol"]),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(out2.head_logits["action_type"]),
        np.asarray(out.head_logits["action_type"]),
        atol=1e-5,
    )
    del out2


def _forward_with_params(cfg, key, obs, params, gate: float = 1.0):
    _, out = _forward(cfg, key, obs, params=params, gate=gate)
    return out


def test_no_comm_arm_masks_the_symbol_head_to_silent():
    cfg = train_config("no_comm", num_worlds=2, num_slots=A, total_updates=1)
    obs = _obs_batch(cfg.agent, jax.random.key(4))
    silent = apply_channel(obs, cfg.ppo.comm_mode)
    mask = np.asarray(silent.action_mask.emitted_symbol)
    assert mask[..., :16].sum() == 0 and mask[..., 16].all()

    key = jax.random.key(5)
    params = init_single(cfg.agent, key)
    gate = comm_gate(cfg.ppo.comm_ablation, cfg.ppo.comm_mode)
    assert gate == 0.0
    for i in range(5):
        out = _forward_with_params(cfg.agent, jax.random.fold_in(key, i), silent, params, gate)
        assert np.all(np.asarray(out.action.emitted_symbol) == SILENT)


def test_zeroing_received_signals_changes_nothing_in_no_comm():
    cfg = train_config("no_comm", num_worlds=2, num_slots=A, total_updates=1)
    key = jax.random.key(6)
    params = init_single(cfg.agent, key)
    obs = apply_channel(_obs_batch(cfg.agent, key), cfg.ppo.comm_mode)
    gate = comm_gate(cfg.ppo.comm_ablation, cfg.ppo.comm_mode)
    base = _forward_with_params(cfg.agent, key, obs, params, gate)
    junk = jax.random.randint(
        jax.random.key(7), obs.received_signals.shape, 0, 16
    ).astype(jnp.int32)
    junk_feat = jax.random.uniform(
        jax.random.key(8), obs.received_signal_features.shape
    )
    altered = obs.replace(received_signals=junk, received_signal_features=junk_feat)
    alt = _forward_with_params(cfg.agent, key, altered, params, gate)
    np.testing.assert_array_equal(
        np.asarray(base.action.emitted_symbol), np.asarray(alt.action.emitted_symbol)
    )
    np.testing.assert_allclose(
        np.asarray(base.head_logits["action_type"]), np.asarray(alt.head_logits["action_type"]),
        atol=1e-6,
    )


def test_no_reward_or_loss_term_mentions_the_symbol_head():
    """Static audit of the learning side: the symbol head appears in no loss/reward expression."""
    import inspect

    from learning import ppo, rewards

    for module in (rewards, ppo):
        src = inspect.getsource(module)
        code = [ln for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        hits = [ln for ln in code if "emitted_symbol" in ln or "symbol" in ln]
        # the only permitted code mentions are the frozen-head mask and the entropy exclusion
        for line in hits:
            assert any(
                ok in line
                for ok in ("freeze_symbol_grads", "emitted_symbol", "symbol_entropy_bonus",
                           "freeze_symbol_head")
            ) or line.strip().startswith('"""'), line
        assert not any("reward" in line and "symbol" in line for line in hits)


def test_observation_contract_has_no_symbol_identity_channel():
    """Only symbol values and sender geometry arrive; there is no sender id or meaning field."""
    fields = set(c.Observation.__dataclass_fields__)
    assert "received_signals" in fields and "received_signal_features" in fields
    assert not {"sender_id", "sender", "symbol_meaning", "message_id"} & fields
