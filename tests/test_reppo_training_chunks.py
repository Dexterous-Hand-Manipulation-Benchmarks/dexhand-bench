"""REPPO trains exactly the iterations its step budget asks for, on a pure-JAX fake env (no simulator)."""

from typing import cast

import pytest

# Skip only where the reppo extra is not installed; any other import error (e.g. a broken jaxlib) must fail loudly.
reppo = pytest.importorskip("src.jaxrl.reppo", reason="needs the reppo extra", exc_type=ModuleNotFoundError)
import jax  # noqa: E402  (after the skip: needs the reppo extra)
import jax.numpy as jnp  # noqa: E402
from flax import struct  # noqa: E402

# gymnax is installed only with the reppo extra; the type check runs with flashsac.
from gymnax.environments import spaces  # noqa: E402  # pyright: ignore[reportMissingImports]

NUM_ENVS, OBS_DIM, ACTION_DIM, EPISODE_LENGTH, NUM_STEPS = 2, 3, 2, 3, 4


@struct.dataclass
class FakeState:
    t: jax.Array
    info: dict


class FakeEnv:
    """Batched like REPPO's DexMachina wrapper (actor and critic observation, boolean done); episodes last 3 steps."""

    num_envs = NUM_ENVS

    def observation_space(self, params):
        box = spaces.Box(-1.0, 1.0, (OBS_DIM,))
        return box, box

    def action_space(self, params):
        return spaces.Box(-1.0, 1.0, (ACTION_DIM,))

    @staticmethod
    def _info(t):
        return {"steps": t, "truncation": jnp.zeros(NUM_ENVS)}

    def reset(self, key, params=None):
        t = jnp.zeros(NUM_ENVS)
        obs = jnp.zeros((NUM_ENVS, OBS_DIM))
        return obs, obs, FakeState(t=t, info=self._info(t))

    def step(self, key, state, action, params=None):
        t = state.t + 1
        done = t >= EPISODE_LENGTH
        t = cast(jax.Array, jnp.where(done, 0.0, t))
        obs = jnp.broadcast_to(t[:, None], (NUM_ENVS, OBS_DIM))
        return obs, obs, FakeState(t=t, info=self._info(t)), jnp.ones(NUM_ENVS), done, {}


def _train(num_train_steps, num_eval):
    cfg = reppo.ReppoConfig(
        lr=3e-4, gamma=0.99, total_time_steps=num_train_steps * NUM_ENVS * NUM_STEPS, num_steps=NUM_STEPS,
        lmbda=0.95, lmbda_min=0.5, num_mini_batches=2, num_envs=NUM_ENVS, num_epochs=1, max_grad_norm=0.5,
        normalize_env=True, polyak=1.0, exploration_noise_min=1.0, exploration_noise_max=1.0,
        exploration_base_envs=0, ent_start=0.01, ent_target_mult=0.5, kl_start=0.01, num_eval=num_eval,
        max_episode_steps=EPISODE_LENGTH, critic_hidden_dim=16, actor_hidden_dim=16, num_bins=11, vmin=0, vmax=50,
    )  # fmt: skip
    evaluated_after = []
    train_fn = reppo.make_train_fn(
        cfg, FakeEnv(), log_callback=lambda state, metrics: evaluated_after.append(int(state.iteration[0]))
    )
    state, metrics = jax.jit(train_fn, static_argnums=(1,))(jax.random.PRNGKey(0), cfg)
    jax.block_until_ready(metrics)
    # Every metric has one row per eval chunk, so the first one gives the number of chunks.
    chunks = jax.tree.leaves(metrics)[0].shape[0]
    # time_step is the env-step count logged with the last chunk: the W&B x-axis and the checkpoint name.
    assert int(metrics["time_step"][-1][0]) == int(state.iteration[0]) * NUM_ENVS * NUM_STEPS
    return int(state.iteration[0]), chunks, evaluated_after


def test_a_budget_that_is_not_a_multiple_of_the_eval_interval_trains_exactly_its_iterations():
    # 5 iterations with 2 evaluations: eval interval 2, so two full chunks and a last one of 1 iteration.
    # Before the fix the last chunk ran at full length and the run trained 6.
    iterations, chunks, evaluated_after = _train(num_train_steps=5, num_eval=2)
    assert iterations == 5
    assert (chunks, evaluated_after) == (3, [2, 4, 5])


def test_a_budget_that_is_a_multiple_of_the_eval_interval_keeps_whole_chunks():
    iterations, chunks, evaluated_after = _train(num_train_steps=4, num_eval=2)
    assert (iterations, chunks, evaluated_after) == (4, 2, [2, 4])


def test_a_budget_with_fewer_iterations_than_evaluations_is_refused():
    with pytest.raises(ValueError, match="fewer than num_eval=2 evaluations"):
        _train(num_train_steps=1, num_eval=2)
