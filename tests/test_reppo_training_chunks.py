"""REPPO trains exactly the iterations its step budget asks for, and trains the same with and without evaluation during
training, on a pure-JAX fake env (no simulator)."""

from typing import cast

import pytest

# Skip only where the reppo extra is not installed; any other import error (e.g. a broken jaxlib) must fail loudly.
reppo = pytest.importorskip("src.jaxrl.reppo", reason="needs the reppo extra", exc_type=ModuleNotFoundError)
import jax  # noqa: E402  (after the skip: needs the reppo extra)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from flax import nnx, struct  # noqa: E402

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


class RecordingEnv(FakeEnv):
    """Reports every reset and step to the host, like the simulator behind REPPO's DexMachina wrapper, which has one
    state for all callers. Observations and rewards depend on the action, so other random draws give other weights."""

    def __init__(self):
        self.calls = []

    def _record(self, call):
        def on_host():
            self.calls.append(call)
            return np.float32(0.0)

        # Not jax.debug.callback: JAX may drop or repeat that one.
        return jax.experimental.io_callback(on_host, jax.ShapeDtypeStruct((), jnp.float32))

    def reset(self, key, params=None):
        obs, critic_obs, state = super().reset(key, params)
        return obs + self._record("reset"), critic_obs, state

    def step(self, key, state, action, params=None):
        obs, _, state, reward, done, info = super().step(key, state, action, params)
        obs = obs + action.mean(axis=-1, keepdims=True) + self._record("step")
        return obs, obs, state, reward + action[:, 0], done, info


def _run(num_train_steps, num_eval, env, actor_min_std=0.1, obs_norm_eps=0.01, **train_fn_options):
    """The final train state, the metrics, and the iterations after which log_callback (W&B, checkpoints) ran."""
    cfg = reppo.ReppoConfig(
        lr=3e-4, gamma=0.99, total_time_steps=num_train_steps * NUM_ENVS * NUM_STEPS, num_steps=NUM_STEPS,
        lmbda=0.95, lmbda_min=0.5, num_mini_batches=2, num_envs=NUM_ENVS, num_epochs=1, max_grad_norm=0.5,
        normalize_env=True, polyak=1.0, exploration_noise_min=1.0, exploration_noise_max=1.0,
        exploration_base_envs=0, ent_start=0.01, ent_target_mult=0.5, kl_start=0.01, num_eval=num_eval,
        max_episode_steps=EPISODE_LENGTH, critic_hidden_dim=16, actor_hidden_dim=16, hl_gauss=True, num_bins=11,
        vmin=0, vmax=50, actor_min_std=actor_min_std, obs_norm_eps=obs_norm_eps,
    )  # fmt: skip
    logged_after = []
    train_fn = reppo.make_train_fn(
        cfg, env, log_callback=lambda state, metrics: logged_after.append(int(state.iteration[0])), **train_fn_options
    )
    state, metrics = jax.jit(train_fn, static_argnums=(1,))(jax.random.PRNGKey(0), cfg)
    jax.block_until_ready((state, metrics))
    jax.effects_barrier()  # log_callback has run for every chunk
    return state, metrics, logged_after


def _train(num_train_steps, num_eval):
    state, metrics, evaluated_after = _run(num_train_steps, num_eval, FakeEnv())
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


def _assert_bit_equal(actual, expected, what):
    # By path, not by tree structure: that one holds the optimiser's functions, which differ between two train_fns.
    actual_leaves, expected_leaves = (
        {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in jax.tree_util.tree_leaves_with_path(tree)}
        for tree in (actual, expected)
    )
    assert actual_leaves.keys() == expected_leaves.keys(), f"{what}: other entries"
    for path, value in actual_leaves.items():
        wanted = expected_leaves[path]
        assert (value.dtype, value.shape) == (wanted.dtype, wanted.shape), f"{what}{path}"
        assert value.tobytes() == wanted.tobytes(), f"{what}{path} differs"


def test_training_without_evaluation_only_drops_the_evaluation():
    # 5 iterations with num_eval 2: also covers the shorter last chunk, which is a separate call in the trainer.
    # The evaluation runs on the training env. Its state is a JAX value here, so that leaves the rollouts alone.
    evaluated_env, env = RecordingEnv(), RecordingEnv()
    expected_state, expected_metrics, expected_logged_after = _run(5, 2, evaluated_env)
    state, metrics, logged_after = _run(5, 2, env, evaluate=False)

    rollouts = ["reset"] + ["step"] * 5 * NUM_STEPS
    evaluations = 3 * (["reset"] + ["step"] * EPISODE_LENGTH)
    assert sorted(evaluated_env.calls) == sorted(rollouts + evaluations), "the reference run evaluates each of 3 chunks"
    assert env.calls == rollouts, "evaluate=False: the env is reset once at init and stepped only by the rollouts"

    assert [key for key in metrics if key.startswith("eval/")] == [], "evaluate=False: no eval/* metrics"
    trained = {key: value for key, value in expected_metrics.items() if not key.startswith("eval/")}
    assert "train/episode_return" in trained and len(trained) < len(expected_metrics)
    _assert_bit_equal(metrics, trained, "metrics")
    # Weights and optimiser states of actor and critic, observation statistics, env state, last observations, counters.
    _assert_bit_equal(state, expected_state, "state")
    assert logged_after == expected_logged_after == [2, 4, 5], "logging and checkpoints keep their iterations"


@pytest.mark.parametrize("network", ["actor", "actor_target"])
def test_the_policys_std_has_the_configs_minimum(network):
    # catches: a setting that is recorded with the run but not used (the network's own default is 0.1)
    state, _, _ = _run(1, 1, FakeEnv(), actor_min_std=0.3)
    trained = getattr(state, network)
    actor = nnx.merge(trained.graphdef, jax.tree.map(lambda x: x[0], trained.params))  # the only seed
    obs = jnp.ones((1, OBS_DIM))
    _, log_std = jnp.split(actor.actor_module(obs), 2, axis=-1)
    np.testing.assert_allclose(actor.actor(obs).distribution.scale - jnp.exp(log_std), 0.3, rtol=1e-5)


def test_the_rollouts_observations_are_normalised_with_the_configs_constant():
    # The observations are 0 at the reset, then 1, 2, 0, 1: mean 0.8, variance 0.56 and the last one is 1.
    # catches: a setting that is recorded with the run but not used, for the actor or the critic, or added outside the
    # root
    state, _, _ = _run(1, 1, FakeEnv(), obs_norm_eps=0.44)
    np.testing.assert_allclose(state.last_obs, np.full((1, NUM_ENVS, OBS_DIM), 0.2), rtol=1e-5)
    np.testing.assert_allclose(state.last_critic_obs, np.full((1, NUM_ENVS, OBS_DIM), 0.2), rtol=1e-5)
