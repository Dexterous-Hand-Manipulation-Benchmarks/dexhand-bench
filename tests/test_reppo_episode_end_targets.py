"""REPPO's critic targets at episode ends, on a pure-JAX fake env that follows a schedule of episode ends.

The trainer logs the mean critic target over all rows of an iteration (`train/target_values`). In the first iteration
the networks and all samples are the same in every run, so only the schedule, the actor's observations, lambda and
the entropy temperature change that mean.
"""

import functools
import math
from typing import cast

import pytest

# Skip only where the reppo extra is not installed; any other import error (e.g. a broken jaxlib) must fail loudly.
reppo = pytest.importorskip("src.jaxrl.reppo", reason="needs the reppo extra", exc_type=ModuleNotFoundError)
import jax  # noqa: E402  (after the skip: needs the reppo extra)
import jax.numpy as jnp  # noqa: E402
from flax import struct  # noqa: E402

# gymnax is installed only with the reppo extra; the type check runs with flashsac.
from gymnax.environments import spaces  # noqa: E402  # pyright: ignore[reportMissingImports]

NUM_ENVS, OBS_DIM, ACTION_DIM, NUM_STEPS = 4, 3, 2, 2

RUN, TERMINATE, TRUNCATE = 0, 1, 2
# One value per (row, env), so a target that takes in another row's reward changes the mean.
REWARDS = jnp.arange(1.0, NUM_STEPS * NUM_ENVS + 1).reshape(NUM_STEPS, NUM_ENVS)
MEAN_REWARD = 4.5

# The entropy term is proportional to the temperature: 1e-12 removes it from a float32 target, and with an infinite
# temperature it is not finite in any row.
WITH_ENTROPY, WITHOUT_ENTROPY, NON_FINITE_ENTROPY = 1.0, 1e-12, float("inf")


@struct.dataclass
class FakeState:
    t: jax.Array
    info: dict


class ScheduledEnv:
    """Row t of the rollout ends env i as `ends[t, i]` says; the actor then sees `actor_obs[t, i]`, the critic zeros."""

    num_envs = NUM_ENVS

    def __init__(self, ends, actor_obs):
        self.ends, self.actor_obs = ends, actor_obs

    def observation_space(self, params):
        box = spaces.Box(-1.0, 1.0, (OBS_DIM,))
        return box, box

    def action_space(self, params):
        return spaces.Box(-1.0, 1.0, (ACTION_DIM,))

    def reset(self, key, params=None):
        obs = jnp.zeros((NUM_ENVS, OBS_DIM))
        info = {"steps": jnp.zeros(NUM_ENVS), "truncation": jnp.zeros(NUM_ENVS)}
        return obs, obs, FakeState(t=jnp.zeros((), dtype=jnp.int32), info=info)

    def step(self, key, state, action, params=None):
        end = self.ends[state.t]
        # Brax style: a truncated row is done as well.
        info = {"steps": state.info["steps"], "truncation": (end == TRUNCATE).astype(jnp.float32)}
        obs = jnp.broadcast_to(self.actor_obs[state.t][:, None], (NUM_ENVS, OBS_DIM))
        next_state = FakeState(t=state.t + 1, info=info)
        return obs, jnp.zeros((NUM_ENVS, OBS_DIM)), next_state, REWARDS[state.t], end != RUN, {}


@functools.lru_cache(maxsize=None)
def _compiled(temperature):
    """Compiled once per temperature (a Python float in the trainer); schedule, observations and lambda are inputs."""

    def mean_target(ends, actor_obs, lmbda):
        cfg = reppo.ReppoConfig(
            lr=3e-4, gamma=0.99, total_time_steps=NUM_ENVS * NUM_STEPS, num_steps=NUM_STEPS,
            lmbda=lmbda, lmbda_min=0.5, num_mini_batches=1, num_envs=NUM_ENVS, num_epochs=1, max_grad_norm=0.5,
            normalize_env=True, polyak=1.0, exploration_noise_min=1.0, exploration_noise_max=1.0,
            exploration_base_envs=0, ent_start=temperature, ent_target_mult=0.5, kl_start=0.01, num_eval=1,
            max_episode_steps=1, critic_hidden_dim=16, actor_hidden_dim=16,
        )  # fmt: skip
        train_fn = reppo.make_train_fn(cfg, ScheduledEnv(ends, actor_obs), log_callback=lambda state, metrics: None)
        _, metrics = train_fn(jax.random.PRNGKey(0), cfg)
        return metrics["train/target_values"][0, 0]  # one evaluation chunk, one seed

    return jax.jit(mean_target)


def _mean_target(ends, temperature=WITH_ENTROPY, lmbda=0.0, actor_obs=None):
    """Mean target for a schedule given per row, or per row and env. With lambda 0 no row depends on a later one."""
    schedule = jnp.array([[row] * NUM_ENVS if isinstance(row, int) else row for row in ends])
    actor_obs = jnp.zeros((NUM_STEPS, NUM_ENVS)) if actor_obs is None else actor_obs
    return float(cast(jax.Array, _compiled(temperature)(schedule, actor_obs, lmbda)))


def _mean_entropy_term(ends, actor_obs=None):
    with_entropy = _mean_target(ends, WITH_ENTROPY, actor_obs=actor_obs)
    return with_entropy - _mean_target(ends, WITHOUT_ENTROPY, actor_obs=actor_obs)


def test_a_terminated_row_before_a_truncated_row_does_not_bootstrap_from_the_next_episode():
    target = _mean_target([TERMINATE, TRUNCATE], WITHOUT_ENTROPY, lmbda=0.95)
    assert target == pytest.approx(MEAN_REWARD, abs=1e-5), "both rows end an episode: each target is its reward"


def test_a_running_row_before_a_truncated_row_bootstraps_from_the_critic_alone():
    # The truncated row's return is cut off, so lambda must not mix it into the row before.
    target = _mean_target([RUN, TRUNCATE], WITHOUT_ENTROPY, lmbda=0.95)
    assert target == pytest.approx(_mean_target([RUN, TRUNCATE], WITHOUT_ENTROPY, lmbda=0.0), abs=1e-5)
    assert abs(target - MEAN_REWARD) > 1e-3, "the running row lost its bootstrap"


def test_the_target_of_a_terminated_row_is_exactly_its_reward():
    all_terminated = _mean_target([TERMINATE, TERMINATE], lmbda=0.95)
    assert all_terminated == pytest.approx(MEAN_REWARD, abs=1e-5), "entropy term or bootstrap in a terminated row"
    # The next row's own share of the mean, measured behind a running row, is all that it may add behind a
    # terminated one.
    for next_row in (RUN, TRUNCATE):
        share = _mean_target([RUN, next_row]) - _mean_target([RUN, TERMINATE])
        target = _mean_target([TERMINATE, next_row])
        assert target == pytest.approx(MEAN_REWARD + share, abs=1e-5), f"next row {next_row} changed a terminated row"


def test_only_termination_removes_the_entropy_term():
    never_ends = _mean_entropy_term([RUN, RUN])
    assert abs(never_ends) > 0.1, "a running row lost its entropy term"
    assert _mean_entropy_term([TRUNCATE, TRUNCATE]) == pytest.approx(never_ends, abs=1e-5), "truncated rows keep it"
    assert _mean_entropy_term([TERMINATE, TERMINATE]) == pytest.approx(0.0, abs=1e-5), "terminated rows have none"


@pytest.mark.parametrize("env", range(NUM_ENVS))
@pytest.mark.parametrize("row", range(NUM_STEPS))
def test_the_one_row_that_does_not_terminate_keeps_its_own_entropy_term(row, env):
    ends = [[TERMINATE] * NUM_ENVS for _ in range(NUM_STEPS)]
    ends[row][env] = RUN

    def entropy_term(odd_env):
        # After this row the actor sees a different observation in one env. Which env it is leaves the observation
        # statistics unchanged, so the choice changes the entropy term of the two envs involved and of no other row.
        actor_obs = jnp.zeros((NUM_STEPS, NUM_ENVS)).at[row, odd_env].set(1.0)
        return _mean_entropy_term(ends, actor_obs)

    first_other, second_other, _ = (other for other in range(NUM_ENVS) if other != env)
    elsewhere = entropy_term(first_other)
    assert entropy_term(second_other) == pytest.approx(elsewhere, abs=1e-5), "a terminated env's term is in the mean"
    assert abs(entropy_term(env) - elsewhere) > 1e-4, "the running row's own term is not in the mean"


def test_an_entropy_term_that_is_not_finite_stays_out_of_a_terminated_row():
    # Multiplying the term by a zero mask would turn it into NaN.
    assert not math.isfinite(_mean_target([RUN, RUN], NON_FINITE_ENTROPY)), "the term is finite: this tests nothing"
    assert _mean_target([TERMINATE, TERMINATE], NON_FINITE_ENTROPY) == pytest.approx(MEAN_REWARD, abs=1e-5)
