import numpy as np
import pytest
import torch
from torch import nn

from flashrl.agents.dqn.agent import DQN, DQNConfig, td_target
from flashrl.agents.dqn.pixels import PixelAgent, PixelDQNConfig, ViewReplay
from flashrl.agents.dqn.replay import NStepBuffer, ReplayBuffer
from flashrl.agents.policy import page_policy
from flashrl.agents.ppo import PPO, PPOConfig, advantages
from flashrl.envs.chrome import OBS_SIZE, VIEW_SHAPE, Rollout


def fake_rollout(steps, *, terminated=(), truncated=(), seed=0):
    rng = np.random.default_rng(seed)
    flags = np.zeros((2, steps), dtype=bool)
    flags[0, list(terminated)] = True
    flags[1, list(truncated)] = True
    return Rollout(
        obs=rng.random((steps, OBS_SIZE), dtype=np.float32),
        next_obs=rng.random((steps, OBS_SIZE), dtype=np.float32),
        action=rng.integers(0, 3, steps),
        reward=np.ones(steps, dtype=np.float32),
        terminated=flags[0],
        truncated=flags[1],
        score=np.zeros(steps, dtype=np.float32),
        frames=np.zeros(steps, dtype=np.float32),
        cleared=np.zeros(steps, dtype=np.float32),
    )


@pytest.mark.parametrize(("crashed", "expected"), [(True, 2.0), (False, 11.9)])
def test_dqn_target_looks_past_a_time_limit_but_not_a_crash(crashed, expected):
    target = td_target(
        torch.tensor([2.0]), torch.tensor([0.99]), torch.tensor([10.0]), torch.tensor([crashed])
    )
    assert target.item() == pytest.approx(expected)


def test_ppo_advantage_looks_past_a_time_limit_but_not_a_crash():
    values = np.zeros(3, dtype=np.float32)
    future = np.full(3, 10.0, dtype=np.float32)
    crash = advantages(fake_rollout(3, terminated=[1]), values, future, 0.9, 1.0)
    limit = advantages(fake_rollout(3, truncated=[1]), values, future, 0.9, 1.0)
    assert crash == pytest.approx([1 + 9 + 0.9, 1, 10])
    assert limit == pytest.approx([1 + 9 + 0.9 * 10, 10, 10])


def test_dqn_stores_every_decision_once_even_across_rollout_borders():
    agent = DQN(DQNConfig(n_step=3))
    replay, buffer = ReplayBuffer(100), NStepBuffer(3, 0.99)
    agent._remember(replay, buffer, fake_rollout(10, terminated=[4]))
    agent._remember(replay, buffer, fake_rollout(10, terminated=[9], seed=1))
    assert len(replay) == 20


def test_view_replay_rebuilds_stacks_and_returns_across_borders_and_wrapping():
    replay = ViewReplay(2, 60, views=3, n_step=3, gamma=0.5, seed=0)
    pages = [[], []]
    for part in range(5):
        rollouts = []
        for page in range(2):
            ends = {"terminated": [4], "truncated": [8]} if part % 2 else {"terminated": [9]}
            rng = np.random.default_rng(100 + part * 2 + page)
            rollout = fake_rollout(10, seed=part * 2 + page, **ends)._replace(
                views=rng.integers(1, 256, (10, *VIEW_SHAPE), dtype=np.uint8),
                reward=rng.random(10, dtype=np.float32),
            )
            rollouts.append(rollout)
            pages[page] += zip(
                rollout.views, rollout.reward, rollout.terminated, rollout.truncated, rollout.action
            )
        replay.append(rollouts)

    def stack(page, t):
        views = [pages[page][t][0]]
        while len(views) < 3:
            t -= 1
            if pages[page][t][2] or pages[page][t][3]:  # the game before this one ended here
                break
            views.append(pages[page][t][0])
        return np.stack(views + [np.zeros(VIEW_SHAPE, np.uint8)] * (3 - len(views)))

    # Only the newest 30 decisions per page fit, so the storage has wrapped around.
    where = {pages[p][t][0].tobytes(): (p, t) for p in range(2) for t in range(20, 50)}
    obs, action, reward, next_obs, terminated = replay.sample(500)
    assert 300 < len(obs) < 500
    for k in range(len(obs)):
        page, t = where[obs[k, 0].tobytes()]
        assert np.array_equal(obs[k], stack(page, t))
        assert action[k] == pages[page][t][4]
        expected = 0.0
        for ahead in range(3):
            _, value, crashed, limit, _ = pages[page][t + ahead]
            assert not limit
            expected += 0.5**ahead * value
            if crashed:
                break
        assert reward[k] == pytest.approx(expected)
        assert terminated[k] == crashed
        if not crashed:
            assert np.array_equal(next_obs[k], stack(page, t + 3))


def test_pixel_learning_changes_the_network():
    agent = PixelAgent(PixelDQNConfig(batch_size=8))
    replay = agent.make_replay(1, seed=0)
    rollout = fake_rollout(40, terminated=[20])
    agent.store(replay, [rollout._replace(views=np.ones((40, *VIEW_SHAPE), dtype=np.uint8))])
    before = [p.detach().clone() for p in agent.online.parameters()]
    assert np.isfinite(agent._learn(replay))
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.online.parameters()))


@pytest.mark.parametrize("prioritized", [False, True])
def test_dqn_learning_changes_the_network(prioritized):
    from flashrl.agents.dqn.replay import PrioritizedReplayBuffer

    agent = DQN(DQNConfig(batch_size=8))
    replay = (PrioritizedReplayBuffer if prioritized else ReplayBuffer)(100, seed=0)
    agent._remember(replay, NStepBuffer(3, 0.99), fake_rollout(40, terminated=[20]))
    before = [p.detach().clone() for p in agent.online.parameters()]
    assert np.isfinite(agent._learn(replay))
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.online.parameters()))


def test_ppo_learns_which_action_is_rewarded():
    torch.manual_seed(0)
    agent = PPO(PPOConfig(batch_size=64, learning_rate=3e-3))
    base = fake_rollout(512, terminated=range(512))
    rollout = base._replace(reward=(base.action == 2).astype(np.float32))
    for _ in range(10):
        agent.learn([rollout])
    assert (agent.actor(torch.from_numpy(rollout.obs)).argmax(1) == 2).float().mean() > 0.95


def test_ppo_starts_as_a_runner():
    agent = PPO(PPOConfig(initial_jump_probability=0.02, initial_duck_probability=0.1))
    probabilities = torch.softmax(agent.actor(torch.zeros(1, OBS_SIZE)), 1)[0].tolist()
    assert probabilities == pytest.approx([0.88, 0.02, 0.1], abs=0.01)


def test_unsupported_network_is_rejected_instead_of_played_wrongly():
    with pytest.raises(ValueError, match="supports only"):
        page_policy([nn.Linear(2, 2), nn.GELU(), nn.Linear(2, 2)], "greedy")
