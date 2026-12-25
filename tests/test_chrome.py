"""These tests play Chrome's real game."""

import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from flashrl.agents.dqn.agent import DQN, DQNConfig
from flashrl.agents.dqn.pixels import PixelAgent, PixelDQNConfig, ViewReplay
from flashrl.agents.ppo import PPO, PPOConfig
from flashrl.envs.chrome import ChromeDino, ChromeDinoEnv

TRAINING_START = {"probability": 0.5, "skipIntro": True}


def test_same_seeds_replay_identically_in_any_order_and_browser(chrome):
    seeds = list(range(8))
    first = chrome.evaluate({"kind": "rule"}, seeds, max_frames=6000)
    with ChromeDino(1) as other:
        second = other.evaluate({"kind": "rule"}, seeds[::-1], max_frames=6000)
    assert first == second[::-1]
    assert len({game["trace"] for game in first}) == len(seeds)


def test_training_play_does_not_change_evaluation(chrome):
    before = chrome.evaluate({"kind": "rule"}, [1, 2, 3], max_frames=3000)
    chrome.rollout({"kind": "random"}, 500, seed=4, start=TRAINING_START)
    assert chrome.evaluate({"kind": "rule"}, [1, 2, 3], max_frames=3000) == before


def test_doing_nothing_dies_at_the_first_obstacle_and_the_rule_does_not(chrome):
    idle = chrome.evaluate({"kind": "noop"}, range(10))
    rule = chrome.evaluate({"kind": "rule"}, range(10))
    assert all(game["crashed"] and game["cleared"] == 0 for game in idle)
    assert np.mean([game["score"] for game in rule]) > 50 * np.mean([g["score"] for g in idle])


def test_rollout_is_one_unbroken_stream(chrome):
    for rollout in chrome.rollout({"kind": "random"}, 2000, seed=1, start=TRAINING_START):
        ended = rollout.terminated | rollout.truncated
        assert ended.any()
        assert np.array_equal(rollout.obs[1:][~ended[:-1]], rollout.next_obs[:-1][~ended[:-1]])
        assert (rollout.reward[rollout.terminated] < -0.9).all()
        assert (rollout.reward[~rollout.terminated] > -0.1).all()
        assert np.abs(rollout.obs).max() <= 2


def test_live_game_runs_by_itself_and_takes_real_key_presses(chrome):
    with pytest.raises(RuntimeError, match="live=True"):
        chrome.watch({"kind": "noop"})
    with ChromeDino(live=True) as live:
        idle = live.watch({"kind": "noop"}, seconds=30)
        rule = live.watch({"kind": "rule"}, seconds=10)
    assert idle["crashed"] and idle["cleared"] == 0
    assert rule["cleared"] >= 1 and rule["key_presses"] >= 1


def test_every_live_game_starts_from_zero_even_if_the_last_one_never_ended():
    with ChromeDino(live=True) as live:
        first, second = (live.watch({"kind": "rule"}, seconds=4) for _ in range(2))
    assert not first["crashed"]
    assert second["score"] < 1.5 * first["score"]


def test_time_limit_is_reported_as_truncation(chrome):
    rollout = chrome.rollout({"kind": "noop"}, 200, seed=2, max_frames=30)[0]
    assert rollout.truncated.any()
    assert not (rollout.truncated & rollout.terminated).any()


@pytest.mark.parametrize(
    "agent", [PPO(PPOConfig()), DQN(DQNConfig()), DQN(DQNConfig(dueling=False))]
)
def test_page_plays_exactly_what_the_pytorch_network_would(chrome, agent):
    network = agent.actor if isinstance(agent, PPO) else agent.online
    torch.manual_seed(0)
    for parameter in network.parameters():
        torch.nn.init.normal_(parameter, 0, 0.5)
    rollout = chrome.rollout(agent.policy(), 1000, seed=3, start=TRAINING_START)[0]
    expected = network(torch.from_numpy(rollout.obs.copy())).argmax(1).numpy()
    assert (expected == rollout.action).mean() > 0.995


def test_page_plays_exactly_what_the_pytorch_pixel_network_would(chrome):
    agent = PixelAgent(PixelDQNConfig())
    torch.manual_seed(1)
    for parameter in agent.player.parameters():
        torch.nn.init.normal_(parameter, 0, 0.2)
    replay = ViewReplay(2, 4000, views=3, n_step=3, gamma=0.99, seed=0)
    # Separate rollouts also check that the page remembers earlier views between them.
    parts = [
        chrome.rollout(agent.policy("epsilon", 0.3), 500, seed=5, start=TRAINING_START)
        for _ in range(3)
    ]
    parts.append(chrome.rollout(agent.policy(), 500, seed=5, start=TRAINING_START))
    for rollouts in parts:
        replay.append(rollouts)
    index = np.arange(1500, 2000)
    stacks = replay.stacks(np.zeros(500, dtype=int), index)
    assert stacks[:, 0].max() == 255
    expected = agent.player(torch.from_numpy(stacks)).argmax(1).numpy()
    assert (expected == parts[-1][0].action).mean() > 0.995
    assert len(set(expected)) > 1


def test_the_dino_looks_the_same_wherever_the_intro_left_it():
    agent = PixelAgent(PixelDQNConfig())
    views = []
    for place in (50, 24):
        with ChromeDino(1) as browser:
            browser.call(0, "() => flashrl.reset(1)")
            browser.call(0, "x => { Runner.getInstance().tRex.xInitialPos = x; }", place)
            rollout = browser.rollout(agent.policy("epsilon", 1.0), 40, seed=1)[0]
            views.append(rollout.views[1:, 5:20, :13])  # the dino, above the ground
    assert views[0].max() == 255
    assert (views[0] == views[1]).mean() > 0.97  # clouds may drift past at a different spot


def test_looking_at_the_game_does_not_change_it(chrome):
    blind = chrome.evaluate({"kind": "rule"}, range(4), max_frames=3000)
    assert chrome.evaluate({"kind": "rule", "convs": []}, range(4), max_frames=3000) == blind


def test_late_keys_are_repeatable_and_a_key_later_than_the_decision_never_arrives(chrome):
    late = {"kind": "rule", "late": [0, 2]}
    games = chrome.evaluate(late, range(4))
    assert games == chrome.evaluate(late, range(4))
    assert games != chrome.evaluate({"kind": "rule"}, range(4))
    never = chrome.evaluate({"kind": "rule", "late": [3, 3]}, range(4))
    assert [g["frames"] for g in never] == [
        g["frames"] for g in chrome.evaluate({"kind": "noop"}, range(4))
    ]


def test_gymnasium_environment_follows_the_standard_interface(chrome):
    env = ChromeDinoEnv(render_mode="rgb_array", max_frames=60)
    try:
        check_env(env, skip_render_check=True)
        env.reset(seed=0)
        env.step(1)
        assert env.render().std() > 0
    finally:
        env.close()
