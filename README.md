# FlashRL

[![FlashRL CI](https://github.com/Zburgers/FlashRL/actions/workflows/ci.yml/badge.svg)](https://github.com/Zburgers/FlashRL/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-f1c40f)](LICENSE)

Reinforcement learning on Chrome's own Dino game. Agents train on the real `chrome://dino`, not
on a copy of it.

## Result

Each agent was trained from five different random seeds. Every trained agent then played the same
100 games it had never seen. A game is stopped after 10 minutes, which is a score of 11,088.

| Player | Games | Lasted 10 minutes | Mean score |
| --- | ---: | ---: | ---: |
| **DQN** (Double, Dueling, 3-step) | 500 | **500** | **11,088** |
| **PPO** | 500 | 460 | 10,681 |
| Hand-written rule | 100 | 34 | 7,583 |
| Random | 100 | 0 | 44 |
| Do nothing | 100 | 0 | 40 |

![Checkpoint scores while training](reports/figures/learning_curves.svg)

DQN trained for 1 million decisions per seed and PPO for 3 million. Each of the five DQN agents was
also given one new game with a one-hour limit, and all five survived it.

These agents read the game's state (distances, heights, speed), not its pixels, and the game ran on
a controlled clock rather than in real time. At normal speed in a visible window, with real key
presses, four of the five DQN agents lasted 10 minutes; the fifth crashed after a minute, then
lasted 10 minutes in both of two retries. [Model cards](docs/models.md) · [Full report](reports/chrome_v3.md) ·
[one row per run](reports/chrome_v3_runs.csv)

## Try it

You need Python 3.10 or newer and Google Chrome.

```bash
git clone https://github.com/Zburgers/FlashRL.git
cd FlashRL
python -m venv .venv && source .venv/bin/activate
pip install -e .
flashrl doctor                               # opens the real game once to check it works
flashrl evaluate rule                        # score the hand-written rule
flashrl train dqn --decisions 200000         # train your own agent
flashrl evaluate runs/<run>/best.pt          # score it on 20 games it has never seen
flashrl watch runs/<run>/best.pt             # watch it play in a normal Chrome window
```

Training runs on an ordinary CPU.

## Use the game from Python

```python
from flashrl.envs import ChromeDinoEnv

env = ChromeDinoEnv()            # a standard Gymnasium environment
obs, info = env.reset(seed=1)    # the same seed always gives the same game
obs, reward, terminated, truncated, info = env.step(1)  # 0 run, 1 jump, 2 duck
env.close()
```

`ChromeDino` is the fast interface that training uses. It sends the network to the page and plays
thousands of decisions there before returning.

## Reproduce the results

```bash
flashrl experiment experiments/chrome_v3.json --workers 3
flashrl analyze runs/chrome-v3 --out reports/chrome_v3.md --publish-data reports
```

## Read more

- [How training on the real game works](docs/how-it-works.md)
- [Experiments](experiments/README.md)
- [Why the V2 simulator was removed](docs/history/v2.md)
- [Contributing](CONTRIBUTING.md)

Next step: an agent that sees only pixels.
