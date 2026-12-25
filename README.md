# FlashRL

[![FlashRL CI](https://github.com/Zburgers/FlashRL/actions/workflows/ci.yml/badge.svg)](https://github.com/Zburgers/FlashRL/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-f1c40f)](LICENSE)

Reinforcement learning on Chrome's own Dino game. Agents train on the real `chrome://dino`, not
on a copy of it.

![The dino jumping cacti and birds in a Chrome window](docs/media/pixels.gif)

*An agent that sees only the picture, playing live at normal speed near the end of a 10-minute game.*

## Watch one play

You need Python 3.10 or newer and Google Chrome. Everything runs on an ordinary CPU.

```bash
git clone https://github.com/Zburgers/FlashRL.git
cd FlashRL
python -m venv .venv && source .venv/bin/activate
pip install -e .
curl -LO https://github.com/Zburgers/FlashRL/releases/download/v3.0.0.dev0/dqn-seed29.pt
flashrl watch dqn-seed29.pt
```

That is the sturdiest agent. For the one in the clip, get
[`pixels-seed11.pt`](https://github.com/Zburgers/FlashRL/releases/download/v3.0.0.dev1/pixels-seed11.pt).
All fifteen are described in the [model cards](docs/models.md).

## Results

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

These agents read the game's state (distances, heights, speed), and the game ran on a controlled
clock with perfectly timed key presses. [Full report](reports/chrome_v3.md) ·
[one row per run](reports/chrome_v3_runs.csv)

### Pixels only, and late keys

A third agent sees only the game's picture, shrunk to 80 x 25 grey pixels. It trained with key
presses arriving up to 2 frames (33 ms) late. The table shows how many of the same games lasted 10
minutes when keys are late, with five seeds per agent.

| Player | On time | 0 to 2 frames late, at random | Always 2 frames late |
| --- | ---: | ---: | ---: |
| **Pixels only** | 381 of 500 | 344 of 500 | **327 of 500** |
| DQN | **500 of 500** | **359 of 500** | 298 of 500 |
| PPO | 460 of 500 | 190 of 500 | 118 of 500 |
| Hand-written rule | 34 of 100 | 15 of 100 | 3 of 100 |

DQN and PPO never practised with late keys.

### Live

In a normal Chrome window at normal speed, with real key presses, the pixel agents lasted 10
minutes in [10 of 15 games](reports/pixels/live.csv). DQN lasted 10 minutes in 6 of 7.
[Details](docs/models.md#live-at-normal-speed)

## Train your own

```bash
flashrl doctor                               # opens the real game once to check it works
flashrl evaluate rule                        # score the hand-written rule
flashrl train dqn --decisions 200000         # train your own agent
flashrl train pixels                         # train one that sees only the picture
flashrl evaluate runs/<run>/best.pt          # score it on 20 games it has never seen
flashrl watch runs/<run>/best.pt             # watch it play in a normal Chrome window
```

`flashrl evaluate` tests pixel agents with the random late keys they trained with. Add `--late 0`
for perfectly timed keys.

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

flashrl experiment experiments/pixels.json --workers 3
flashrl analyze runs/pixels --out reports/pixels/pixels.md --publish-data reports/pixels
```

## Read more

- [How training on the real game works](docs/how-it-works.md)
- [Experiments](experiments/README.md)
- [Why the V2 simulator was removed](docs/history/v2.md)
- [Contributing](CONTRIBUTING.md)
