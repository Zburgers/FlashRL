# Model cards

Ten trained agents: DQN and PPO, five training seeds each. They come from
[`chrome_v3.json`](../experiments/chrome_v3.json). The weights are not in this repository.

## What they share

- **Job:** play `chrome://dino`. Nothing else.
- **Input:** 13 numbers read from the game (distances, sizes, speed), not pixels.
- **Output:** run, jump or duck, 20 times a second.
- **Trained on:** Chrome 159.0.8154.60, with a controlled clock, on an ordinary CPU.
- **Kept checkpoint:** the best of the checkpoints saved during training, chosen on 20 separate
  games.
- **Tested on:** 100 unseen games each. A game stops after 10 minutes, a score of 11,088.

## DQN

Double DQN with a dueling network and 3-step returns. Two hidden layers of 128, then 128 in each
of the two heads. 1 million decisions, about 30 minutes per seed.

| Seed | Lasted 10 minutes | Mean score | Kept checkpoint, decisions | File starts with |
| ---: | ---: | ---: | ---: | --- |
| 11 | 100 of 100 | 11,088 | 500,736 | `855fd17321f5` |
| 29 | 100 of 100 | 11,088 | 200,704 | `16bba6c24165` |
| 47 | 100 of 100 | 11,088 | 100,352 | `738910eced67` |
| 71 | 100 of 100 | 11,088 | 100,352 | `012921a082b3` |
| 89 | 100 of 100 | 11,088 | 100,352 | `f02efdbba167` |

**Weakness:** training is unstable. Later checkpoints of the same run can be much worse, so
`last.pt` should not be used.

## PPO

Two hidden layers of 128. 3 million decisions, 21 to 30 minutes per seed.

| Seed | Lasted 10 minutes | Mean score | Kept checkpoint, decisions | File starts with |
| ---: | ---: | ---: | ---: | --- |
| 11 | 97 of 100 | 10,777 | 2,203,648 | `881586849374` |
| 29 | 98 of 100 | 10,879 | 802,816 | `b70c2e67713b` |
| 47 | 86 of 100 | 10,383 | 2,605,056 | `50d4224d937c` |
| 71 | 87 of 100 | 10,564 | 2,105,344 | `6cee348aa9cf` |
| 89 | 92 of 100 | 10,801 | 1,507,328 | `444312804179` |

**Weakness:** mid-height birds, which caused 35 of its 40 crashes.

## Late key presses

Training gives every key press at exactly the right moment. A real computer does not. With the
controlled clock, each DQN agent played 12 games in which every key was late by the same amount.
One frame is 17 ms.

| DQN seed | On time | 1 frame late | 2 frames late |
| ---: | ---: | ---: | ---: |
| 11 | 12 of 12 | 9 | 0 |
| 29 | 12 of 12 | 12 | 12 |
| 47 | 12 of 12 | 12 | 12 |
| 71 | 12 of 12 | 11 | 9 |
| 89 | 12 of 12 | 6 | 7 |

Seeds 29 and 47 coped with everything tried here. Training with random delays should make the
others as sturdy, but has not been tried.

## Live, at normal speed

The DQN agents also played in a normal Chrome window at 60 frames a second, with Chrome's own
clock and randomness, and real key presses (`flashrl watch`). Each game had a 10-minute limit.

| Test | Lasted 10 minutes |
| --- | --- |
| All five seeds, one game each, five windows at once | 4 of 5 |
| Seed 47 again, two games, two windows at once | 2 of 2 |

In the first test seed 47 hit a small cactus after 62 seconds. The likely cause is the computer
stalling under five windows, but that game did not record stalls, so it is not proven. In a
simulated test, stalls of 130 ms did cause crashes and shorter ones did not. The windows were on a
virtual screen. PPO was not tested live.
