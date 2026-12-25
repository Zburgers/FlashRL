# Model cards

Fifteen trained agents: DQN and PPO, which read the game's state, and a DQN that sees only pixels.
Five training seeds each. They come from [`chrome_v3.json`](../experiments/chrome_v3.json) and
[`pixels.json`](../experiments/pixels.json). The weights are not in this repository. The DQN and
PPO ones are in the
[v3.0.0.dev0 pre-release](https://github.com/Zburgers/FlashRL/releases/tag/v3.0.0.dev0), and the
pixel ones in the
[v3.0.0.dev1 pre-release](https://github.com/Zburgers/FlashRL/releases/tag/v3.0.0.dev1).

## What they share

- **Job:** play `chrome://dino`. Nothing else.
- **Input:** DQN and PPO read 13 numbers from the game (distances, sizes, speed). The pixel agent
  sees only the picture.
- **Output:** run, jump or duck, 20 times a second.
- **Trained on:** Chrome 159, with a controlled clock, on an ordinary CPU.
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

## Pixels

The DQN above with two small convolution layers in front, trained with key presses 0 to 2 frames
late at random. 1 million decisions, 80 to 153 minutes per seed. These tests used the same random
delays, so they are harder than the two tables above.

| Seed | Lasted 10 minutes | Mean score | Kept checkpoint, decisions | File starts with |
| ---: | ---: | ---: | ---: | --- |
| 11 | 67 of 100 | 9,652 | 1,000,448 | `fa64dd784edd` |
| 29 | 76 of 100 | 9,741 | 1,000,448 | `827b4f289100` |
| 47 | 86 of 100 | 10,156 | 1,000,448 | `0d68d43bd056` |
| 71 | 51 of 100 | 8,356 | 800,768 | `8a710df48dc0` |
| 89 | 64 of 100 | 8,962 | 700,416 | `9ab7cb6e7a13` |

**Weakness:** cacti, which caused 123 of its 156 crashes. Three of the five
seeds were at their best when training ended, so longer training may help.

## Late key presses

A real computer does not press every key at exactly the right moment. Here every agent played the
same 100 games with three kinds of delay. One frame is 17 ms. The table shows how many games
lasted 10 minutes. [All numbers](../reports/pixels/late_keys.csv).

| Player | On time | 0 to 2 frames late, at random | Always 2 frames late |
| --- | ---: | ---: | ---: |
| Pixels, seed 11 | 96 of 100 | 67 of 100 | 93 of 100 |
| Pixels, seed 29 | 67 of 100 | 76 of 100 | 16 of 100 |
| Pixels, seed 47 | 88 of 100 | 86 of 100 | 90 of 100 |
| Pixels, seed 71 | 66 of 100 | 51 of 100 | 65 of 100 |
| Pixels, seed 89 | 64 of 100 | 64 of 100 | 63 of 100 |
| **Pixels, all** | **381 of 500** | **344 of 500** | **327 of 500** |
| DQN, seed 11 | 100 of 100 | 71 of 100 | 3 of 100 |
| DQN, seed 29 | 100 of 100 | 97 of 100 | 100 of 100 |
| DQN, seed 47 | 100 of 100 | 69 of 100 | 100 of 100 |
| DQN, seed 71 | 100 of 100 | 89 of 100 | 64 of 100 |
| DQN, seed 89 | 100 of 100 | 33 of 100 | 31 of 100 |
| **DQN, all** | **500 of 500** | **359 of 500** | **298 of 500** |
| PPO, seed 11 | 97 of 100 | 41 of 100 | 14 of 100 |
| PPO, seed 29 | 98 of 100 | 35 of 100 | 10 of 100 |
| PPO, seed 47 | 86 of 100 | 24 of 100 | 7 of 100 |
| PPO, seed 71 | 87 of 100 | 35 of 100 | 31 of 100 |
| PPO, seed 89 | 92 of 100 | 55 of 100 | 56 of 100 |
| **PPO, all** | **460 of 500** | **190 of 500** | **118 of 500** |
| Hand-written rule | 34 of 100 | 15 of 100 | 3 of 100 |

Only the pixel agents practised with late keys. DQN seed 29 is the sturdiest agent that reads the
state. DQN seeds 11 and 89 are perfect on time and poor when keys are late.

## Live, at normal speed

The agents also played in a normal Chrome window at 60 frames a second, with Chrome's own clock and
randomness, and real key presses (`flashrl watch`). Each game had a 10-minute limit. The windows
were on a virtual screen. PPO was not tested live.

### DQN

| Test | Lasted 10 minutes |
| --- | --- |
| All five seeds, one game each, five windows at once | 4 of 5 |
| Seed 47 again, two games, two windows at once | 2 of 2 |

In the first test seed 47 hit a small cactus after 62 seconds. The likely cause is the computer
stalling under five windows, but that game did not record stalls, so it is not proven. In a
simulated test, stalls of 130 ms did cause crashes and shorter ones did not.

### Pixels

Three games per seed, two or three windows at once. [All numbers](../reports/pixels/live.csv).

| Seed | Lasted 10 minutes | Crashed after |
| ---: | ---: | --- |
| 11 | 3 of 3 | |
| 29 | 1 of 3 | 4:59, 4:01 |
| 47 | 2 of 3 | 9:29 |
| 71 | 3 of 3 | |
| 89 | 1 of 3 | 7:11, 8:27 |
