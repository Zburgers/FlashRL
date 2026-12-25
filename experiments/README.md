# Experiments

Each file lists agents, training seeds and the games used for testing.

```bash
flashrl experiment experiments/chrome_v3.json --dry-run    # list the runs
flashrl experiment experiments/chrome_v3.json --workers 3  # run them
flashrl experiment experiments/chrome_v3.json --resume     # skip the finished ones
flashrl analyze runs/chrome-v3 --out reports/chrome_v3.md --publish-data reports
```

- `chrome_v3.json`: the main comparison. PPO and DQN, five seeds each, against three baselines.
- `pixels.json`: the agent that sees only pixels, five seeds.
- `ppo_tuning.json`, `ppo_tuning_2.json`, `ppo_tuning_3.json`: how PPO's settings were chosen, one
  round after another. They use their own test games, so the main comparison's games stay unseen.

A run that is interrupted starts again from the beginning.

## How PPO's settings were chosen

Each run played 40 games. The table shows how many lasted the full 10 minutes.

| Round | Setting | Survived, per training seed |
| --- | --- | --- |
| 1, 1M decisions | first version | 19, 19 |
| | more exploration | 8, 10 |
| | higher jump cost | 22, 12 |
| | both | 12, 8 |
| 2, 1M decisions | start with 10% ducking | 20, 36 |
| | start with 30% ducking | 12, 20 |
| | 10% ducking, shorter view (gamma 0.97) | 12, 12 |
| | 10% ducking, faster and wider network | 22, 26 |
| 3, 3M decisions | 10% ducking | 31, 31, 31 |
| | **10% ducking, faster and wider network** | **31, 37, 30** |
| | the same, with larger batches | 22, 26, 26 |

The bold setting had the highest mean score (10,010 against 9,927 for the next best), which is a
narrow win. A cost for time spent in the air was also tried, with 7 to 19 survivors, and removed.

DQN was not tuned: its first settings were used for the final comparison.

## How the pixel agent's settings were chosen

Short trial runs, scored on 10 selection games per checkpoint. They were run by hand, so there is
no file for them.

| Setting | Decisions | Best score, per seed | Last score, per seed |
| --- | ---: | --- | --- |
| first version | 400,000 | 8,548 and 4,382 | 4,991 and 4,382 |
| doubled learning rate | 400,000 | 5,142 and 7,939 | 660 and 4,221 |
| smaller batches | 400,000 | 8,880 | 6,169 |
| smaller batches, averaged network | 600,000 | 9,923 and 9,944 | 9,525 and 5,797 |
| **the same, with a falling learning rate** | 600,000 | **10,946 and 9,107** | **10,946 and 9,009** |

One more, which learned twice as often, was stopped at 200,000 decisions: it was half as fast and
no better.

## Is our PPO correct?

Stable-Baselines3's PPO, given round 1's first settings and seed 3, survived 19 of 40 games with a
mean score of 7,516. Ours survived 19 of 40 with 7,537. To repeat it:

```bash
pip install stable-baselines3
python scripts/sb3_crosscheck.py --decisions 1000000 --seed 3 --options \
  '{"learning_rate": 0.0003, "hidden": 64, "initial_duck_probability": 0.015}'
```
