# FlashRL experiment report

Source directory: `runs/chrome-v3`

## Method

Only finalized manifests with held-out per-episode results are included. Scores are averaged within each trained policy first, then independent training-run means are summarized across seeds. The 95% interval is a seeded 10,000-sample percentile bootstrap over those run means.

Training sample cost is indexed by decisions. Learning-curve area uses the same axis, and every published run row carries its manifest path and selected checkpoint SHA-256.

## Held-out results

| Algorithm | Runs | Games | Reached time limit | Mean | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| dueling_double_dqn_n3 | 5 | 500 | 500 | 11088.00 | [11088.00, 11088.00] |
| noop | 1 | 100 | 0 | 40.00 | [40.00, 40.00] |
| ppo | 5 | 500 | 460 | 10680.90 | [10502.72, 10827.59] |
| random | 1 | 100 | 0 | 43.60 | [43.60, 43.60] |
| rule | 1 | 100 | 34 | 7582.72 | [7582.72, 7582.72] |

## Baseline comparisons

- `dueling_double_dqn_n3` beats noop: 11088.00 vs 40.00 (+11048.00, +27620.0%).
- `dueling_double_dqn_n3` beats random: 11088.00 vs 43.60 (+11044.40, +25331.2%).
- `dueling_double_dqn_n3` beats rule: 11088.00 vs 7582.72 (+3505.28, +46.2%).

Confidence intervals above resample independent training-run means. A baseline point inside the learned interval is not evidence of a reliable learned-policy advantage over that baseline.

## Failure taxonomy

Ending reasons across all held-out episodes for the selected learned configuration:

| Ending reason | Count | Rate |
| --- | ---: | ---: |
| time_limit | 500 | 100.0% |

## Representative learned runs

- **Median:** `dqn-seed47` (mean 11088.00, seed 47, checkpoint `738910eced67`).
- **Best:** `dqn-seed89` (mean 11088.00, seed 89, checkpoint `f02efdbba167`).

Episode scores are averaged within each trained policy before independent training-run means are summarized. Learning AUC uses decisions on the x-axis. Checkpoint and manifest identities below make every value traceable.

## Run provenance

| Run | Seed | Mean | Decisions | Checkpoint SHA-256 | Manifest SHA-256 / path |
| --- | ---: | ---: | ---: | --- | --- |
| dqn-seed11 | 11 | 11088.00 | 1000448 | `855fd17321f5` | `11a0376efddc` / `runs/chrome-v3/dqn-seed11/manifest.json` |
| dqn-seed29 | 29 | 11088.00 | 1000448 | `16bba6c24165` | `828afb2eab50` / `runs/chrome-v3/dqn-seed29/manifest.json` |
| dqn-seed47 | 47 | 11088.00 | 1000448 | `738910eced67` | `554103a252d9` / `runs/chrome-v3/dqn-seed47/manifest.json` |
| dqn-seed71 | 71 | 11088.00 | 1000448 | `012921a082b3` | `edaa586ae424` / `runs/chrome-v3/dqn-seed71/manifest.json` |
| dqn-seed89 | 89 | 11088.00 | 1000448 | `f02efdbba167` | `71497732fe10` / `runs/chrome-v3/dqn-seed89/manifest.json` |
| noop-baseline | 0 | 40.00 | 0 | `` | `0f141f22fb11` / `runs/chrome-v3/noop-baseline/manifest.json` |
| ppo-seed11 | 11 | 10777.43 | 3006464 | `881586849374` | `43d485a8e183` / `runs/chrome-v3/ppo-seed11/manifest.json` |
| ppo-seed29 | 29 | 10879.49 | 3006464 | `b70c2e67713b` | `f157f5e45aeb` / `runs/chrome-v3/ppo-seed29/manifest.json` |
| ppo-seed47 | 47 | 10383.01 | 3006464 | `50d4224d937c` | `fb456087b2ae` / `runs/chrome-v3/ppo-seed47/manifest.json` |
| ppo-seed71 | 71 | 10563.80 | 3006464 | `6cee348aa9cf` | `bde0b7e64929` / `runs/chrome-v3/ppo-seed71/manifest.json` |
| ppo-seed89 | 89 | 10800.77 | 3006464 | `444312804179` | `92ef797478c1` / `runs/chrome-v3/ppo-seed89/manifest.json` |
| random-baseline | 0 | 43.60 | 0 | `` | `482f3dd5fa2a` / `runs/chrome-v3/random-baseline/manifest.json` |
| rule-baseline | 0 | 7582.72 | 0 | `` | `ef429a6602b4` / `runs/chrome-v3/rule-baseline/manifest.json` |
