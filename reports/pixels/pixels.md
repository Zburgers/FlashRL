# FlashRL experiment report

Source directory: `runs/pixels`

## Method

Only finalized manifests with held-out per-episode results are included. Scores are averaged within each trained policy first, then independent training-run means are summarized across seeds. The 95% interval is a seeded 10,000-sample percentile bootstrap over those run means.

Training sample cost is indexed by decisions. Learning-curve area uses the same axis, and every published run row carries its manifest path and selected checkpoint SHA-256.

## Held-out results

| Algorithm | Runs | Games | Reached time limit | Mean | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| pixel_dueling_double_dqn_n3 | 5 | 500 | 344 | 9373.60 | [8754.50, 9889.33] |

## Failure taxonomy

Ending reasons across all held-out episodes for the selected learned configuration:

| Ending reason | Count | Rate |
| --- | ---: | ---: |
| cactusLarge | 80 | 16.0% |
| cactusSmall | 43 | 8.6% |
| pterodactyl_y100 | 15 | 3.0% |
| pterodactyl_y50 | 3 | 0.6% |
| pterodactyl_y75 | 15 | 3.0% |
| time_limit | 344 | 68.8% |

## Representative learned runs

- **Median:** `pixels-seed11` (mean 9651.97, seed 11, checkpoint `fa64dd784edd`).
- **Best:** `pixels-seed47` (mean 10156.40, seed 47, checkpoint `0d68d43bd056`).

Episode scores are averaged within each trained policy before independent training-run means are summarized. Learning AUC uses decisions on the x-axis. Checkpoint and manifest identities below make every value traceable.

## Run provenance

| Run | Seed | Mean | Decisions | Checkpoint SHA-256 | Manifest SHA-256 / path |
| --- | ---: | ---: | ---: | --- | --- |
| pixels-seed11 | 11 | 9651.97 | 1000448 | `fa64dd784edd` | `5a39a496a01e` / `runs/pixels/pixels-seed11/manifest.json` |
| pixels-seed29 | 29 | 9740.95 | 1000448 | `827b4f289100` | `9f2aa44ab152` / `runs/pixels/pixels-seed29/manifest.json` |
| pixels-seed47 | 47 | 10156.40 | 1000448 | `0d68d43bd056` | `a4599b4f4c2b` / `runs/pixels/pixels-seed47/manifest.json` |
| pixels-seed71 | 71 | 8356.43 | 1000448 | `8a710df48dc0` | `48d0e64b7ff4` / `runs/pixels/pixels-seed71/manifest.json` |
| pixels-seed89 | 89 | 8962.27 | 1000448 | `9ab7cb6e7a13` | `30c324996126` / `runs/pixels/pixels-seed89/manifest.json` |
