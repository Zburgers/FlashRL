# Changelog

All notable changes are documented here.

## 3.0.0 - 2026-12-25

[The first full release of version 3](https://github.com/Zburgers/FlashRL/releases/tag/v3.0.0),
with all fifteen agents. They play exactly as they did in the pre-releases. V2 checkpoints do not
load.

### Added

- a clip and a way to watch a trained agent at the top of the README;
- [one row per live game](reports/pixels/live.csv) of the pixel agents;
- `flashrl evaluate --help` says that pixel agents are tested with late keys by default.

## 3.0.0.dev1 - 2026-12-25

[Pre-release](https://github.com/Zburgers/FlashRL/releases/tag/v3.0.0.dev1) with the five pixel
agents.

### Added

- an agent that sees only pixels: `flashrl train pixels`;
- key presses that arrive late, in training and with `flashrl evaluate --late`.

### Fixed

- `flashrl watch --games` carried on with the same game when the last one had not ended in a crash.

## 3.0.0.dev0 - 2026-12-24

[Pre-release](https://github.com/Zburgers/FlashRL/releases/tag/v3.0.0.dev0) with the ten DQN and
PPO agents.

### Added

- training, testing and a Gymnasium environment on Chrome's real `chrome://dino`;
- PPO, and DQN rewritten to learn from batches played inside the page;
- a Stable-Baselines3 cross-check;
- `flashrl watch`: an agent plays in a normal Chrome window at normal speed;
- [model cards](docs/models.md).

### Removed

- the Python Dino simulator, its live demo, its reports and its pixel observations. They remain in
  the v2.0.0 release. [Why](docs/history/v2.md).
- `flashrl demo` and `flashrl aggregate`, and continuing a half-finished training run.

## 2.0.0 - 2026-07-28

### Added

- installable `flashrl` package and canonical CLI;
- versioned simulator, observation, action, reward, result, manifest, and
  checkpoint contracts;
- deterministic state, simulator-pixel vision, and hybrid observations;
- independently selectable Double, Dueling, PER, and N-step DQN components;
- atomic best/last checkpoints, deterministic model selection, and continuation;
- exact-frame-budget, multi-seed experiment matrices with safe resume;
- traceable held-out evaluation and run-first aggregation;
- seeded bootstrap analysis, CSV publication data, and SVG figures;
- local live policy laboratory with Q-values and deterministic controls;
- portable instrument-panel GIF recording;
- Python 3.10 through 3.13 CI and installed-wheel qualification;
- MIT license, contribution guide, and structured GitHub templates.

### Changed

- V2 is explicitly simulator-only; misleading browser-labelled paths are gone;
- TD targets bootstrap through time limits but not crashes;
- state observations include bird altitude and use feature-specific bounds;
- state-only simulation lazily skips pixel rendering;
- the recommended agent is evidence-selected Dueling Double DQN with three-step
  returns and uniform replay.

### Removed

- obsolete V1 scripts, duplicate entry points, PPO stub, ChromeDriver, browser
  vendor assets, committed checkpoints, logs, caches, and schema-v1 results.

### Research result

- five independent 120,000-frame policies score 301.90 mean over 500 held-out
  episodes, versus 126.18 random and 284.17 rule.

Historical V1 context remains in [docs/history/v1.md](docs/history/v1.md).

