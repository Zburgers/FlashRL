# Contributing to FlashRL

You need Google Chrome installed. Tests open their own headless copy of it.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
flashrl doctor
pytest -q
ruff check flashrl scripts tests && ruff format --check flashrl scripts tests
```

- The game's own code decides physics, collisions and score. Do not reimplement them.
- Raise the matching version in `flashrl/schemas.py` when what the agent sees, does or is rewarded
  for changes.
- Keep `terminated` (crashed) and `truncated` (time limit) apart.
- Never tune on the final test games (seeds from 200,000).
- An experiment needs a committed file in `experiments/`, at least three training seeds, the
  baselines, and its failures reported along with its successes.
- `runs/` and checkpoints stay out of Git. Publish them as release files.
