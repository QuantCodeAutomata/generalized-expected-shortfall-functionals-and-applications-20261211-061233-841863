# Guide for coding agents

Implements *Generalized Expected-Shortfall Functionals and Applications*: generalized-ES functional and weights, norm characterization, dual norm, 2-D unit balls, and rolling-window anomaly detection on Bitcoin returns and VIX highs. See README.md.

## Layout
- `src/` flat modules; `src/config.py` holds every experiment parameter as a module-level variable (paper value and executed value side by side where they differ).
- `exp/exp1..exp7.py` experiments, run from the repository root as `python -m exp.<name>`; `exp2` and `exp3` accept `--full`.
- `data/data_loader.py` is the only market-data loader (Bitcoin via the QuantX Dataloader REST API, VIX from Yahoo Finance because the index is not entitled there); `data/generate_synthetic.py` is the only generator of synthetic vectors.
- `tests/` all pytest files; `results/` aggregate CSV tables, PNG figures and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`; copy `.env.example` to an uncommitted `.env` with the API keys.
- Tests: `python -m pytest -m "not market_data"` (no keys), `python -m pytest` (needs keys for `market_data` tests).
- Experiments: see README.md; the full paper configuration is `./reproduce.sh` (`--full` for exp2 and exp3).

## Conventions
- Parameters only in `src/config.py`; no sys.path edits; data only through `data/`.
- No raw or date-indexed series are written to the repository; caches go to `/tmp/ges_cache`.
- API keys only in `.env` (never committed).
- Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
