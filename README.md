# Generalized Expected-Shortfall Functionals and Applications — replication

Paper: *Generalized Expected-Shortfall Functionals and Applications* (title as given by the paper; the paper is the sole reference for all definitions, equation and section numbers used below).

The repository implements the generalized-ES functional `<<x>>_alpha^g` on R^n (Definition 2.1, Proposition 2.2), the norm characterization (Theorem 3.1, Corollaries 3.2-3.3), the dual norm (Lemma 3.4, Proposition 3.5, Corollary 3.6, Proposition 3.7), the two-dimensional unit balls of Figure 1 (Proposition 3.8, Example 3.9), and the rolling-window anomaly detector of Section 4 applied to Bitcoin returns (Sections 4.1-4.2, Figures 2-3, Table 1) and VIX daily highs (Section 4.3, Figure 4).

## Layout
- `src/` library modules (`ges.py` functional and weights, `norm_checks.py` norm axioms, `dual.py` dual norm, `anomaly.py` detectors, `report.py`, `config.py` all parameters).
- `exp/` one script per experiment (`exp1` ... `exp7`).
- `data/data_loader.py` Bitcoin bars (QuantX Dataloader) and VIX highs (Yahoo Finance); `data/generate_synthetic.py` synthetic vectors for exp1-exp3.
- `tests/` pytest suite; `results/` aggregate tables, figures and `RESULTS.md`.

## Setup
```
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY (Bitcoin bars only)
```

## Usage
```
python -m pytest -m "not market_data"   # unit tests, no API keys needed
python -m pytest                        # also the market-data slice tests
python -m exp.exp1                      # Definition 2.1 / Prop. 2.2 / Example 2.1 / Prop. 2.3
python -m exp.exp2 [--full]             # Theorem 3.1, Corollaries 3.2-3.3
python -m exp.exp3 [--full]             # Lemma 3.4, Prop. 3.5, Cor. 3.6 (--full: 2000 LPs per configuration)
python -m exp.exp4                      # Figure 1, Example 3.9
python -m exp.exp5                      # Section 4.1, Figure 2 (Bitcoin)
python -m exp.exp6                      # Section 4.2, Figure 3, Table 1
python -m exp.exp7                      # Section 4.3, Figure 4 (VIX)
./reproduce.sh                          # everything, full configuration
```
Experiments write aggregate tables and `.png` figures to `results/`. Downloaded bars are cached outside the repository (`/tmp/ges_cache`).
Runtimes (4 CPUs): exp1, exp4-exp7 under a minute each on cached data, exp2 a few minutes, exp3 `--full` about 12 minutes.
