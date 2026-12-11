#!/usr/bin/env bash
# Runs the tests and every experiment; Section 4 experiments need DATALOADER_API_KEY and MASSIVE_API_KEY in .env.
set -e
python -m pytest -q
python -m exp.exp1
python -m exp.exp2 --full
python -m exp.exp3 --full
python -m exp.exp4
python -m exp.exp5
python -m exp.exp6
python -m exp.exp7
