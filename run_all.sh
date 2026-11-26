#!/usr/bin/env bash
# Full pipeline: preprocess -> train -> evaluate -> (phase 2 if the fine-tuned transformer is present) -> tests.
# Run from the phishsense folder.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
(cd src && ../$PY preprocess.py && ../$PY train.py && ../$PY evaluate.py)
if [ -d models/transformer/outputs_transformer/run_B/model ]; then
  (cd src && ../$PY phase2.py && ../$PY phase2_faithfulness.py)
fi
$PY -m pytest -v tests | tee results/test_report.txt
