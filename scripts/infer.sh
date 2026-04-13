#!/bin/bash
# Script to run DrugCLIP inference
# Usage: ./scripts/infer.sh --goal-text "Design a non-toxic kinase inhibitor..." [--reference-smiles "SMILES"]

cd "$(dirname "$0")/.."

echo "Running DrugCLIP inference..."
USE_TF=0 PYTHONPATH=. python3 drugclip/cli.py infer "$@"
