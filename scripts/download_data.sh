#!/bin/bash
# Script to download datasets for DrugCLIP pretraining
# Usage: ./scripts/download_data.sh [dataset]
# Options: pubchemstm, moltextnet, tdc-tox, chembl, all (default)

cd "$(dirname "$0")/.."

DATASET=${1:-all}

echo "Downloading dataset: $DATASET"
PYTHONPATH=. python3 drugclip/cli.py data download "$DATASET"
