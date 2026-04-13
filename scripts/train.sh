#!/bin/bash
# Script to run the graph-text alignment training
# Usage: ./scripts/train.sh [--config path/to/config.yaml]

cd "$(dirname "$0")/.."

echo "Starting DrugCLIP training..."
# USE_TF=0 prevents potential TensorFlow import issues with huggingface transformers
USE_TF=0 PYTHONPATH=. python3 drugclip/cli.py train align "$@"
