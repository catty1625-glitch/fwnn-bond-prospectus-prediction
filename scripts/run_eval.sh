#!/bin/bash
# Evaluate trained models

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

echo "=========================================="
echo "Model Evaluation Pipeline"
echo "=========================================="
echo ""

python scripts/evaluate_model.py

if [ $? -ne 0 ]; then
    echo "ERROR: Model evaluation failed."
    exit 1
fi

echo ""
echo "=========================================="
echo "Evaluation completed!"
echo "=========================================="

