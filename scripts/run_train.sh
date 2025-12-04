#!/bin/bash
# Train FWNN model

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

echo "=========================================="
echo "Model Training Pipeline"
echo "=========================================="
echo ""

python scripts/train_model.py

if [ $? -ne 0 ]; then
    echo "ERROR: Model training failed."
    exit 1
fi

echo ""
echo "=========================================="
echo "Training completed!"
echo "=========================================="

