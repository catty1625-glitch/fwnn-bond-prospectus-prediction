#!/bin/bash
# Extract features from processed prospectuses

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

echo "=========================================="
echo "Feature Engineering Pipeline"
echo "=========================================="
echo ""

python scripts/extract_features.py

if [ $? -ne 0 ]; then
    echo "ERROR: Feature extraction failed."
    exit 1
fi

echo ""
echo "=========================================="
echo "Feature extraction completed!"
echo "=========================================="

