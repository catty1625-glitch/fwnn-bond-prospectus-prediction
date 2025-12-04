#!/bin/bash
# Extract text and tables from prospectus PDFs

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

echo "=========================================="
echo "Bond Prospectus Extraction Pipeline"
echo "=========================================="
echo ""

# Step 1: Update master sheet
echo "Step 1: Updating master sheet..."
python scripts/update_master_sheet.py

if [ $? -ne 0 ]; then
    echo "ERROR: Master sheet update failed or no prospectuses found."
    exit 1
fi

# Step 2: Run extraction
echo ""
echo "Step 2: Extracting text and tables from PDFs..."
python scripts/extract_pdfs.py

if [ $? -ne 0 ]; then
    echo "ERROR: PDF extraction failed."
    exit 1
fi

echo ""
echo "=========================================="
echo "Extraction completed successfully!"
echo "=========================================="

