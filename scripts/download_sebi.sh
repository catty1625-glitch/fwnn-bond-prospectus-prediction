#!/bin/bash
# Download prospectus documents from SEBI website

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

echo "=========================================="
echo "SEBI Prospectus Downloader"
echo "=========================================="
echo ""

# Check if beautifulsoup4 and requests are installed
python -c "import bs4, requests" 2>/dev/null || {
    echo "Installing required packages (beautifulsoup4, requests)..."
    pip install beautifulsoup4 requests lxml
}

echo "Downloading prospectus documents from SEBI website..."
echo "Filter: Debt Offer Document + Final Filed with ROC"
echo ""

python scripts/download_sebi_prospectuses.py --max-downloads 50

if [ $? -ne 0 ]; then
    echo "ERROR: Download failed."
    exit 1
fi

echo ""
echo "=========================================="
echo "Download completed!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Run: python scripts/update_master_sheet.py"
echo "2. Run: bash scripts/run_extraction.sh"

