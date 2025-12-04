# SEBI Prospectus Download Guide

This guide explains how to download bond prospectus documents from the SEBI (Securities and Exchange Board of India) website.

## Overview

The download script automatically fetches prospectus documents from SEBI's filing portal:
- **Website**: [SEBI Debt Offer Documents](https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=3&ssid=17&smid=38)
- **Filter**: Debt Offer Document + Final Filed with ROC
- **Output**: PDFs saved to `./data/prospectuses/`

## Usage

### Basic Usage

```bash
# Download first 50 documents
bash scripts/download_sebi.sh
```

### Advanced Usage

```bash
# Customize number of downloads and output directory
python scripts/download_sebi_prospectuses.py \
    --max-downloads 50 \
    --output-dir ./data/prospectuses
```

### Command Line Options

- `--max-downloads`: Maximum number of documents to download (default: 50)
- `--output-dir`: Directory to save PDFs (default: ./data/prospectuses)

## How It Works

1. **Web Scraping**: The script accesses SEBI's listing page with filters:
   - Department: Department of Debt and Hybrid Securities
   - Sub Section: Debt Offer Document
   - Sub Sub Section: Final filed with ROC

2. **Document Discovery**: Parses HTML to find prospectus document links

3. **PDF Extraction**: For each document page:
   - Extracts the PDF download URL
   - Handles various page structures (direct links, iframes, embedded objects)

4. **Download**: Downloads PDFs with:
   - Safe filename generation from document titles
   - Duplicate detection (skips existing files)
   - Progress logging
   - Error handling

## Features

- ✅ **Automatic Filtering**: Only downloads "Debt Offer Document" and "Final Filed with ROC"
- ✅ **Duplicate Prevention**: Skips files that already exist
- ✅ **Safe Filenames**: Sanitizes document titles to create valid filenames
- ✅ **Progress Tracking**: Shows download progress and statistics
- ✅ **Error Handling**: Continues downloading even if some files fail
- ✅ **Respectful**: Includes delays between requests

## Example Output

```
==========================================
SEBI Prospectus Downloader
==========================================

Downloading prospectus documents from SEBI website...
Filter: Debt Offer Document + Final Filed with ROC

INFO - Starting download of up to 50 prospectus documents...
INFO - Output directory: ./data/prospectuses
INFO - Fetching page 1 from SEBI website...
INFO - Found 25 documents on page 1
INFO - [1/25] Processing: EDELWEISS FINANCIAL SERVICES LIMITED – Draft Prospectus
INFO - ✓ Downloaded: Nov_21_2025_EDELWEISS_FINANCIAL_SERVICES_LIMITED_Draft_Prospectus.pdf (2,345,678 bytes)
...
INFO - Download complete!
INFO - Successfully downloaded: 50 documents
INFO - Saved to: ./data/prospectuses
```

## Troubleshooting

### Issue: "No documents found"
**Possible causes**:
- SEBI website structure may have changed
- Network connectivity issues
- Website may require different authentication

**Solution**: Check the SEBI website manually to verify the URL structure

### Issue: "Could not find PDF URL"
**Possible causes**:
- Document page structure changed
- PDF is embedded differently
- Document may not be available

**Solution**: The script will try to use the document URL directly. Check manually if needed.

### Issue: "Downloaded file is very small"
**Possible causes**:
- File is not actually a PDF
- Download was incomplete
- Error page was downloaded instead

**Solution**: The script automatically removes invalid files. Check the SEBI website manually.

### Issue: Network timeouts
**Solution**: 
- Check internet connection
- SEBI website may be slow - the script includes delays
- Try running again (it will skip already-downloaded files)

## Manual Download Alternative

If the automated script doesn't work, you can manually download from:
1. Visit: https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=3&ssid=17&smid=38
2. Set filters:
   - Department: Department of Debt and Hybrid Securities
   - Sub Section: Debt Offer Document
   - Sub Sub Section: Final filed with ROC
3. Click on document links to download PDFs
4. Save PDFs to `./data/prospectuses/` with descriptive filenames

## Next Steps

After downloading:

1. **Update Master Sheet**:
   ```bash
   python scripts/update_master_sheet.py
   ```

2. **Extract Text and Tables**:
   ```bash
   bash scripts/run_extraction.sh
   ```

3. **Continue with Pipeline**:
   - Feature extraction
   - Model training
   - Evaluation

## Notes

- The script respects website structure and includes delays between requests
- Downloaded files are validated (size check) before saving
- Filenames are sanitized to be filesystem-safe
- The script can be run multiple times safely (skips duplicates)

