# Runbook: Bond Prospectus Prediction Pipeline

This runbook provides step-by-step instructions for running the complete pipeline.

## Prerequisites

1. **Python Environment**: Python 3.10+ with virtual environment activated
2. **Dependencies**: All packages from `requirements.txt` installed
3. **Prospectus PDFs**: Real bond prospectus PDF files placed in `./data/prospectuses/`

## Step-by-Step Execution

### Step 1: Verify Prospectus Files

```bash
# Check if prospectus directory exists and contains PDFs
ls -la ./data/prospectuses/

# If empty, you'll see:
# "No prospectuses found in ./data/prospectuses/ — please add real prospectus PDFs and re-run."
```

**Important**: The system will exit with an error message if no PDFs are found. Do not create placeholder PDFs.

### Step 2: Update Master Sheet

```bash
# Discover new PDFs and add to master sheet
python scripts/update_master_sheet.py
```

**Expected Output**:
```
INFO - Discovered 5 PDF files
INFO - Added 5 new files to master sheet
INFO - Master sheet summary: 5 total files, 0 processed
```

**If no PDFs found**:
```
ERROR - No prospectuses found in ./data/prospectuses/ — please add real prospectus PDFs and re-run.
```

### Step 3: Extract Text and Tables

```bash
# Extract text and tables from PDFs
bash scripts/run_extraction.sh
```

**Or run directly**:
```bash
python scripts/extract_pdfs.py
```

**Expected Output**:
```
INFO - Processing 5 unprocessed files...
INFO - Processing: company1_prospectus.pdf
INFO - Extracted text saved to ./data/processed/text/company1_prospectus_text.md
INFO - Extracted 3 tables from company1_prospectus.pdf
INFO - ✓ Completed: company1_prospectus.pdf
...
INFO - Extraction pipeline completed!
```

**Output Files**:
- `./data/processed/text/*_text.md` - Extracted text
- `./data/processed/tables/*/table_*.csv` - Extracted tables
- `./data/master_sheet.csv` - Updated with processing status

### Step 4: Extract Features

```bash
# Extract features from processed prospectuses
bash scripts/run_features.sh
```

**Or run directly**:
```bash
python scripts/extract_features.py
```

**Expected Output**:
```
INFO - Extracting features from 5 processed files...
INFO - Processing: company1_prospectus.pdf
INFO - ✓ Extracted 65 features from company1_prospectus.pdf
...
INFO - Saved features matrix: (5, 65) to ./data/processed/features/features_matrix.npy
INFO - Saved feature metadata to ./data/processed/features/features_meta.json
```

**Output Files**:
- `./data/processed/features/features_matrix.npy` - Feature matrix
- `./data/processed/features/features_meta.json` - Feature metadata

### Step 5: Train Models

```bash
# Train FWNN and baseline models
bash scripts/run_train.sh
```

**Or run directly**:
```bash
python scripts/train_model.py
```

**Expected Output**:
```
INFO - Loaded features matrix: (5, 65)
INFO - No target column found. Generating synthetic targets...
INFO - Training FWNN model...
INFO - Epoch 0/100, Train Loss: 0.1234, Val Loss: 0.1456
...
INFO - Saved FWNN model to ./outputs/models/fwnn_model.pth
INFO - Exported fuzzy rules to ./outputs/models/fuzzy_rules.json
INFO - Training baseline models...
INFO - Saved linear model to ./outputs/models/linear_model.pkl
INFO - Saved SVM model to ./outputs/models/svm_model.pkl
INFO - FWNN - MSE: 0.0123, RMSE: 0.1109, R²: 0.8765
INFO - Linear - MSE: 0.0234, RMSE: 0.1529, R²: 0.7654
INFO - SVM - MSE: 0.0198, RMSE: 0.1407, R²: 0.8012
```

**Output Files**:
- `./outputs/models/fwnn_model.pth` - Trained FWNN model
- `./outputs/models/linear_model.pkl` - Linear regression baseline
- `./outputs/models/svm_model.pkl` - SVM baseline
- `./outputs/models/scaler.pkl` - Feature scaler
- `./outputs/models/fuzzy_rules.json` - Exported fuzzy rules
- `./outputs/models/training_metrics.json` - Training metrics

### Step 6: Evaluate Models

```bash
# Evaluate trained models
bash scripts/run_eval.sh
```

**Or run directly**:
```bash
python scripts/evaluate_model.py
```

**Expected Output**:
```
INFO - Loaded features matrix: (5, 65)
INFO - Evaluating FWNN model...
INFO - FWNN Metrics:
INFO -   MSE:  0.0123
INFO -   RMSE: 0.1109
INFO -   MAE:  0.0892
INFO -   R²:   0.8765
INFO - Saved predictions to ./outputs/predictions/fwnn_predictions.csv
INFO - Saved metrics to ./outputs/predictions/evaluation_metrics.json
```

**Output Files**:
- `./outputs/predictions/fwnn_predictions.csv` - Predictions with errors
- `./outputs/predictions/evaluation_metrics.json` - Evaluation metrics

## Complete Pipeline (One Command)

To run the entire pipeline sequentially:

```bash
# Make scripts executable (first time only)
chmod +x scripts/*.sh

# Run complete pipeline
bash scripts/run_extraction.sh && \
bash scripts/run_features.sh && \
bash scripts/run_train.sh && \
bash scripts/run_eval.sh
```

## Troubleshooting

### Issue: "No prospectuses found"
**Solution**: Add real PDF files to `./data/prospectuses/` directory

### Issue: "Master sheet is empty"
**Solution**: Run `python scripts/update_master_sheet.py` first

### Issue: "Features matrix not found"
**Solution**: Run feature extraction: `bash scripts/run_features.sh`

### Issue: "Model not found"
**Solution**: Run training: `bash scripts/run_train.sh`

### Issue: PDF extraction fails
**Check**:
- PDF files are not corrupted
- Sufficient disk space
- pdfplumber/camelot dependencies installed

### Issue: Out of memory during training
**Solution**: 
- Reduce batch size in `config.yml`
- Reduce number of hidden layers
- Process fewer prospectuses

## Idempotency

All scripts are idempotent:
- Already-processed PDFs are skipped
- Master sheet tracks processing status
- Features are recomputed only if needed
- Models can be retrained without re-extraction

## Next Steps

After successful pipeline execution:

1. **Review Predictions**: Check `./outputs/predictions/fwnn_predictions.csv`
2. **Analyze Metrics**: Review `./outputs/predictions/evaluation_metrics.json`
3. **Interpret Rules**: Examine `./outputs/models/fuzzy_rules.json` for interpretability
4. **Add More Data**: Place additional PDFs in `./data/prospectuses/` and re-run

## Notes

- Synthetic targets are generated only when no target column exists in master sheet
- The system does NOT create or modify prospectus PDFs
- All processing is tracked in `master_sheet.csv`
- Feature extraction can take time for large PDFs (be patient)

