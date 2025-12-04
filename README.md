# FWNN Bond Prospectus Prediction

Enhanced Fuzzy-Wavelet Neural Network framework for bond prospectus performance prediction. This system extracts features from bond prospectus PDFs (text and tables) and uses a differentiable FWNN architecture for interpretable predictions.

## Project Structure

```
FWNN_Bond_Prospectus_Prediction/
├── data/
│   ├── prospectuses/          # Place real prospectus PDFs here
│   ├── processed/
│   │   ├── text/              # Extracted text (markdown)
│   │   ├── tables/            # Extracted tables (CSV)
│   │   └── features/          # Feature matrices and metadata
│   └── master_sheet.csv       # Tracking sheet for processed prospectuses
├── src/
│   ├── data/                  # Data loading and extraction modules
│   ├── features/              # Feature engineering modules
│   └── model/                 # FWNN model architecture
├── scripts/                   # CLI scripts
├── tests/                     # Unit tests
├── notebooks/                 # Jupyter notebooks for exploration
├── outputs/                   # Model outputs, predictions, figures
├── config.yml                 # Configuration file
├── requirements.txt           # Python dependencies
└── Dockerfile                 # Docker configuration
```

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy model (if using)
python -m spacy download en_core_web_sm
```

### 2. Add Prospectus PDFs

You can either:

**Option A: Download from SEBI website (Recommended)**
```bash
# Download first 50 "Debt Offer Document" and "Final Filed with ROC" documents
bash scripts/download_sebi.sh

# Or run directly:
python scripts/download_sebi_prospectuses.py --max-downloads 50
```

This will automatically download prospectus documents from the [SEBI website](https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=3&ssid=17&smid=38) filtered by:
- **Sub Section**: Debt Offer Document
- **Sub Sub Section**: Final filed with ROC

**Option B: Manual Download**
Place real bond prospectus PDF files in `./data/prospectuses/`. The system will automatically discover and process them.

**Important**: The system only processes real PDFs. Do not create placeholder files.

### 3. Run Pipeline

```bash
# Step 1: Update master sheet and extract text/tables
bash scripts/run_extraction.sh

# Step 2: Extract features
bash scripts/run_features.sh

# Step 3: Train model
bash scripts/run_train.sh

# Step 4: Evaluate model
bash scripts/run_eval.sh
```

## Usage

### Download Prospectuses (Optional)

If you want to download prospectuses from SEBI automatically:

```bash
# Download up to 50 documents
bash scripts/download_sebi.sh

# Or customize:
python scripts/download_sebi_prospectuses.py --max-downloads 50 --output-dir ./data/prospectuses
```

The script will:
- Filter for "Debt Offer Document" and "Final Filed with ROC"
- Download PDFs to `./data/prospectuses/`
- Create safe filenames from document titles
- Skip already-downloaded files

### Extraction Pipeline

```bash
# Update master sheet (discovers new PDFs)
python scripts/update_master_sheet.py

# Extract text and tables from PDFs
bash scripts/run_extraction.sh
```

**Note**: If `./data/prospectuses/` is empty, the extraction script will exit with:
```
No prospectuses found in ./data/prospectuses/ — please add real prospectus PDFs and re-run.
```

### Feature Engineering

```bash
bash scripts/run_features.sh
```

This generates:
- `data/processed/features/features_matrix.npy` - Feature matrix
- `data/processed/features/features_meta.json` - Feature metadata

### Training

```bash
bash scripts/run_train.sh
```

Trains the FWNN model and baseline models (Linear Regression, SVM, Traditional NN).

### Evaluation

```bash
bash scripts/run_eval.sh
```

Generates evaluation metrics (MSE, RMSE, R²) and exports fuzzy rules for interpretability.

## Configuration

Edit `config.yml` to customize:

- `use_finbert`: Enable/disable FinBERT (default: false, runs offline)
- `max_tfidf_features`: TF-IDF feature count
- `svd_components`: SVD dimensionality reduction
- `wavelet_type`: Wavelet type for decomposition
- `fuzzy_membership`: Fuzzy membership function type
- Model hyperparameters (learning rate, epochs, etc.)

## Features Extracted

1. **Text Features**:
   - TF-IDF + SVD (reduced dimensionality)
   - FinBERT sentiment (optional, configurable)
   - Lexicon-based sentiment (fallback)
   - Competitive advantage scoring

2. **Table Features**:
   - Financial ratios (leverage, interest coverage, current ratio, debt/equity, EBITDA margin)
   - Composite financial health score

3. **Wavelet Features**:
   - Multi-resolution analysis of numeric vectors from tables

## Model Architecture

The Enhanced FWNN consists of:

1. **Wavelet Layer**: Multi-resolution decomposition using PyWavelets
2. **Fuzzy Layer**: Differentiable Gaussian membership functions with learnable parameters
3. **Neural Network**: Multi-layer architecture with dropout and batch normalization

## Testing

Run unit tests:

```bash
pytest tests/
```

Key test cases:
- Empty prospectus folder handling
- Master sheet updates
- Extraction pipeline
- Feature engineering
- Model training

## Outputs

- **Models**: Saved in `outputs/models/`
- **Predictions**: Saved in `outputs/predictions/`
- **Figures**: Saved in `outputs/figures/`
- **Fuzzy Rules**: Exported for interpretability

## Requirements

- Python 3.10+
- PyTorch
- scikit-learn
- pdfplumber (PDF text extraction)
- camelot-py or tabula-py (table extraction)
- PyWavelets
- pandas, numpy

See `requirements.txt` for complete list.

## Notes

- The system is idempotent: already-processed PDFs are skipped
- Master sheet tracks processing status automatically
- If no target column exists, synthetic targets are generated (seeded, reproducible) for training experiments only
- The system does NOT create or modify prospectus PDFs

## License

Educational and research purposes.

