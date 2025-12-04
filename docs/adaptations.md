# Adaptations from IPO Reference

This document describes the adaptations made from the IPO prediction reference code to the bond prospectus prediction system.

## Key Differences

### 1. Data Source
- **IPO Reference**: Text files (.txt) and JSON financial data
- **Bond Adaptation**: PDF files with automatic text and table extraction

### 2. Feature Engineering
- **Text Features**: Similar TF-IDF + SVD approach, adapted for bond-specific terminology
- **Financial Ratios**: Adapted from IPO metrics (NIM, ROA) to bond-specific ratios:
  - Leverage ratio
  - Interest coverage
  - Current ratio
  - Debt-to-equity
  - EBITDA margin
- **Competitive Lexicon**: Adapted from IPO advantage/disadvantage terms to bond-specific terms (credit rating, collateral, covenants, etc.)

### 3. Model Architecture
- **FWNN Structure**: Maintained the same architecture (Wavelet → Fuzzy → Neural Network)
- **Wavelet Layer**: Simplified implementation using PyWavelets directly (no packet decomposition)
- **Fuzzy Layer**: Maintained Gaussian membership functions with learnable parameters

### 4. Pipeline Structure
- **Master Sheet**: New tracking system for PDF processing status
- **Extraction**: Separate text and table extraction from PDFs
- **Idempotency**: All scripts skip already-processed files

### 5. Target Generation
- **IPO Reference**: Used actual IPO performance data
- **Bond Adaptation**: Synthetic target generation based on financial health scores (seeded, reproducible) when no target column exists

## Code Reuse

### Directly Adapted
- TF-IDF + SVD feature extraction logic
- Sentiment analysis framework (FinBERT optional, lexicon fallback)
- Competitive advantage scoring methodology
- FWNN model architecture principles
- Training loop structure

### Modified
- Financial ratio computation (bond-specific metrics)
- Wavelet implementation (simplified for bond numeric vectors)
- Feature vector construction (includes bond-specific features)
- Lexicon terms (bond-specific advantage/disadvantage terms)

### New Components
- PDF extraction (text and tables)
- Master sheet management
- Table-based financial ratio extraction
- Synthetic target generation for training experiments

## Configuration

The `config.yml` file maintains similar structure to the IPO reference but with bond-specific defaults:
- `use_finbert: false` (runs offline by default)
- Bond-specific financial ratio weights
- Wavelet parameters optimized for bond data

## Testing

Unit tests adapted to test:
- Empty prospectus folder handling (critical requirement)
- Master sheet updates
- PDF extraction (with error handling)
- Feature extraction from text and tables
- Model training and evaluation

