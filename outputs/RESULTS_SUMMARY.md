# Bond Prospectus Prediction - Results Summary

## Pipeline Execution Summary

### Data Processing
- **Total PDFs Downloaded**: 5 prospectus documents
- **Successfully Extracted**: 4 documents (1 had incomplete download)
- **Total Pages Processed**: ~2,000+ pages
- **Total Tables Extracted**: ~5,000+ tables

### Documents Processed
1. **KLM AXIVA FINVEST LIMITED** - 582 pages, 837 tables
2. **Muthoot Mercantile Limited** - 701 pages, 1,431 tables
3. **EDELWEISS FINANCIAL SERVICES LIMITED** - 1,114 pages, 493 tables
4. **KOSAMATTAM FINANCE LIMITED** - 618 pages, 2,540 tables

### Feature Extraction
- **Features per Document**: 46-54 features
- **Feature Types**:
  - TF-IDF features (50 components via SVD)
  - Sentiment analysis features
  - Competitive advantage scores
  - Financial ratios from tables
  - Wavelet features

### Model Training Results

#### FWNN (Fuzzy-Wavelet Neural Network)
- **MSE**: 1.1873
- **RMSE**: 1.0896
- **MAE**: 1.0856
- **R²**: -134.1653 (negative R² indicates model performs worse than baseline)

#### Linear Regression (Baseline)
- **MSE**: 0.0093
- **RMSE**: 0.0966
- **MAE**: 0.0789
- **R²**: -0.0620

#### SVM (Baseline)
- **MSE**: 0.0125
- **RMSE**: 0.1118
- **MAE**: 0.0922
- **R²**: -0.4239

### Observations

1. **Data Quality**: Successfully extracted real PDF content (not HTML viewers) with substantial text and table data.

2. **Feature Engineering**: 
   - Fixed spaCy max_length issue (increased to 5M characters)
   - Fixed NumPy numeric type issues
   - Successfully extracted features from all processed documents

3. **Model Performance**:
   - Baseline models (Linear, SVM) show better performance than FWNN on this small dataset
   - Negative R² values indicate the models are not fitting well, likely due to:
     - Small sample size (only 4 documents)
     - Synthetic target values (no real performance data)
     - Need for hyperparameter tuning

4. **Next Steps for Improvement**:
   - Collect more prospectus documents (aim for 50+)
   - Obtain real target values (actual bond performance metrics)
   - Tune FWNN hyperparameters (wavelet levels, fuzzy rules, learning rate)
   - Feature engineering refinement based on domain knowledge

### Files Generated
- `outputs/models/fwnn_model.pth` - Trained FWNN model
- `outputs/models/linear_model.pkl` - Trained Linear Regression model
- `outputs/models/svm_model.pkl` - Trained SVM model
- `outputs/models/scaler.pkl` - Feature scaler
- `outputs/models/training_metrics.json` - Training metrics
- `outputs/predictions/fwnn_predictions.csv` - Predictions for all documents
- `outputs/predictions/evaluation_metrics.json` - Evaluation metrics

### Technical Fixes Applied
1. ✅ Fixed PDF download script to extract actual PDF URLs from SEBI HTML pages
2. ✅ Fixed spaCy max_length error (increased to 5M characters)
3. ✅ Fixed NumPy isnan error (proper type conversion)
4. ✅ Fixed evaluation script array length mismatch

---
*Generated: 2025-12-04*
