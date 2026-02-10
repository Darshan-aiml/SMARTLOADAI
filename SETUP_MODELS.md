# Model Setup Instructions

## Why is the Random Forest model not included?

The Random Forest model file (`models/random_forest.joblib`) is **2.25 GB** in size, which exceeds GitHub's file size limits (even with Git LFS). To keep the repository lightweight and deployable, we've excluded this large file.

## What's Included?

✅ **Cleaned dataset** (`data/cleaned_energy_data.csv`)  
✅ **Linear Regression model** (`models/linear_regression.joblib`)  
✅ **Scaler** (`models/scaler.joblib`)  
✅ **Feature names** (`models/feature_names.joblib`)

## How to Generate the Random Forest Model

### Option 1: Run the Training Script (Recommended)

```bash
# Make sure you're in the project directory
cd SmartLoad-AI

# Activate your virtual environment
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate  # On Windows

# Run the training script
python scripts/train_model.py
```

This will:
- Load the cleaned data
- Train both Linear Regression and Random Forest models
- Save all models to the `models/` directory
- Take approximately 5-10 minutes depending on your hardware

### Option 2: Use the Jupyter Notebook

```bash
# Start Jupyter
jupyter notebook

# Open and run:
notebooks/03_baseline_model.ipynb
```

## For Deployment

### Streamlit Community Cloud / Render / Railway

These platforms will automatically run the training script during deployment if the model is missing. The app is designed to:

1. Check if models exist
2. If not, train them on the fly
3. Cache the trained models for future use

### Docker Deployment

The Dockerfile includes a step to train models if they don't exist:

```dockerfile
# Models will be trained on first run if not present
CMD ["streamlit", "run", "app.py"]
```

## Performance Notes

- **Linear Regression**: Fast training (~1 second), good baseline performance
- **Random Forest**: Slower training (~5-10 minutes), better accuracy

For quick testing, you can use only the Linear Regression model, which is already included!

## Troubleshooting

### "Model file not found" error

Run the training script:
```bash
python scripts/train_model.py
```

### Out of memory during training

Reduce the Random Forest parameters in `scripts/train_model.py`:
```python
# Change from:
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

# To:
rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=2)
```

### Training takes too long

Use a smaller sample of data or reduce `n_estimators` in the Random Forest configuration.
