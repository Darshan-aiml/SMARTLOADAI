"""
Evaluate models and compute R² scores
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def load_data():
    """Load the cleaned energy data"""
    data_path = 'data/cleaned_energy_data.csv'
    data = pd.read_csv(data_path, parse_dates=['Datetime'], index_col='Datetime')
    return data

def prepare_features(data):
    """Prepare features for modeling"""
    df = data.copy()
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['dayofyear'] = df.index.dayofyear
    df['quarter'] = df.index.quarter
    
    target = 'Global_active_power'
    df = df.dropna(subset=[target])
    
    # Feature selection
    features = ['hour', 'dayofweek', 'month', 'dayofyear', 'quarter']
    X = df[features].copy()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target in num_cols:
        num_cols.remove(target)
    for c in num_cols:
        if c not in X.columns:
            X[c] = df[c]
    y = df[target].copy()
    
    return X, y

def evaluate_models():
    """Evaluate all models and compute metrics"""
    print("Loading data...")
    data = load_data()
    
    print("Preparing features...")
    X, y = prepare_features(data)
    
    # Train/test split
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"\nTrain set size: {len(X_train):,}")
    print(f"Test set size: {len(X_test):,}")
    
    # Load models
    models_dir = 'models'
    
    try:
        print("\n" + "="*60)
        print("LINEAR REGRESSION MODEL")
        print("="*60)
        
        lr = joblib.load(os.path.join(models_dir, 'linear_regression.joblib'))
        scaler = joblib.load(os.path.join(models_dir, 'scaler.joblib'))
        
        X_test_scaled = scaler.transform(X_test)
        y_pred_lr = lr.predict(X_test_scaled)
        
        lr_r2 = r2_score(y_test, y_pred_lr)
        lr_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lr))
        lr_mae = mean_absolute_error(y_test, y_pred_lr)
        
        print(f"R² Score:  {lr_r2:.6f}")
        print(f"RMSE:      {lr_rmse:.6f}")
        print(f"MAE:       {lr_mae:.6f}")
        
    except Exception as e:
        print(f"Error loading Linear Regression model: {e}")
    
    try:
        print("\n" + "="*60)
        print("RANDOM FOREST MODEL")
        print("="*60)
        
        rf = joblib.load(os.path.join(models_dir, 'random_forest.joblib'))
        scaler = joblib.load(os.path.join(models_dir, 'scaler.joblib'))
        
        X_test_scaled = scaler.transform(X_test)
        y_pred_rf = rf.predict(X_test_scaled)
        
        rf_r2 = r2_score(y_test, y_pred_rf)
        rf_rmse = np.sqrt(mean_squared_error(y_test, y_pred_rf))
        rf_mae = mean_absolute_error(y_test, y_pred_rf)
        
        print(f"R² Score:  {rf_r2:.6f}")
        print(f"RMSE:      {rf_rmse:.6f}")
        print(f"MAE:       {rf_mae:.6f}")
        
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        print(f"{'Metric':<15} {'Linear Reg':<15} {'Random Forest':<15} {'Improvement':<15}")
        print("-"*60)
        print(f"{'R² Score':<15} {lr_r2:<15.6f} {rf_r2:<15.6f} {((rf_r2-lr_r2)/lr_r2*100):>+14.2f}%")
        print(f"{'RMSE':<15} {lr_rmse:<15.6f} {rf_rmse:<15.6f} {((lr_rmse-rf_rmse)/lr_rmse*100):>+14.2f}%")
        print(f"{'MAE':<15} {lr_mae:<15.6f} {rf_mae:<15.6f} {((lr_mae-rf_mae)/lr_mae*100):>+14.2f}%")
        
    except FileNotFoundError:
        print("\nRandom Forest model not found!")
        print("Run 'python scripts/train_model.py' to train the model.")
    except Exception as e:
        print(f"Error loading Random Forest model: {e}")

if __name__ == "__main__":
    evaluate_models()
