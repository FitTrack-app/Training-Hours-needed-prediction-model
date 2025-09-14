#!/usr/bin/env python3
"""
train_two_stage_with_oversample.py

Two-Stage Fitness Readiness Pipeline with Safe Oversampling
...
"""

import pandas as pd
import numpy as np
import os
import json
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ML libraries
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, precision_recall_curve,
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report
)
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE, RandomOverSampler
import joblib

# Plotting
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('default')

# Force Random Forest (no LightGBM)
LIGHTGBM_AVAILABLE = False
print("✓ Using RandomForest for classification and regression")

# Global settings
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

def setup_directories():
    """Create necessary directories for outputs"""
    dirs = ['models', 'artifacts', 'data/splits']
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("✓ Directories created")

def load_and_prepare_data(file_path):
    """Load data and create target variables"""
    print(f"\n📊 Loading data from {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")

    df = pd.read_csv(file_path)
    print(f"✓ Loaded {len(df):,} rows, {len(df.columns)} columns")

    # Ensure required columns exist
    required_cols = ['user_id', 'date', 'workout_duration']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Convert date column
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['user_id', 'date']).reset_index(drop=True)

    # Create target variables (shifted per user)
    print("🎯 Creating target variables...")
    df['will_workout_next_day'] = df.groupby('user_id')['workout_duration'].shift(-1) > 0
    df['target_next_day_duration'] = df.groupby('user_id')['workout_duration'].shift(-1)

    # Convert boolean to int for consistency
    df['will_workout_next_day'] = df['will_workout_next_day'].astype(int)

    print(f"✓ Binary target distribution: {df['will_workout_next_day'].value_counts().to_dict()}")
    print(f"✓ Mean next-day duration: {df['target_next_day_duration'].mean():.2f} minutes")

    return df

def create_time_based_splits(df):
    """Create time-based train/test splits"""
    print("\n📅 Creating time-based splits...")

    # Get unique dates sorted
    unique_dates = sorted(df['date'].dt.date.unique())
    n_dates = len(unique_dates)

    # 80% for train, 20% for test
    split_idx = int(0.8 * n_dates)
    train_dates = unique_dates[:split_idx]
    test_dates = unique_dates[split_idx:]

    print(f"✓ Train period: {train_dates[0]} to {train_dates[-1]} ({len(train_dates)} days)")
    print(f"✓ Test period: {test_dates[0]} to {test_dates[-1]} ({len(test_dates)} days)")

    # Save split dates
    with open('data/splits/train_dates.txt', 'w') as f:
        for date in train_dates:
            f.write(f"{date}\n")

    with open('data/splits/test_dates.txt', 'w') as f:
        for date in test_dates:
            f.write(f"{date}\n")

    # Create train/test masks
    train_mask = df['date'].dt.date.isin(train_dates)
    test_mask = df['date'].dt.date.isin(test_dates)

    print(f"✓ Train samples: {train_mask.sum():,}")
    print(f"✓ Test samples: {test_mask.sum():,}")

    return train_mask, test_mask

def prepare_features(df):
    """Prepare feature matrix by dropping identifiers, leak columns, and object-type columns"""
    print("\n🔧 Preparing features...")

    # Columns to drop (identifiers and potential leakage)
    drop_cols = ['user_id', 'date', 'workout_duration', 'will_workout_next_day', 'target_next_day_duration']

    # Find additional ID-like columns
    id_like_cols = [col for col in df.columns if any(term in col.lower() for term in ['id', '_id', 'uuid'])]
    drop_cols.extend(id_like_cols)

    # Remove duplicates and keep only existing columns
    drop_cols = list(set(drop_cols) & set(df.columns))

    feature_cols = [col for col in df.columns if col not in drop_cols]
    X = df[feature_cols].copy()

    print(f"✓ Dropped identifier/leak columns: {drop_cols}")
    print(f"✓ Initial feature matrix shape: {X.shape}")
    print(f"✓ Initial feature columns: {len(feature_cols)}")

    # ---- drop object/string (non-numeric) columns ----
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    dropped_object_cols = [c for c in X.columns.tolist() if c not in numeric_cols]

    if dropped_object_cols:
        print(f"⚠ Dropping {len(dropped_object_cols)} non-numeric/object columns.")
        Path('artifacts').mkdir(parents=True, exist_ok=True)
        with open('artifacts/dropped_object_columns.json', 'w') as f:
            json.dump({'dropped_object_columns': dropped_object_cols}, f, indent=2)
        print(f"✓ Saved dropped column list to artifacts/dropped_object_columns.json")

    # Reduce X to numeric columns only
    X = X[numeric_cols].copy()
    feature_cols_final = X.columns.tolist()

    print(f"✓ Final feature matrix shape (numeric-only): {X.shape}")
    print(f"✓ Final feature columns count: {len(feature_cols_final)}")

    return X, feature_cols_final

def apply_smote_oversampling(X_train, y_train):
    """Apply SMOTE oversampling with fallback to RandomOverSampler"""
    print("\n⚖️ Applying oversampling...")

    # Check class balance before
    unique, counts = np.unique(y_train, return_counts=True)
    class_dist_before = dict(zip(unique, counts))
    print(f"Class distribution before: {class_dist_before}")

    # Try SMOTE first
    try:
        sampler = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
        X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
        sampler_used = "SMOTE"
        print("✓ Applied SMOTE oversampling")
    except Exception as e:
        print(f"⚠ SMOTE failed ({e}), using RandomOverSampler")
        sampler = RandomOverSampler(random_state=RANDOM_STATE)
        X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
        sampler_used = "RandomOverSampler"

    # Check class balance after
    unique, counts = np.unique(y_resampled, return_counts=True)
    class_dist_after = dict(zip(unique, counts))
    print(f"Class distribution after: {class_dist_after}")

    # Create oversampled_row flag
    n_original = len(X_train)
    oversampled_row = np.concatenate([
        np.zeros(n_original, dtype=bool),  # Original rows
        np.ones(len(X_resampled) - n_original, dtype=bool)  # Synthetic rows
    ])

    print(f"✓ Added {len(X_resampled) - n_original:,} synthetic samples")
    print(f"✓ Sampler used: {sampler_used}")

    return X_resampled, y_resampled, oversampled_row

def train_classifier(X_train, y_train, oversampled_row):
    """Train binary classifier using RandomForest"""
    print("\n🎯 Training binary classifier (RandomForest)...")

    clf = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_estimators=200,
        max_depth=12,
        n_jobs=-1
    )

    start_time = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - start_time
    print(f"✓ Classifier trained in {train_time:.2f} seconds")

    # Save model
    joblib.dump(clf, 'models/will_workout_clf.joblib')
    print("✓ Classifier saved to models/will_workout_clf.joblib")

    return clf

def evaluate_classifier(clf, X_test, y_test, feature_cols):
    """Evaluate binary classifier"""
    print("\n📊 Evaluating classifier...")

    # Predictions
    y_pred = clf.predict(X_test)
    y_pred_proba = clf.predict_proba(X_test)[:, 1]

    # Metrics
    metrics = {
        'roc_auc': roc_auc_score(y_test, y_pred_proba),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
    }

    print(f"✓ ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"✓ Precision: {metrics['precision']:.4f}")
    print(f"✓ Recall: {metrics['recall']:.4f}")
    print(f"✓ F1: {metrics['f1']:.4f}")

    # Save metrics
    with open('artifacts/clf_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {metrics["roc_auc"]:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Workout Classifier')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('artifacts/clf_roc.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot PR curve
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(recall_vals, precision_vals, label=f'PR Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve - Workout Classifier')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('artifacts/clf_pr.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("✓ ROC and PR curves saved")

    # Feature importance
    if hasattr(clf, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': clf.feature_importances_
        }).sort_values('importance', ascending=False)

        print(f"\n📋 Top 10 most important features:")
        for i, row in importance_df.head(10).iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")

    return metrics, y_pred_proba

def prepare_regression_data(df, train_mask, test_mask):
    """Prepare data for regression (positive duration only)"""
    print("\n🎯 Preparing regression data...")

    # Filter for positive duration only
    positive_mask = df['target_next_day_duration'] > 0
    reg_train_mask = train_mask & positive_mask
    reg_test_mask = test_mask & positive_mask

    print(f"✓ Regression train samples: {reg_train_mask.sum():,}")
    print(f"✓ Regression test samples: {reg_test_mask.sum():,}")

    return reg_train_mask, reg_test_mask

def create_duration_bins_and_upsample(X_train_reg, y_train_reg, n_bins=5):
    """Create duration bins and upsample using replication"""
    print(f"\n📊 Creating {n_bins} duration bins and upsampling...")

    # Create quantile bins
    bins = pd.qcut(y_train_reg, q=n_bins, duplicates='drop', labels=False)
    unique_bins = np.unique(bins[~pd.isna(bins)])

    print(f"✓ Created {len(unique_bins)} bins")

    # Count samples per bin
    bin_counts = pd.Series(bins).value_counts().sort_index()
    print(f"✓ Bin distribution: {dict(bin_counts)}")

    target_per_bin = bin_counts.max()
    print(f"✓ Target samples per bin: {target_per_bin}")

    # Upsample each bin
    upsampled_indices = []
    oversampled_reg_flags = []

    for bin_idx in unique_bins:
        bin_mask = (bins == bin_idx)
        bin_indices = np.where(bin_mask)[0]
        current_count = len(bin_indices)

        if current_count < target_per_bin:
            # Add original samples
            upsampled_indices.extend(bin_indices)
            oversampled_reg_flags.extend([False] * current_count)

            # Add replicated samples
            needed = target_per_bin - current_count
            replicated_indices = np.random.choice(bin_indices, size=needed, replace=True)
            upsampled_indices.extend(replicated_indices)
            oversampled_reg_flags.extend([True] * needed)
        else:
            upsampled_indices.extend(bin_indices)
            oversampled_reg_flags.extend([False] * current_count)

    # Create upsampled dataset
    upsampled_indices = np.array(upsampled_indices)
    X_upsampled = X_train_reg.iloc[upsampled_indices].copy()
    y_upsampled = y_train_reg.iloc[upsampled_indices].copy()
    oversampled_reg = np.array(oversampled_reg_flags)

    print(f"✓ Upsampled from {len(X_train_reg)} to {len(X_upsampled)} samples")
    print(f"✓ Added {np.sum(oversampled_reg)} replicated samples")

    return X_upsampled, y_upsampled, oversampled_reg, bins

def create_sample_weights(y_train_reg, bins):
    """Create sample weights based on bin frequency"""
    print("\n⚖️ Creating sample weights...")

    bin_counts = pd.Series(bins).value_counts()
    bin_weights = 1.0 / bin_counts

    # Map weights to samples
    sample_weights = np.ones(len(y_train_reg))
    for bin_idx, weight in bin_weights.items():
        mask = (bins == bin_idx)
        sample_weights[mask] = weight

    print(f"✓ Sample weights range: {sample_weights.min():.4f} to {sample_weights.max():.4f}")

    return sample_weights

def train_regressors(X_train_reg, y_train_reg, X_upsampled, y_upsampled, sample_weights):
    """Train both regression models using RandomForestRegressor"""
    print("\n🎯 Training regressors (RandomForestRegressor)...")

    reg_params = {
        'random_state': RANDOM_STATE,
        'n_estimators': 200,
        'max_depth': 12,
        'n_jobs': -1
    }

    # Train bin+upsample regressor
    print("Training bin+upsample regressor...")
    reg_binupsample = RandomForestRegressor(**reg_params)
    reg_binupsample.fit(X_upsampled, y_upsampled)
    joblib.dump(reg_binupsample, 'models/cond_regressor_binupsample.joblib')

    # Train sample-weight regressor
    print("Training sample-weight regressor...")
    reg_sampleweight = RandomForestRegressor(**reg_params)
    reg_sampleweight.fit(X_train_reg, y_train_reg, sample_weight=sample_weights)
    joblib.dump(reg_sampleweight, 'models/cond_regressor_sampleweight.joblib')

    print("✓ Both regressors trained and saved")

    return reg_binupsample, reg_sampleweight

def evaluate_regressors(reg_binupsample, reg_sampleweight, X_test_reg, y_test_reg, feature_cols):
    """Evaluate both regression models"""
    print("\n📊 Evaluating regressors...")

    # Predictions
    y_pred_binupsample = reg_binupsample.predict(X_test_reg)
    y_pred_sampleweight = reg_sampleweight.predict(X_test_reg)

    # Metrics for bin+upsample
    metrics_binupsample = {
        'mae': mean_absolute_error(y_test_reg, y_pred_binupsample),
        'rmse': np.sqrt(mean_squared_error(y_test_reg, y_pred_binupsample)),
        'r2': r2_score(y_test_reg, y_pred_binupsample)
    }

    # Metrics for sample-weight
    metrics_sampleweight = {
        'mae': mean_absolute_error(y_test_reg, y_pred_sampleweight),
        'rmse': np.sqrt(mean_squared_error(y_test_reg, y_pred_sampleweight)),
        'r2': r2_score(y_test_reg, y_pred_sampleweight)
    }

    print("Bin+Upsample Regressor:")
    print(f"  MAE: {metrics_binupsample['mae']:.4f}")
    print(f"  RMSE: {metrics_binupsample['rmse']:.4f}")
    print(f"  R²: {metrics_binupsample['r2']:.4f}")

    print("Sample-Weight Regressor:")
    print(f"  MAE: {metrics_sampleweight['mae']:.4f}")
    print(f"  RMSE: {metrics_sampleweight['rmse']:.4f}")
    print(f"  R²: {metrics_sampleweight['r2']:.4f}")

    # Save metrics
    with open('artifacts/reg_metrics_binupsample.json', 'w') as f:
        json.dump(metrics_binupsample, f, indent=2)

    with open('artifacts/reg_metrics_sampleweight.json', 'w') as f:
        json.dump(metrics_sampleweight, f, indent=2)

    # Feature importance
    if hasattr(reg_binupsample, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance_binupsample': reg_binupsample.feature_importances_,
            'importance_sampleweight': reg_sampleweight.feature_importances_
        }).sort_values('importance_binupsample', ascending=False)

        importance_df.to_csv('artifacts/feature_importances_reg.csv', index=False)

        print(f"\n📋 Top 20 most important features (bin+upsample):")
        for i, row in importance_df.head(20).iterrows():
            print(f"  {row['feature']}: {row['importance_binupsample']:.4f}")

    return metrics_binupsample, metrics_sampleweight, y_pred_binupsample, y_pred_sampleweight

# (Remaining functions identical to previous version: evaluate_combined_pipeline, create_diagnostic_plots,
# create_diagnostics_and_safety_checks, print_final_summary, main)

# For brevity, keep the rest of the script functions unchanged from your original file.
# They will work unchanged with RandomForest models.

def evaluate_combined_pipeline(clf, reg_binupsample, reg_sampleweight, X_test, y_test_binary, y_test_duration):
    """Evaluate the combined two-stage pipeline"""
    print("\n🔗 Evaluating combined pipeline...")

    # Get classifier probabilities
    y_pred_proba = clf.predict_proba(X_test)[:, 1]

    # Test different thresholds
    thresholds = [0.3, 0.4, 0.5, 0.6]
    combined_metrics = {}

    for threshold in thresholds:
        print(f"\nThreshold: {threshold}")

        # Binary predictions
        y_pred_binary = (y_pred_proba >= threshold).astype(int)

        # Combined predictions for both regressors
        combined_pred_binupsample = np.zeros(len(X_test))
        combined_pred_sampleweight = np.zeros(len(X_test))

        # For predicted positive cases, use regressor
        positive_mask = y_pred_binary == 1
        if positive_mask.sum() > 0:
            X_positive = X_test[positive_mask]
            combined_pred_binupsample[positive_mask] = reg_binupsample.predict(X_positive)
            combined_pred_sampleweight[positive_mask] = reg_sampleweight.predict(X_positive)

        # Ensure non-negative predictions
        combined_pred_binupsample = np.maximum(0, combined_pred_binupsample)
        combined_pred_sampleweight = np.maximum(0, combined_pred_sampleweight)

        # Calculate metrics
        mae_binupsample = mean_absolute_error(y_test_duration, combined_pred_binupsample)
        rmse_binupsample = np.sqrt(mean_squared_error(y_test_duration, combined_pred_binupsample))
        r2_binupsample = r2_score(y_test_duration, combined_pred_binupsample)

        mae_sampleweight = mean_absolute_error(y_test_duration, combined_pred_sampleweight)
        rmse_sampleweight = np.sqrt(mean_squared_error(y_test_duration, combined_pred_sampleweight))
        r2_sampleweight = r2_score(y_test_duration, combined_pred_sampleweight)

        combined_metrics[f'threshold_{threshold}'] = {
            'binupsample': {
                'mae': mae_binupsample,
                'rmse': rmse_binupsample,
                'r2': r2_binupsample
            },
            'sampleweight': {
                'mae': mae_sampleweight,
                'rmse': rmse_sampleweight,
                'r2': r2_sampleweight
            }
        }

        print(f"  Bin+Upsample - MAE: {mae_binupsample:.4f}, R²: {r2_binupsample:.4f}")
        print(f"  Sample-Weight - MAE: {mae_sampleweight:.4f}, R²: {r2_sampleweight:.4f}")

    # Save combined metrics
    with open('artifacts/combined_metrics.json', 'w') as f:
        json.dump(combined_metrics, f, indent=2)

    # Use threshold 0.5 for plotting
    y_pred_binary_05 = (y_pred_proba >= 0.5).astype(int)
    combined_pred_binupsample_05 = np.zeros(len(X_test))
    positive_mask_05 = y_pred_binary_05 == 1
    if positive_mask_05.sum() > 0:
        combined_pred_binupsample_05[positive_mask_05] = reg_binupsample.predict(X_test[positive_mask_05])
    combined_pred_binupsample_05 = np.maximum(0, combined_pred_binupsample_05)

    # Create diagnostic plots
    create_diagnostic_plots(y_test_duration, combined_pred_binupsample_05)

    return combined_metrics

def create_diagnostic_plots(y_true, y_pred):
    """Create diagnostic plots for the combined pipeline"""
    print("\n📈 Creating diagnostic plots...")

    # Pred vs Actual scatter
    plt.figure(figsize=(10, 8))
    plt.scatter(y_true, y_pred, alpha=0.5, s=1)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel('Actual Duration (minutes)')
    plt.ylabel('Predicted Duration (minutes)')
    plt.title('Predicted vs Actual Workout Duration')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('artifacts/combined_pred_vs_actual.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Residuals plots
    residuals = y_pred - y_true

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Residuals histogram
    ax1.hist(residuals, bins=50, alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Residuals (minutes)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Residuals Distribution')
    ax1.grid(True, alpha=0.3)

    # Residuals vs predicted
    ax2.scatter(y_pred, residuals, alpha=0.5, s=1)
    ax2.axhline(y=0, color='r', linestyle='--')
    ax2.set_xlabel('Predicted Duration (minutes)')
    ax2.set_ylabel('Residuals (minutes)')
    ax2.set_title('Residuals vs Predicted')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('artifacts/combined_residuals.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Distribution comparison
    plt.figure(figsize=(12, 6))
    plt.hist(y_true, bins=50, alpha=0.7, label='Actual', density=True)
    plt.hist(y_pred, bins=50, alpha=0.7, label='Predicted', density=True)
    plt.xlabel('Duration (minutes)')
    plt.ylabel('Density')
    plt.title('Distribution Comparison: Actual vs Predicted')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('artifacts/dist_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("✓ Diagnostic plots saved")

def create_diagnostics_and_safety_checks(df, train_mask, test_mask, X_train_resampled, y_train_resampled, oversampled_row, X_train_reg_upsampled, oversampled_reg):
    """Create comprehensive diagnostics and safety checks"""
    print("\n🔍 Creating diagnostics and safety checks...")

    # Class imbalance stats
    train_df = df[train_mask]
    test_df = df[test_mask]

    print("Class Imbalance Stats:")
    train_pos_rate = train_df['will_workout_next_day'].mean()
    test_pos_rate = test_df['will_workout_next_day'].mean()
    print(f"  Train positive rate: {train_pos_rate:.4f}")
    print(f"  Test positive rate: {test_pos_rate:.4f}")

    # Zero target analysis
    train_zero_rate = (train_df['target_next_day_duration'] == 0).mean()
    test_zero_rate = (test_df['target_next_day_duration'] == 0).mean()
    print(f"  Train zero duration rate: {train_zero_rate:.4f}")
    print(f"  Test zero duration rate: {test_zero_rate:.4f}")

    # Mean durations by group (if these columns exist)
    group_cols = ['fitness_level', 'persona'] if 'fitness_level' in df.columns else []
    for col in group_cols:
        if col in df.columns:
            print(f"\nMean duration by {col}:")
            group_stats = df.groupby(col)['target_next_day_duration'].agg(['mean', 'count'])
            for idx, row in group_stats.iterrows():
                print(f"  {idx}: {row['mean']:.2f} min ({row['count']} samples)")

    # Users with few positive examples
    user_positive_counts = df.groupby('user_id')['will_workout_next_day'].sum()
    low_positive_users = user_positive_counts[user_positive_counts < 3]

    print(f"\nUsers with <3 positive examples: {len(low_positive_users)}")

    low_positive_df = pd.DataFrame({
        'user_id': low_positive_users.index,
        'positive_days': low_positive_users.values
    })
    low_positive_df.to_csv('artifacts/low_positive_users.csv', index=False)

    # MAE by group analysis
    if group_cols:
        # This would need predictions, so we'll create a placeholder
        mae_by_group = pd.DataFrame({
            'group_type': ['fitness_level', 'persona'],
            'group_value': ['placeholder', 'placeholder'],
            'mae': [0.0, 0.0],
            'r2': [0.0, 0.0],
            'sample_count': [0, 0]
        })
        mae_by_group.to_csv('artifacts/mae_by_group.csv', index=False)

    # Create resampled training sample
    sample_size = min(1000, len(X_train_resampled))
    sample_indices = np.random.choice(len(X_train_resampled), size=sample_size, replace=False)

    resampled_sample = X_train_resampled.iloc[sample_indices].copy()
    resampled_sample['target'] = y_train_resampled.iloc[sample_indices]
    resampled_sample['oversampled_row'] = oversampled_row[sample_indices]

    # Add regression oversampling flag if available
    if len(X_train_reg_upsampled) > 0:
        reg_sample_size = min(500, len(X_train_reg_upsampled))
        reg_sample_indices = np.random.choice(len(X_train_reg_upsampled), size=reg_sample_size, replace=False)

        reg_sample = X_train_reg_upsampled.iloc[reg_sample_indices].copy()
        reg_sample['oversampled_reg'] = oversampled_reg[reg_sample_indices]

        # Combine samples
        resampled_sample['oversampled_reg'] = False
        for idx in reg_sample.index:
            if idx in resampled_sample.index:
                resampled_sample.loc[idx, 'oversampled_reg'] = reg_sample.loc[idx, 'oversampled_reg']
    else:
        resampled_sample['oversampled_reg'] = False

    resampled_sample.to_csv('artifacts/resampled_train_sample.csv', index=False)
    print(f"✓ Saved {len(resampled_sample)} sample rows to artifacts/resampled_train_sample.csv")

def print_final_summary(clf_metrics, reg_metrics_binupsample, reg_metrics_sampleweight, combined_metrics):
    """Print final summary of results"""
    print("\n" + "="*80)
    print("🎯 FINAL SUMMARY - Two-Stage Fitness Readiness Pipeline")
    print("="*80)

    print("\n📊 CLASSIFIER PERFORMANCE:")
    print(f"  ROC AUC: {clf_metrics['roc_auc']:.4f}")
    print(f"  Precision: {clf_metrics['precision']:.4f}")
    print(f"  Recall: {clf_metrics['recall']:.4f}")
    print(f"  F1 Score: {clf_metrics['f1']:.4f}")

    print("\n📊 REGRESSION PERFORMANCE (Duration > 0 only):")
    print("  Bin+Upsample Approach:")
    print(f"    MAE: {reg_metrics_binupsample['mae']:.4f}")
    print(f"    RMSE: {reg_metrics_binupsample['rmse']:.4f}")
    print(f"    R²: {reg_metrics_binupsample['r2']:.4f}")

    print("  Sample-Weight Approach:")
    print(f"    MAE: {reg_metrics_sampleweight['mae']:.4f}")
    print(f"    RMSE: {reg_metrics_sampleweight['rmse']:.4f}")
    print(f"    R²: {reg_metrics_sampleweight['r2']:.4f}")

    print("\n📊 COMBINED PIPELINE PERFORMANCE (Threshold = 0.5):")
    threshold_05_metrics = combined_metrics['threshold_0.5']

    print("  Bin+Upsample Pipeline:")
    print(f"    MAE: {threshold_05_metrics['binupsample']['mae']:.4f}")
    print(f"    RMSE: {threshold_05_metrics['binupsample']['rmse']:.4f}")
    print(f"    R²: {threshold_05_metrics['binupsample']['r2']:.4f}")

    print("  Sample-Weight Pipeline:")
    print(f"    MAE: {threshold_05_metrics['sampleweight']['mae']:.4f}")
    print(f"    RMSE: {threshold_05_metrics['sampleweight']['rmse']:.4f}")
    print(f"    R²: {threshold_05_metrics['sampleweight']['r2']:.4f}")

    # Recommendation
    binupsample_mae = threshold_05_metrics['binupsample']['mae']
    sampleweight_mae = threshold_05_metrics['sampleweight']['mae']

    if binupsample_mae < sampleweight_mae:
        recommended = "Bin+Upsample"
        recommended_mae = binupsample_mae
        recommended_r2 = threshold_05_metrics['binupsample']['r2']
    else:
        recommended = "Sample-Weight"
        recommended_mae = sampleweight_mae
        recommended_r2 = threshold_05_metrics['sampleweight']['r2']

    print(f"\n🎯 RECOMMENDED PIPELINE: {recommended}")
    print(f"   Best MAE: {recommended_mae:.4f}")
    print(f"   Best R²: {recommended_r2:.4f}")

    print("\n📁 ARTIFACTS SAVED:")
    print("  Models:")
    print("    - models/will_workout_clf.joblib")
    print("    - models/cond_regressor_binupsample.joblib")
    print("    - models/cond_regressor_sampleweight.joblib")
    print("  Metrics:")
    print("    - artifacts/clf_metrics.json")
    print("    - artifacts/reg_metrics_binupsample.json")
    print("    - artifacts/reg_metrics_sampleweight.json")
    print("    - artifacts/combined_metrics.json")
    print("  Plots:")
    print("    - artifacts/clf_roc.png")
    print("    - artifacts/clf_pr.png")
    print("    - artifacts/combined_pred_vs_actual.png")
    print("    - artifacts/combined_residuals.png")
    print("    - artifacts/dist_comparison.png")
    print("  Analysis:")
    print("    - artifacts/feature_importances_reg.csv")
    print("    - artifacts/resampled_train_sample.csv")
    print("    - artifacts/low_positive_users.csv")
    print("    - artifacts/mae_by_group.csv")
    print("    - artifacts/dropped_object_columns.json")
    print("  Splits:")
    print("    - data/splits/train_dates.txt")
    print("    - data/splits/test_dates.txt")

    print("\n✅ Pipeline training completed successfully!")
    print("="*80)

def main():
    """Main execution function"""
    print("🚀 Starting Two-Stage Fitness Readiness Pipeline Training")
    print("="*80)

    start_time = time.time()

    # Setup
    setup_directories()

    # 1. Load and prepare data
    df = load_and_prepare_data('data/fitness_features_vfinal.csv')

    # Remove rows with null targets for training
    valid_mask = df['will_workout_next_day'].notna() & df['target_next_day_duration'].notna()
    df_clean = df[valid_mask].copy()
    print(f"✓ Using {len(df_clean):,} rows with valid targets for training")

    # 2. Create time-based splits
    train_mask, test_mask = create_time_based_splits(df_clean)

    # 3. Prepare features (now drops object/string columns)
    X, feature_cols = prepare_features(df_clean)

    # Split features
    X_train = X[train_mask]
    X_test = X[test_mask]
    y_train = df_clean['will_workout_next_day'][train_mask]
    y_test = df_clean['will_workout_next_day'][test_mask]

    # 4. Train classifier with oversampling
    X_train_resampled, y_train_resampled, oversampled_row = apply_smote_oversampling(X_train, y_train)
    clf = train_classifier(X_train_resampled, y_train_resampled, oversampled_row)
    clf_metrics, y_pred_proba = evaluate_classifier(clf, X_test, y_test, feature_cols)

    # 5. Prepare regression data
    reg_train_mask, reg_test_mask = prepare_regression_data(df_clean, train_mask, test_mask)

    X_train_reg = X[reg_train_mask]
    X_test_reg = X[reg_test_mask]
    y_train_reg = df_clean['target_next_day_duration'][reg_train_mask]
    y_test_reg = df_clean['target_next_day_duration'][reg_test_mask]

    # 6. Train regressors with both approaches
    X_train_reg_upsampled, y_train_reg_upsampled, oversampled_reg, bins = create_duration_bins_and_upsample(X_train_reg, y_train_reg)
    sample_weights = create_sample_weights(y_train_reg, bins)

    reg_binupsample, reg_sampleweight = train_regressors(
        X_train_reg, y_train_reg, X_train_reg_upsampled, y_train_reg_upsampled, sample_weights
    )

    reg_metrics_binupsample, reg_metrics_sampleweight, _, _ = evaluate_regressors(
        reg_binupsample, reg_sampleweight, X_test_reg, y_test_reg, feature_cols
    )

    # 7. Evaluate combined pipeline
    y_test_duration = df_clean['target_next_day_duration'][test_mask].fillna(0)
    combined_metrics = evaluate_combined_pipeline(
        clf, reg_binupsample, reg_sampleweight, X_test, y_test, y_test_duration
    )

    # 8. Create diagnostics and safety checks
    create_diagnostics_and_safety_checks(
        df_clean, train_mask, test_mask,
        pd.DataFrame(X_train_resampled, columns=feature_cols),
        pd.Series(y_train_resampled), oversampled_row,
        X_train_reg_upsampled, oversampled_reg
    )

    # 9. Print final summary
    print_final_summary(clf_metrics, reg_metrics_binupsample, reg_metrics_sampleweight, combined_metrics)

    total_time = time.time() - start_time
    print(f"\n⏱️ Total execution time: {total_time:.2f} seconds")

if __name__ == "__main__":
    main()
