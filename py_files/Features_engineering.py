#!/usr/bin/env python3
"""
Fitness Data Feature Engineering Script
Creates feature-engineered dataset from fitness_clean.csv with derived metrics,
rolling features, normalization, and robust imputation strategies.
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Union, Any
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class FitnessFeatureEngineer:
    """
    Advanced feature engineering for fitness data including derived metrics,
    rolling features, normalization, and intelligent imputation.
    """
    
    def __init__(self, input_file: str, output_dir: str = "data"):
        self.input_file = input_file
        self.output_dir = Path(output_dir)
        self.artifacts_dir = self.output_dir / "artifacts"
        
        # Ensure directories exist
        self.output_dir.mkdir(exist_ok=True)
        self.artifacts_dir.mkdir(exist_ok=True)
        
        self.df = None
        self.feature_stats = {}
        self.imputation_stats = {}
        
    def load_data(self) -> pd.DataFrame:
        """Load cleaned fitness data."""
        print(f"Loading cleaned data from {self.input_file}...")
        
        try:
            self.df = pd.read_csv(self.input_file, low_memory=False)
            print(f"✓ Loaded {len(self.df):,} rows × {len(self.df.columns)} columns")
            
            # Identify user and date columns for grouping operations
            self.user_col = self._find_user_column()
            self.date_col = self._find_date_column()
            
            if self.user_col:
                print(f"✓ Identified user column: {self.user_col}")
                user_count = self.df[self.user_col].nunique()
                print(f"✓ Found {user_count:,} unique users")
            
            if self.date_col:
                print(f"✓ Identified date column: {self.date_col}")
                self.df[self.date_col] = pd.to_datetime(self.df[self.date_col], errors='coerce')
                date_range = self.df[self.date_col].max() - self.df[self.date_col].min()
                print(f"✓ Date range: {date_range.days} days")
            
            return self.df
            
        except Exception as e:
            raise RuntimeError(f"Failed to load data: {e}")
    
    def _find_user_column(self) -> str:
        """Find user identifier column."""
        user_candidates = [col for col in self.df.columns 
                          if any(keyword in col.lower() 
                                for keyword in ['user', 'id', 'member', 'person'])]
        
        if user_candidates:
            # Prefer columns with 'user' in the name
            user_cols = [col for col in user_candidates if 'user' in col.lower()]
            return user_cols[0] if user_cols else user_candidates[0]
        
        return None
    
    def _find_date_column(self) -> str:
        """Find main date column."""
        date_candidates = [col for col in self.df.columns 
                          if any(keyword in col.lower() 
                                for keyword in ['date']) and 'join' not in col.lower()]
        
        return date_candidates[0] if date_candidates else None
    
    def create_derived_features(self) -> None:
        """Create all derived features as specified."""
        print("\nCreating derived features...")
        
        # 1. Sleep Quality
        self._create_sleep_quality()
        
        # 2. Calorie Balance
        self._create_calorie_balance()
        
        # 3. Estimated 1RM
        self._create_estimated_1rm()
        
        # 4. Workout Volume
        self._create_workout_volume()
        
        # 5. Waist to Height Ratio
        self._create_waist_to_height()
        
        # 6. Muscle Mass Percent
        self._create_muscle_mass_percent()
    
    def _create_sleep_quality(self) -> None:
        """Calculate sleep quality metric."""
        print("  Creating sleep_quality...")
        
        # Find sleep-related columns
        deep_sleep_cols = [col for col in self.df.columns 
                          if 'deep_sleep' in col.lower() and 'minute' in col.lower()]
        rem_sleep_cols = [col for col in self.df.columns 
                         if 'rem_sleep' in col.lower() and 'minute' in col.lower()]
        duration_cols = [col for col in self.df.columns 
                        if 'sleep_duration' in col.lower() and 'minute' in col.lower()]
        
        if deep_sleep_cols and rem_sleep_cols and duration_cols:
            deep_col = deep_sleep_cols[0]
            rem_col = rem_sleep_cols[0]
            duration_col = duration_cols[0]
            
            # Convert to numeric
            self.df[deep_col] = pd.to_numeric(self.df[deep_col], errors='coerce')
            self.df[rem_col] = pd.to_numeric(self.df[rem_col], errors='coerce')
            self.df[duration_col] = pd.to_numeric(self.df[duration_col], errors='coerce')
            
            # Calculate sleep quality
            numerator = (self.df[deep_col].fillna(0) + self.df[rem_col].fillna(0))
            denominator = self.df[duration_col].replace(0, np.nan)
            
            self.df['sleep_quality'] = numerator / denominator
            self.df['sleep_quality'] = self.df['sleep_quality'].clip(0, 1)  # Cap at 100%
            
            valid_count = self.df['sleep_quality'].notna().sum()
            print(f"    ✓ Created sleep_quality for {valid_count:,} records")
        else:
            print(f"    ⚠ Sleep columns not found, creating placeholder")
            self.df['sleep_quality'] = np.nan
    
    def _create_calorie_balance(self) -> None:
        """Calculate calorie balance."""
        print("  Creating calorie_balance...")
        
        # Find calorie columns
        consumed_cols = [col for col in self.df.columns 
                        if 'calorie' in col.lower() and 'consum' in col.lower()]
        burned_cols = [col for col in self.df.columns 
                      if col.lower() == 'calories_burned_total']
        
        if not burned_cols:
            burned_cols = [col for col in self.df.columns 
                          if 'calorie' in col.lower() and 'burn' in col.lower()]
        
        if consumed_cols and burned_cols:
            consumed_col = consumed_cols[0]
            burned_col = burned_cols[0]
            
            # Convert to numeric
            self.df[consumed_col] = pd.to_numeric(self.df[consumed_col], errors='coerce')
            self.df[burned_col] = pd.to_numeric(self.df[burned_col], errors='coerce')
            
            self.df['calorie_balance'] = (self.df[consumed_col].fillna(0) - 
                                        self.df[burned_col].fillna(0))
            
            valid_count = self.df['calorie_balance'].notna().sum()
            print(f"    ✓ Created calorie_balance for {valid_count:,} records")
        else:
            print(f"    ⚠ Calorie columns not found, creating placeholder")
            self.df['calorie_balance'] = np.nan
    
    def _create_estimated_1rm(self) -> None:
        """Calculate estimated 1RM."""
        print("  Creating estimated_1rm...")
        
        # Find weight and reps columns
        weight_cols = [col for col in self.df.columns 
                      if 'weight' in col.lower() and ('kg' in col.lower() or col.endswith('_y'))]
        rep_cols = [col for col in self.df.columns 
                   if 'rep' in col.lower()]
        bodyweight_cols = [col for col in self.df.columns 
                          if 'weight' in col.lower() and 'body' in col.lower()]
        
        # Initialize with NaN
        self.df['estimated_1rm'] = np.nan
        
        if weight_cols and rep_cols:
            weight_col = weight_cols[0]
            rep_col = rep_cols[0]
            
            # Convert to numeric
            self.df[weight_col] = pd.to_numeric(self.df[weight_col], errors='coerce')
            self.df[rep_col] = pd.to_numeric(self.df[rep_col], errors='coerce')
            
            # Calculate 1RM where both weight and reps available
            valid_mask = (self.df[weight_col].notna() & 
                         self.df[rep_col].notna() & 
                         (self.df[weight_col] > 0))
            
            self.df.loc[valid_mask, 'estimated_1rm'] = (
                self.df.loc[valid_mask, weight_col] * 
                (1 + self.df.loc[valid_mask, rep_col] / 30)
            )
            
            calculated_count = valid_mask.sum()
            print(f"    ✓ Calculated 1RM for {calculated_count:,} records")
        
        # Fallback to bodyweight * 0.6 for missing values
        if bodyweight_cols:
            bodyweight_col = bodyweight_cols[0]
            self.df[bodyweight_col] = pd.to_numeric(self.df[bodyweight_col], errors='coerce')
            
            missing_mask = self.df['estimated_1rm'].isna() & self.df[bodyweight_col].notna()
            self.df.loc[missing_mask, 'estimated_1rm'] = self.df.loc[missing_mask, bodyweight_col] * 0.6
            
            fallback_count = missing_mask.sum()
            print(f"    ✓ Used bodyweight fallback for {fallback_count:,} records")
        
        valid_total = self.df['estimated_1rm'].notna().sum()
        print(f"    ✓ Total estimated_1rm records: {valid_total:,}")
    
    def _create_workout_volume(self) -> None:
        """Calculate workout volume."""
        print("  Creating workout_volume...")
        
        # Find workout-related columns
        exercise_cols = [col for col in self.df.columns 
                        if 'exercise' in col.lower() and 'number' in col.lower()]
        set_cols = [col for col in self.df.columns 
                   if 'set' in col.lower()]
        rep_cols = [col for col in self.df.columns 
                   if 'rep' in col.lower()]
        weight_cols = [col for col in self.df.columns 
                      if 'weight' in col.lower() and ('kg' in col.lower() or col.endswith('_y'))]
        
        if exercise_cols and set_cols and rep_cols and weight_cols:
            exercise_col = exercise_cols[0]
            set_col = set_cols[0]
            rep_col = rep_cols[0]
            weight_col = weight_cols[0]
            
            # Convert to numeric
            for col in [exercise_col, set_col, rep_col, weight_col]:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
            
            # Calculate workout volume
            self.df['workout_volume'] = (
                self.df[exercise_col].fillna(1) *
                self.df[set_col].fillna(1) *
                self.df[rep_col].fillna(1) *
                self.df[weight_col].fillna(0)
            )
            
            valid_count = (self.df['workout_volume'] > 0).sum()
            print(f"    ✓ Created workout_volume for {valid_count:,} records")
        else:
            print(f"    ⚠ Workout columns not found, creating placeholder")
            self.df['workout_volume'] = np.nan
    
    def _create_waist_to_height(self) -> None:
        """Calculate waist to height ratio."""
        print("  Creating waist_to_height...")
        
        # Find waist and height columns
        waist_cols = [col for col in self.df.columns 
                     if 'waist' in col.lower()]
        height_cols = [col for col in self.df.columns 
                      if 'height' in col.lower()]
        
        if waist_cols and height_cols:
            waist_col = waist_cols[0]
            height_col = height_cols[0]
            
            # Convert to numeric
            self.df[waist_col] = pd.to_numeric(self.df[waist_col], errors='coerce')
            self.df[height_col] = pd.to_numeric(self.df[height_col], errors='coerce')
            
            # Calculate ratio (ensuring both are in same units)
            self.df['waist_to_height'] = self.df[waist_col] / self.df[height_col]
            
            # Cap reasonable values (waist-to-height should be < 1)
            self.df['waist_to_height'] = self.df['waist_to_height'].clip(0, 1)
            
            valid_count = self.df['waist_to_height'].notna().sum()
            print(f"    ✓ Created waist_to_height for {valid_count:,} records")
        else:
            print(f"    ⚠ Waist/height columns not found, creating placeholder")
            self.df['waist_to_height'] = np.nan
    
    def _create_muscle_mass_percent(self) -> None:
        """Calculate muscle mass percentage."""
        print("  Creating muscle_mass_percent...")
        
        # Find muscle mass and weight columns
        muscle_cols = [col for col in self.df.columns 
                      if 'muscle' in col.lower() and 'mass' in col.lower()]
        weight_cols = [col for col in self.df.columns 
                      if 'weight' in col.lower() and ('measurement' in col.lower() or 'kg' in col.lower())]
        
        if not weight_cols:
            weight_cols = [col for col in self.df.columns 
                          if 'weight' in col.lower()]
        
        if muscle_cols and weight_cols:
            muscle_col = muscle_cols[0]
            weight_col = weight_cols[0]
            
            # Convert to numeric
            self.df[muscle_col] = pd.to_numeric(self.df[muscle_col], errors='coerce')
            self.df[weight_col] = pd.to_numeric(self.df[weight_col], errors='coerce')
            
            # Calculate percentage
            self.df['muscle_mass_percent'] = (self.df[muscle_col] / self.df[weight_col]).clip(0, 1)
            
            valid_count = self.df['muscle_mass_percent'].notna().sum()
            print(f"    ✓ Created muscle_mass_percent for {valid_count:,} records")
        else:
            print(f"    ⚠ Muscle mass/weight columns not found, creating placeholder")
            self.df['muscle_mass_percent'] = np.nan
    
    def create_rolling_features(self) -> None:
        """Create rolling features for specified windows."""
        print("\nCreating rolling features...")
        
        if not self.user_col or not self.date_col:
            print("  ⚠ User or date column not found, skipping rolling features")
            return
        
        # Sort by user and date
        self.df = self.df.sort_values([self.user_col, self.date_col])
        
        # Features to create rolling averages for
        rolling_features = {
            'steps': [col for col in self.df.columns if 'step' in col.lower()],
            'active_minutes': [col for col in self.df.columns 
                             if 'active' in col.lower() and 'minute' in col.lower()],
            'sleep_quality': ['sleep_quality'],
            'calorie_balance': ['calorie_balance'],
            'workout_duration': [col for col in self.df.columns 
                               if 'workout' in col.lower() and 'duration' in col.lower()],
            'workout_volume': ['workout_volume']
        }
        
        windows = [3, 7, 14]
        
        for feature_name, col_candidates in rolling_features.items():
            if not col_candidates or not any(col in self.df.columns for col in col_candidates):
                print(f"    ⚠ No columns found for {feature_name}")
                continue
            
            # Use first available column
            source_col = next(col for col in col_candidates if col in self.df.columns)
            
            # Ensure numeric
            self.df[source_col] = pd.to_numeric(self.df[source_col], errors='coerce')
            
            for window in windows:
                new_col = f"mean_{feature_name}_{window}d"
                
                # Calculate rolling mean per user
                self.df[new_col] = (
                    self.df.groupby(self.user_col)[source_col]
                    .transform(lambda x: x.rolling(window=window, min_periods=1).mean())
                )
                
                valid_count = self.df[new_col].notna().sum()
                print(f"    ✓ Created {new_col} for {valid_count:,} records")
    
    def create_days_since_last_workout(self) -> None:
        """Calculate days since last workout per user."""
        print("\nCreating days_since_last_workout...")
        
        if not self.user_col or not self.date_col:
            print("  ⚠ User or date column not found, skipping")
            return
        
        # Find workout indicator columns
        workout_cols = [col for col in self.df.columns 
                       if 'workout' in col.lower() or 'exercise' in col.lower()]
        
        if not workout_cols:
            print("  ⚠ No workout columns found, creating placeholder")
            self.df['days_since_last_workout'] = np.nan
            return
        
        # Create workout indicator (any workout column > 0)
        workout_indicators = []
        for col in workout_cols[:3]:  # Use first 3 workout columns
            if col in self.df.columns:
                numeric_col = pd.to_numeric(self.df[col], errors='coerce')
                workout_indicators.append(numeric_col > 0)
        
        if workout_indicators:
            # Combine indicators
            had_workout = pd.concat(workout_indicators, axis=1).any(axis=1)
            
            # Calculate days since last workout per user
            self.df['days_since_last_workout'] = np.nan
            
            for user in self.df[self.user_col].unique():
                if pd.isna(user):
                    continue
                    
                user_mask = self.df[self.user_col] == user
                user_data = self.df.loc[user_mask].copy()
                
                if len(user_data) == 0:
                    continue
                
                # Find workout dates for this user
                workout_dates = user_data.loc[had_workout[user_mask], self.date_col]
                
                if len(workout_dates) == 0:
                    # No workouts found
                    self.df.loc[user_mask, 'days_since_last_workout'] = 999
                else:
                    # Calculate days since last workout
                    for idx in user_data.index:
                        current_date = user_data.loc[idx, self.date_col]
                        if pd.notna(current_date):
                            past_workouts = workout_dates[workout_dates <= current_date]
                            if len(past_workouts) > 0:
                                days_since = (current_date - past_workouts.max()).days
                                self.df.loc[idx, 'days_since_last_workout'] = days_since
                            else:
                                self.df.loc[idx, 'days_since_last_workout'] = 999
            
            valid_count = self.df['days_since_last_workout'].notna().sum()
            print(f"  ✓ Created days_since_last_workout for {valid_count:,} records")
    
    def create_normalized_features(self) -> None:
        """Create min-max normalized features for readiness score."""
        print("\nCreating normalized features...")
        
        # Features to normalize for readiness score
        readiness_features = {
            'sleep_quality': 'sleep_quality_norm',
            'calorie_balance': 'calorie_balance_norm',
            'muscle_mass_percent': 'muscle_mass_percent_norm'
        }
        
        # Activity intensity (use best available)
        activity_cols = [col for col in self.df.columns 
                        if any(keyword in col.lower() 
                              for keyword in ['active_minutes', 'active_zone_minutes'])]
        if activity_cols:
            readiness_features[activity_cols[0]] = 'activity_intensity_norm'
        
        # Recent strength volume
        strength_cols = [col for col in self.df.columns 
                        if 'workout_volume' in col.lower() and '7d' in col.lower()]
        if not strength_cols:
            strength_cols = [col for col in self.df.columns 
                           if 'mean_workout_volume_7d' in col.lower()]
        if strength_cols:
            readiness_features[strength_cols[0]] = 'recent_strength_volume_7d_norm'
        
        # Normalize each feature
        for source_col, norm_col in readiness_features.items():
            if source_col not in self.df.columns:
                print(f"    ⚠ Column {source_col} not found, skipping normalization")
                self.df[norm_col] = np.nan
                continue
            
            # Convert to numeric
            self.df[source_col] = pd.to_numeric(self.df[source_col], errors='coerce')
            
            # Min-max normalization
            col_min = self.df[source_col].min()
            col_max = self.df[source_col].max()
            
            if pd.notna(col_min) and pd.notna(col_max) and col_max > col_min:
                self.df[norm_col] = (self.df[source_col] - col_min) / (col_max - col_min)
                valid_count = self.df[norm_col].notna().sum()
                print(f"    ✓ Normalized {source_col} -> {norm_col} for {valid_count:,} records")
                
                # Store normalization parameters
                self.feature_stats[f'{norm_col}_params'] = {
                    'min': float(col_min),
                    'max': float(col_max),
                    'source_column': source_col
                }
            else:
                print(f"    ⚠ Cannot normalize {source_col} (insufficient range)")
                self.df[norm_col] = np.nan
    
    def perform_imputation(self) -> None:
        """Perform intelligent imputation with tracking."""
        print("\nPerforming imputation...")
        
        if not self.user_col:
            print("  ⚠ No user column found, using global imputation only")
        
        # Initialize imputation tracking
        self.df['imputed_fields'] = ''
        imputed_counts = {}
        
        # Separate numeric and categorical columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
        
        # Remove identifier columns from imputation
        exclude_cols = [self.user_col, self.date_col, 'imputed_fields']
        numeric_cols = [col for col in numeric_cols if col not in exclude_cols]
        categorical_cols = [col for col in categorical_cols if col not in exclude_cols]
        
        print(f"  Imputing {len(numeric_cols)} numeric and {len(categorical_cols)} categorical columns")
        
        # Impute numeric columns
        self._impute_numeric_columns(numeric_cols, imputed_counts)
        
        # Impute categorical columns
        self._impute_categorical_columns(categorical_cols, imputed_counts)
        
        # Store imputation statistics
        self.imputation_stats = imputed_counts
        
        # Convert imputed_fields to comma-separated string
        imputed_lists = self.df['imputed_fields'].apply(lambda x: x.split(',') if x else [])
        self.df['imputed_fields'] = imputed_lists.apply(lambda x: ','.join([field for field in x if field]))
        
        print(f"  ✓ Imputation completed")
    
    def _impute_numeric_columns(self, numeric_cols: List[str], imputed_counts: Dict) -> None:
        """Impute numeric columns using per-user then global medians."""
        print("    Processing numeric columns...")
        
        for col in numeric_cols:
            if col not in self.df.columns:
                continue
                
            initial_missing = self.df[col].isnull().sum()
            if initial_missing == 0:
                continue
            
            # Calculate per-user medians
            if self.user_col:
                user_medians = self.df.groupby(self.user_col)[col].median()
                
                # Fill missing values with per-user median
                for user in user_medians.index:
                    if pd.isna(user_medians[user]):
                        continue
                    
                    user_mask = (self.df[self.user_col] == user) & self.df[col].isnull()
                    if user_mask.any():
                        self.df.loc[user_mask, col] = user_medians[user]
                        
                        # Track imputation
                        imputed_mask = user_mask
                        self._add_to_imputed_fields(imputed_mask, col)
            
            # Fill remaining with global median
            remaining_missing = self.df[col].isnull().sum()
            if remaining_missing > 0:
                global_median = self.df[col].median()
                if pd.notna(global_median):
                    global_mask = self.df[col].isnull()
                    self.df.loc[global_mask, col] = global_median
                    self._add_to_imputed_fields(global_mask, col)
                    
                    # Store global median for reference
                    self.feature_stats[f'{col}_global_median'] = float(global_median)
            
            final_missing = self.df[col].isnull().sum()
            imputed_count = initial_missing - final_missing
            imputed_counts[col] = imputed_count
            
            if imputed_count > 0:
                print(f"      ✓ {col}: imputed {imputed_count:,} values")
    
    def _impute_categorical_columns(self, categorical_cols: List[str], imputed_counts: Dict) -> None:
        """Impute categorical columns using forward-fill then 'unknown'."""
        print("    Processing categorical columns...")
        
        for col in categorical_cols:
            if col not in self.df.columns:
                continue
                
            initial_missing = self.df[col].isnull().sum()
            if initial_missing == 0:
                continue
            
            # Forward fill per user
            if self.user_col and self.date_col:
                # Sort by user and date for forward fill
                sort_order = self.df.index.tolist()  # Remember original order
                self.df = self.df.sort_values([self.user_col, self.date_col])
                
                # Forward fill within each user group
                self.df[col] = self.df.groupby(self.user_col)[col].fillna(method='ffill')
                
                # Restore original order
                self.df = self.df.loc[sort_order]
            
            # Fill remaining with 'unknown'
            remaining_missing = self.df[col].isnull().sum()
            if remaining_missing > 0:
                unknown_mask = self.df[col].isnull()
                self.df.loc[unknown_mask, col] = 'unknown'
                self._add_to_imputed_fields(unknown_mask, col)
            
            final_missing = self.df[col].isnull().sum()
            imputed_count = initial_missing - final_missing
            imputed_counts[col] = imputed_count
            
            if imputed_count > 0:
                print(f"      ✓ {col}: imputed {imputed_count:,} values")
    
    def _add_to_imputed_fields(self, mask: pd.Series, column: str) -> None:
        """Add column name to imputed_fields for tracked rows."""
        current_fields = self.df.loc[mask, 'imputed_fields']
        new_fields = current_fields.apply(
            lambda x: f"{x},{column}" if x else column
        )
        self.df.loc[mask, 'imputed_fields'] = new_fields
    
    def save_outputs(self) -> None:
        """Save final dataset and feature statistics."""
        print("\nSaving outputs...")
        
        # Save main dataset
        output_file = self.output_dir / "fitness_features_vfinal.csv"
        self.df.to_csv(output_file, index=False)
        file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
        print(f"✓ Saved {len(self.df):,} rows × {len(self.df.columns)} columns to {output_file}")
        print(f"  File size: {file_size_mb:.1f} MB")
        
        # Save feature statistics
        stats_file = self.artifacts_dir / "feature_stats.json"
        with open(stats_file, 'w') as f:
            json.dump(self.feature_stats, f, indent=2, sort_keys=True)
        print(f"✓ Saved feature statistics to {stats_file}")
    
    def generate_summary(self) -> None:
        """Generate comprehensive summary of feature engineering."""
        print("\n" + "="*60)
        print("FEATURE ENGINEERING SUMMARY")
        print("="*60)
        
        print(f"\nFinal Dataset Shape: {self.df.shape[0]:,} rows × {self.df.shape[1]} columns")
        
        # Show feature categories
        derived_features = ['sleep_quality', 'calorie_balance', 'estimated_1rm', 
                           'workout_volume', 'waist_to_height', 'muscle_mass_percent']
        rolling_features = [col for col in self.df.columns if 'mean_' in col and any(d in col for d in ['3d', '7d', '14d'])]
        normalized_features = [col for col in self.df.columns if col.endswith('_norm')]
        
        print(f"\nFeature Categories:")
        print(f"  Derived features: {len([f for f in derived_features if f in self.df.columns])}")
        print(f"  Rolling features: {len(rolling_features)}")
        print(f"  Normalized features: {len(normalized_features)}")
        
        # Sample rows for random users
        self._show_sample_users()
        
        # Imputation summary
        self._show_imputation_summary()
        
        print("\n" + "="*60)
        print("✅ FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
        print("="*60)
    
    def _show_sample_users(self) -> None:
        """Show sample rows for 5 random users."""
        print(f"\nSample data for 5 random users:")
        
        if not self.user_col or self.df[self.user_col].isnull().all():
            print("  ⚠ No valid user data available for sampling")
            return
        
        # Get 5 random users
        unique_users = self.df[self.user_col].dropna().unique()
        if len(unique_users) == 0:
            print("  ⚠ No users found")
            return
        
        sample_users = np.random.choice(unique_users, size=min(5, len(unique_users)), replace=False)
        
        # Show key columns for these users
        key_cols = [self.user_col, self.date_col, 'sleep_quality', 'calorie_balance', 
                   'estimated_1rm', 'workout_volume', 'days_since_last_workout', 'imputed_fields']
        available_cols = [col for col in key_cols if col and col in self.df.columns]
        
        for user in sample_users:
            user_data = self.df[self.df[self.user_col] == user].head(1)
            if len(user_data) > 0:
                print(f"\n  User {user}:")
                for col in available_cols:
                    value = user_data[col].iloc[0]
                    if pd.isna(value):
                        value = "NaN"
                    elif isinstance(value, float):
                        value = f"{value:.2f}"
                    print(f"    {col}: {value}")
    
    def _show_imputation_summary(self) -> None:
        """Show detailed imputation statistics."""
        print(f"\nImputation Summary:")
        
        if not self.imputation_stats:
            print("  No imputation performed")
            return
        
        # Create summary table
        imputation_data = []
        for col, count in self.imputation_stats.items():
            if count > 0:
                percentage = (count / len(self.df)) * 100
                imputation_data.append({
                    'column': col,
                    'imputed_count': count,
                    'imputed_percentage': f"{percentage:.1f}%"
                })
        
        if imputation_data:
            imputation_df = pd.DataFrame(imputation_data).sort_values('imputed_count', ascending=False)
            print(imputation_df.to_string(index=False))
            
            total_imputed = sum(self.imputation_stats.values())
            print(f"\n  Total imputed values: {total_imputed:,}")
            
            # Show imputed_fields distribution
            imputed_field_counts = self.df['imputed_fields'].apply(
                lambda x: len(x.split(',')) if x else 0
            ).value_counts().sort_index()
            
            print(f"\n  Records by number of imputed fields:")
            for num_fields, count in imputed_field_counts.items():
                if num_fields > 0:
                    print(f"    {num_fields} fields: {count:,} records")
        else:
            print("  No imputation was needed")
    
    def process_all(self) -> None:
        """Execute the complete feature engineering pipeline."""
        print("Starting fitness data feature engineering pipeline...")
        print("="*60)
        
        try:
            # Step 1: Load data
            self.load_data()
            
            # Step 2: Create derived features
            self.create_derived_features()
            
            # Step 3: Create rolling features
            self.create_rolling_features()
            
            # Step 4: Days since last workout
            self.create_days_since_last_workout()
            
            # Step 5: Create normalized features
            self.create_normalized_features()
            
            # Step 6: Perform imputation
            self.perform_imputation()
            
            # Step 7: Save outputs
            self.save_outputs()
            
            # Step 8: Generate summary
            self.generate_summary()
            
        except Exception as e:
            print(f"\n❌ ERROR: {e}")
            raise

def main():
    """Main execution function."""
    # Configuration
    INPUT_FILE = "/kaggle/working/data/fitness_clean.csv"
    OUTPUT_DIR = "data"
    
    # Check if input file exists
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Input file not found: {INPUT_FILE}")
        print("Please ensure the fitness_clean.csv file exists before running this script.")
        print("Run normalize_fitness.py first if needed.")
        return
    
    # Set random seed for reproducible sampling
    np.random.seed(42)
    
    # Initialize and run feature engineer
    engineer = FitnessFeatureEngineer(INPUT_FILE, OUTPUT_DIR)
    engineer.process_all()

if __name__ == "__main__":
    main()