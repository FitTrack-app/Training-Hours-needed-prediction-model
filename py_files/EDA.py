"""
Fitness Data Normalization Script (no numeric normalization)

Processes a CSV into cleaned formats and saves a separate non-normalized
subset where specific columns must be non-null. This script keeps
coercion and datetime parsing but DOES NOT perform scaling/normalization.
"""

from pathlib import Path
from typing import List, Dict
import pandas as pd
import numpy as np
import json
import os
import re
import warnings
from datetime import datetime

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


class FitnessDataNormalizer:
    """
    A robust fitness data normalizer that handles CSV loading,
    column normalization, dtype coercion, and exports a non-normalized
    cleaned subset (rows without NaNs in required columns).
    """

    def __init__(self, input_file: str, output_dir: str = "data", dropna_columns: List[str] = None):
        self.input_file = input_file
        self.output_dir = Path(output_dir)
        self.artifacts_dir = self.output_dir / "artifacts"

        # Ensure directories exist
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        self.df: pd.DataFrame = pd.DataFrame()
        self.column_mapping: Dict[str, str] = {}

        # Default columns to require non-null when creating the non-normalized file
        self.dropna_columns = dropna_columns or [
            "duration_minutes", "calories_burned_y", "sets", "reps", "weight_kg_y",
            "number_of_exercises", "intensity_high", "intensity_low",
            "intensity_moderate", "intensity_very_high",
            "workout_type_cardio", "workout_type_cycling", "workout_type_pilates",
            "workout_type_running", "workout_type_strength",
            "workout_type_swimming", "workout_type_weightlifting",
            "workout_type_yoga"
        ]

    def load_data(self) -> pd.DataFrame:
        """Load CSV data with robust parsing."""
        print(f"Loading data from {self.input_file}...")
        try:
            self.df = pd.read_csv(self.input_file, low_memory=False)
            print(f"✓ Loaded {len(self.df):,} rows × {len(self.df.columns)} columns")
            return self.df
        except Exception as e:
            raise RuntimeError(f"Failed to load data: {e}")

    @staticmethod
    def _to_snake_case(name: str) -> str:
        name = str(name).strip()
        name = re.sub(r'[-\s\.]+', '_', name)
        name = re.sub(r'([a-z])([A-Z])', r'\1_\2', name)
        name = re.sub(r'([A-Z])([A-Z][a-z])', r'\1_\2', name)
        name = re.sub(r'[^\w]', '_', name)
        name = re.sub(r'_+', '_', name)
        return name.strip('_').lower()

    def normalize_column_names(self) -> Dict[str, str]:
        """Convert column names to lowercase snake_case and save mapping."""
        print("Normalizing column names...")
        original_cols = list(self.df.columns)
        cleaned_cols = [self._to_snake_case(c) for c in original_cols]

        # Resolve duplicates by suffixing
        seen = {}
        final_cols = []
        for clean in cleaned_cols:
            if clean in seen:
                seen[clean] += 1
                final_cols.append(f"{clean}_{seen[clean]}")
            else:
                seen[clean] = 0
                final_cols.append(clean)

        self.column_mapping = dict(zip(original_cols, final_cols))
        self.df.columns = final_cols

        # Save mapping
        mapping_file = self.artifacts_dir / "columns_mapping.json"
        with open(mapping_file, 'w') as f:
            json.dump(self.column_mapping, f, indent=2, sort_keys=True)

        print(f"✓ Normalized {len(self.column_mapping)} column names")
        print(f"✓ Mapping saved to {mapping_file}")
        return self.column_mapping

    def _is_valid_datetime(self, dt_series: pd.Series, min_year: int = 1990) -> pd.Series:
        """Check if datetime values are valid (not Unix epoch or too old)."""
        if dt_series.dtype == 'object':
            return pd.Series([True] * len(dt_series), index=dt_series.index)
        
        # Check for Unix epoch (1970-01-01) and dates before min_year
        epoch_date = pd.Timestamp('1970-01-01')
        min_date = pd.Timestamp(f'{min_year}-01-01')
        
        valid_mask = (
            dt_series.notna() & 
            (dt_series != epoch_date) & 
            (dt_series >= min_date)
        )
        
        return valid_mask

    def parse_datetime_columns(self) -> None:
        """Parse date and time columns with robust error handling and epoch filtering."""
        print("Parsing datetime columns...")

        datetime_cols = []
        time_cols = []

        for col in self.df.columns:
            col_lower = col.lower()
            
            # Skip binary preference columns that contain 'time' but are actually 1/0 features
            if any(prefix in col_lower for prefix in ['preferred_workout_time_', 'workout_type_', 'intensity_']):
                continue
                
            if any(keyword in col_lower for keyword in ['date', 'time', 'timestamp']):
                if 'bedtime' in col_lower or 'wake_time' in col_lower or 'wake' in col_lower:
                    time_cols.append(col)
                else:
                    datetime_cols.append(col)

        for col in datetime_cols:
            try:
                original_dtype = self.df[col].dtype
                original_non_null = self.df[col].notna().sum()
                
                # Convert to datetime
                self.df[col] = pd.to_datetime(self.df[col], errors='coerce')
                
                # Filter out invalid dates (including Unix epoch)
                valid_mask = self._is_valid_datetime(self.df[col])
                self.df.loc[~valid_mask, col] = pd.NaT
                
                final_non_null = self.df[col].notna().sum()
                filtered_count = original_non_null - final_non_null
                
                if filtered_count > 0:
                    print(f"  ✓ {col}: {final_non_null:,} valid datetimes (was {original_dtype})")
                    print(f"    Filtered out {filtered_count:,} invalid dates (including Unix epoch)")
                else:
                    print(f"  ✓ {col}: {final_non_null:,} valid datetimes (was {original_dtype})")
                    
            except Exception as e:
                print(f"  ⚠ Failed to parse {col}: {e}")

        for col in time_cols:
            try:
                original_dtype = self.df[col].dtype
                original_non_null = self.df[col].notna().sum()
                
                sample = self.df[col].dropna().astype(str)
                if not sample.empty and sample.str.contains(':').any():
                    # For time columns, just parse as time without datetime conversion
                    # to avoid Unix epoch issues
                    try:
                        self.df[col] = pd.to_datetime(self.df[col], errors='coerce').dt.time
                        conversion_type = "time"
                    except:
                        # If time parsing fails, keep as string
                        self.df[col] = self.df[col].astype('string')
                        conversion_type = "string (time format)"
                else:
                    # Parse as datetime and filter invalid dates
                    self.df[col] = pd.to_datetime(self.df[col], errors='coerce')
                    valid_mask = self._is_valid_datetime(self.df[col])
                    self.df.loc[~valid_mask, col] = pd.NaT
                    conversion_type = "datetime"
                
                final_non_null = self.df[col].notna().sum()
                filtered_count = original_non_null - final_non_null
                
                if filtered_count > 0:
                    print(f"  ✓ {col}: {final_non_null:,} valid {conversion_type}s (was {original_dtype})")
                    print(f"    Filtered out {filtered_count:,} invalid dates")
                else:
                    print(f"  ✓ {col}: {final_non_null:,} valid {conversion_type}s (was {original_dtype})")
                    
            except Exception as e:
                print(f"  ⚠ Failed to parse time column {col}: {e}")

    def coerce_data_types(self) -> None:
        """Intelligently coerce columns to appropriate data types (no normalization)."""
        print("Coercing data types...")

        datetime_cols = [col for col in self.df.columns if pd.api.types.is_datetime64_any_dtype(self.df[col])]
        potential_numeric_cols = []
        categorical_cols = []

        for col in self.df.columns:
            if col in datetime_cols:
                continue
            sample_values = self.df[col].dropna().head(1000)
            if len(sample_values) == 0:
                categorical_cols.append(col)
                continue

            sample_str = sample_values.astype(str)
            numeric_pattern_count = sample_str.str.match(r'^-?\d*\.?\d+$').sum()
            numeric_ratio = numeric_pattern_count / len(sample_str)

            col_lower = col.lower()
            if (numeric_ratio > 0.8 or
                    any(keyword in col_lower for keyword in ['calories', 'steps', 'distance', 'weight', 'height', 'bmi', 'heart_rate', 'sleep', 'duration', 'count', 'total', 'avg', 'max', 'min'])):
                potential_numeric_cols.append(col)
            else:
                categorical_cols.append(col)

        for col in potential_numeric_cols:
            try:
                original_dtype = self.df[col].dtype
                original_non_null = self.df[col].notna().sum()
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                new_non_null = self.df[col].notna().sum()
                print(f"  ✓ {col}: {new_non_null:,}/{original_non_null:,} numeric values (was {original_dtype})")
            except Exception as e:
                print(f"  ⚠ Failed to convert {col} to numeric: {e}")

        for col in categorical_cols:
            if self.df[col].dtype == 'object':
                try:
                    original_dtype = self.df[col].dtype
                    self.df[col] = self.df[col].astype('string')
                    non_null_count = self.df[col].notna().sum()
                    print(f"  ✓ {col}: {non_null_count:,} string values (was {original_dtype})")
                except Exception as e:
                    print(f"  ⚠ Failed to convert {col} to string: {e}")

    def create_total_calories_burned(self) -> None:
        """Create calories_burned_total column from available calories_burned columns."""
        print("Creating calories_burned_total column...")
        calories_cols = [col for col in self.df.columns if 'calories_burned' in col.lower() and col.lower() != 'calories_burned_total']

        if len(calories_cols) >= 2:
            col_x, col_y = calories_cols[0], calories_cols[1]
            self.df[col_x] = pd.to_numeric(self.df[col_x], errors='coerce')
            self.df[col_y] = pd.to_numeric(self.df[col_y], errors='coerce')
            self.df['calories_burned_total'] = self.df[col_x].fillna(0) + self.df[col_y].fillna(0)
            non_zero_count = (self.df['calories_burned_total'] > 0).sum()
            print(f"  ✓ Created calories_burned_total from {col_x} + {col_y}")
            print(f"  ✓ {non_zero_count:,} records with calories burned > 0")
        elif len(calories_cols) == 1:
            col = calories_cols[0]
            self.df['calories_burned_total'] = pd.to_numeric(self.df[col], errors='coerce').fillna(0)
            print(f"  ✓ Renamed {col} to calories_burned_total")
        else:
            print("  ⚠ No calories_burned columns found")

    def save_rows_without_nans(self) -> pd.DataFrame:
        """Create/save DataFrame with rows that have no NaNs in self.dropna_columns."""
        print("Creating non-normalized cleaned subset (dropping rows with NaNs)...")
        existing_cols = [c for c in self.dropna_columns if c in self.df.columns]
        missing_cols = set(self.dropna_columns) - set(existing_cols)
        if missing_cols:
            print(f"  ⚠ Warning: these expected columns were not found and will be ignored: {sorted(missing_cols)}")

        df_clean_nonorm = self.df.dropna(subset=existing_cols).copy()
        out_file = self.artifacts_dir / "fitness_clean_nonorm.csv"
        df_clean_nonorm.to_csv(out_file, index=False)
        print(f"  ✓ Saved non-normalized cleaned subset: {out_file} ({len(df_clean_nonorm):,} rows)")
        return df_clean_nonorm

    def generate_summary(self) -> None:
        """Generate data summary including dtypes and missing values."""
        print("\n" + "=" * 60)
        print("DATA SUMMARY")
        print("=" * 60)

        print(f"\nDataset Shape: {self.df.shape[0]:,} rows × {self.df.shape[1]} columns")

        print("\nData Types:")
        dtype_counts = self.df.dtypes.value_counts()
        for dtype, count in dtype_counts.items():
            print(f"  {dtype}: {count} columns")

        print(f"\nFirst 10 rows:")
        with pd.option_context('display.max_columns', 20, 'display.width', 200):
            print(self.df.head(10).to_string())

        print(f"\nMissing Values Summary:")
        missing_summary = []
        for col in self.df.columns:
            missing_count = self.df[col].isnull().sum()
            missing_pct = (missing_count / len(self.df)) * 100
            if missing_count > 0:
                missing_summary.append({'column': col, 'missing_count': missing_count, 'missing_pct': missing_pct})

        if missing_summary:
            missing_df = pd.DataFrame(missing_summary).sort_values('missing_pct', ascending=False)
            print(missing_df.to_string(index=False, formatters={'missing_pct': '{:.1f}%'.format}))
        else:
            print("  No missing values found!")

    def save_clean_data(self) -> None:
        """Save the cleaned dataset (no numeric normalization applied)."""
        output_file = self.output_dir / "fitness_clean.csv"
        print(f"\nSaving cleaned data to {output_file}...")
        try:
            self.df.to_csv(output_file, index=False)
            file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
            print(f"✓ Saved {len(self.df):,} rows × {len(self.df.columns)} columns")
            print(f"✓ File size: {file_size_mb:.1f} MB")
        except Exception as e:
            raise RuntimeError(f"Failed to save clean data: {e}")

    def process_all(self) -> None:
        """Execute the complete pipeline (no scaling/normalization applied)."""
        print("Starting fitness data pipeline (no numeric normalization)...")
        print("=" * 60)
        try:
            self.load_data()
            self.normalize_column_names()
            self.parse_datetime_columns()
            self.coerce_data_types()
            self.create_total_calories_burned()

            # Save non-normalized cleaned subset (drops rows with NaNs in required columns)
            self.save_rows_without_nans()

            # Save the main cleaned file (still no normalization)
            self.save_clean_data()

            # Generate summary
            self.generate_summary()

            print("\n" + "=" * 60)
            print("✅ PIPELINE COMPLETED (no numeric normalization applied).")
            print("=" * 60)
        except Exception as e:
            print(f"\n❌ ERROR: {e}")
            raise


def main():
    # Configuration
    INPUT_FILE = "/kaggle/working/finals_dataset.csv"  # change as needed
    OUTPUT_DIR = "data"

    if not os.path.exists(INPUT_FILE):
        print(f"❌ Input file not found: {INPUT_FILE}")
        print("Please ensure the file exists before running the script.")
        return

    normalizer = FitnessDataNormalizer(INPUT_FILE, OUTPUT_DIR)
    normalizer.process_all()


if __name__ == "__main__":
    main()