import pandas as pd
import numpy as np
from pathlib import Path

IN = Path("/kaggle/working/finall_dataset.csv")
OUT = Path("/kaggle/working/fitness_imputed_userwise.csv")
LOG = Path("/kaggle/working/imputation_log.csv")

df = pd.read_csv(IN, parse_dates=["date","join_date"], keep_default_na=True)

# Ensure date sorting for "last value" logic
df = df.sort_values(["user_id", "date"]).reset_index(drop=True)

# Columns to impute and per-user rule
rules = {
    "workout_type": {"rule":"mode"},            # most frequent
    "duration_minutes": {"rule":"median"},      # median
    "calories_burned_y": {"rule":"median"},     # median
    "intensity": {"rule":"median_mode"},        # median if numeric else mode
    "sets": {"rule":"mode"},                    # most frequent
    "reps": {"rule":"mode"},                    # most frequent
    "weight_kg_y": {"rule":"last"},             # last non-null
    "number_of_exercises": {"rule":"mode"}      # most frequent
}

# Helper funcs
def series_mode(s):
    try:
        return s.dropna().mode().iloc[0]
    except Exception:
        return np.nan

def series_median(s):
    try:
        return s.dropna().median()
    except Exception:
        return np.nan

# Precompute cohort-level stats (by fitness_level)
cohort_mode = {}
cohort_median = {}
for col, info in rules.items():
    cohort_mode[col] = df.groupby("fitness_level")[col].agg(lambda s: series_mode(s))
    cohort_median[col] = df.groupby("fitness_level")[col].agg(lambda s: series_median(s))

# Global fallbacks
global_mode = {c: series_mode(df[c]) for c in rules}
global_median = {c: series_median(df[c]) for c in rules}

# Prepare imputation tracking columns
for c in rules:
    df[f"imputed_{c}"] = False
    df[f"imputation_confidence_{c}"] = np.nan  # high/medium/low

imputation_rows = []

# Precompute per-user stats for efficiency
user_groups = df.groupby("user_id")

# Per-user mode/median/last dicts
user_mode = {}
user_median = {}
user_last = {}

for uid, group in user_groups:
    user_mode[uid] = {}
    user_median[uid] = {}
    user_last[uid] = {}
    for c, info in rules.items():
        user_mode[uid][c] = series_mode(group[c])
        user_median[uid][c] = series_median(group[c])
        # last non-null
        nonnull = group.loc[group[c].notna(), c]
        user_last[uid][c] = (nonnull.iloc[-1] if len(nonnull) > 0 else np.nan)

# Impute per row, following fallback chain: per-user -> cohort -> global
for idx, row in df.iterrows():
    uid = row["user_id"]
    fl = row.get("fitness_level", np.nan)
    for col, info in rules.items():
        if pd.isna(row[col]) or (isinstance(row[col], str) and row[col].strip() == ""):
            used_value = np.nan
            confidence = None
            # rule-specific selection
            rule = info["rule"]
            if rule == "mode":
                # per-user mode
                val = user_mode.get(uid, {}).get(col, np.nan)
                if pd.notna(val):
                    used_value = val; confidence = "high"
                else:
                    # cohort mode
                    val = cohort_mode[col].get(fl, np.nan) if fl in cohort_mode[col].index else np.nan
                    if pd.notna(val):
                        used_value = val; confidence = "medium"
                    else:
                        used_value = global_mode[col]; confidence = "low"
            elif rule == "median":
                val = user_median.get(uid, {}).get(col, np.nan)
                if pd.notna(val):
                    used_value = val; confidence = "high"
                else:
                    val = cohort_median[col].get(fl, np.nan) if fl in cohort_median[col].index else np.nan
                    if pd.notna(val):
                        used_value = val; confidence = "medium"
                    else:
                        used_value = global_median[col]; confidence = "low"
            elif rule == "median_mode":
                # try numeric median, else mode
                val = user_median.get(uid, {}).get(col, np.nan)
                if pd.notna(val):
                    used_value = val; confidence = "high"
                else:
                    val = user_mode.get(uid, {}).get(col, np.nan)
                    if pd.notna(val):
                        used_value = val; confidence = "high"
                    else:
                        # cohort median/mode
                        val = cohort_median[col].get(fl, np.nan) if fl in cohort_median[col].index else np.nan
                        if pd.notna(val):
                            used_value = val; confidence = "medium"
                        else:
                            val = cohort_mode[col].get(fl, np.nan) if fl in cohort_mode[col].index else np.nan
                            if pd.notna(val):
                                used_value = val; confidence = "medium"
                            else:
                                used_value = global_median[col] if pd.notna(global_median[col]) else global_mode[col]
                                confidence = "low"
            elif rule == "last":
                # last non-null for user
                val = user_last.get(uid, {}).get(col, np.nan)
                if pd.notna(val):
                    used_value = val; confidence = "high"
                else:
                    # fallback to per-user median/ global median
                    val = user_median.get(uid, {}).get(col, np.nan)
                    if pd.notna(val):
                        used_value = val; confidence = "medium"
                    else:
                        used_value = global_median[col]; confidence = "low"
            else:
                used_value = np.nan
                confidence = "low"

            # apply imputation (only if used_value is not nan)
            if pd.notna(used_value):
                df.at[idx, col] = used_value
                df.at[idx, f"imputed_{col}"] = True
                df.at[idx, f"imputation_confidence_{col}"] = confidence
                imputation_rows.append({
                    "user_id": uid,
                    "date": row["date"],
                    "field": col,
                    "imputed_value": used_value,
                    "method": f"user_{rules[col]['rule']}",
                    "confidence": confidence
                })

# Post-process: cast numeric types appropriately
num_cols = ["duration_minutes","calories_burned_y","sets","reps","weight_kg_y","number_of_exercises"]
for c in num_cols:
    if c in df.columns:
        # Some medians/modes may be floats; cast to int where meaningful
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if c in ["duration_minutes","calories_burned_y","sets","reps","number_of_exercises"]:
            df[c] = df[c].fillna(0).round().astype(int)

# Save outputs
df.to_csv(OUT, index=False)

impsum = pd.DataFrame(imputation_rows)
if not impsum.empty:
    impsum.to_csv(LOG, index=False)
else:
    # create empty file for consistency
    impsum.to_csv(LOG, index=False)

print("Imputation finished.")
print(f"Saved imputed dataset: {OUT}")
print(f"Saved imputation log: {LOG}")
# summary counts
for c in rules:
    print(c, "imputed:", int(df[f"imputed_{c}"].sum()))
