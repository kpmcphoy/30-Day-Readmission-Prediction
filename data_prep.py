"""
Data preparation for 30-day readmission prediction.
Dataset: UCI Diabetes 130-US Hospitals for Years 1999-2008 (diabetic_data.csv)

Usage:
    python data_prep.py diabetic_data.csv output_folder

Outputs (in output_folder):
    train.csv, val.csv, test.csv   modeling datasets (70/15/15, split by patient)
    prep_log.txt                   a record of every step, for your Methods section
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
IN_PATH = sys.argv[1] if len(sys.argv) > 1 else "diabetic_data.csv"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(OUT_DIR, exist_ok=True)

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(msg)


# ---------------------------------------------------------------- load
# keep_default_na=False so the text "None" (test not ordered) in
# max_glu_serum and A1Cresult is kept as a real category, not read as missing.
df = pd.read_csv(IN_PATH, na_values=["?"], keep_default_na=False, low_memory=False)
log(f"Loaded {len(df):,} encounters, {df.shape[1]} columns, "
    f"{df['patient_nbr'].nunique():,} unique patients")
log(f"Duplicate encounter IDs: {df['encounter_id'].duplicated().sum()}")

# ------------------------------------------------- 1. define the outcome
df["readmit_30"] = (df["readmitted"] == "<30").astype(int)
df = df.drop(columns="readmitted")
log(f"\n[1] Outcome: readmitted '<30' = 1, all else = 0. "
    f"Positive rate: {df['readmit_30'].mean():.2%}")

# ------------------------------- 2. exclude death / hospice discharges
EXCLUDE_DISPOSITION = [11, 13, 14, 19, 20, 21]
before = len(df)
df = df[~df["discharge_disposition_id"].isin(EXCLUDE_DISPOSITION)].copy()
log(f"\n[2] Excluded death/hospice discharges {EXCLUDE_DISPOSITION}: "
    f"removed {before - len(df):,}, {len(df):,} remain. "
    f"Positive rate: {df['readmit_30'].mean():.2%}")

# --------------------------------------------------- 3. missing values
missing = (df.isna().mean() * 100).round(1)
missing = missing[missing > 0].sort_values(ascending=False)
log("\n[3] Missing values (% of rows) before cleaning:")
for col, pct in missing.items():
    log(f"      {col}: {pct}%")

df = df.drop(columns="weight")
log("    Dropped 'weight' (too much missing data).")
for col in ["payer_code", "medical_specialty", "race"]:
    df[col] = df[col].fillna("Unknown")
log("    Filled payer_code, medical_specialty, race with 'Unknown'.")

# ------------------------------------------ 4. drop columns with no signal
groups = df["patient_nbr"].copy()          # kept only for the split
df = df.drop(columns=["encounter_id", "patient_nbr"])
constant = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
df = df.drop(columns=constant)
log(f"\n[4] Dropped ID columns and constant columns: {constant}")


# ------------------------------------ 5. simplify diagnoses, age, codes
def icd9_group(code):
    """Group ICD-9 codes into broad clinical categories (after Strack et al., 2014)."""
    if pd.isna(code):
        return "Unknown"
    c = str(code)
    if c.startswith(("V", "E")):
        return "Other"
    try:
        x = int(float(c))
    except ValueError:
        return "Other"
    if x == 250:
        return "Diabetes"
    if 390 <= x <= 459 or x == 785:
        return "Circulatory"
    if 460 <= x <= 519 or x == 786:
        return "Respiratory"
    if 520 <= x <= 579 or x == 787:
        return "Digestive"
    if 800 <= x <= 999:
        return "Injury"
    if 710 <= x <= 739:
        return "Musculoskeletal"
    if 580 <= x <= 629 or x == 788:
        return "Genitourinary"
    if 140 <= x <= 239:
        return "Neoplasms"
    return "Other"


for col in ["diag_1", "diag_2", "diag_3"]:
    df[col] = df[col].map(icd9_group)

# age bands like "[50-60)" -> midpoint 55
df["age"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(int) + 5

# these are category codes stored as numbers, so treat them as categories
for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
    df[col] = df[col].astype(str)
log("\n[5] Grouped diag_1/2/3 into clinical categories, converted age bands "
    "to midpoints, treated admission/discharge codes as categories.")

# ------------------------------------------------------ 6. one-hot encode
y = df["readmit_30"]
X = pd.get_dummies(df.drop(columns="readmit_30"), dtype=int)
log(f"\n[6] One-hot encoded categorical columns: {X.shape[1]} predictor columns.")
log("    (Scaling is NOT done here. Do it inside the modeling step, fit on "
    "train only, to avoid leakage.)")

# --------------------------------------------- 7. split by patient (70/15/15)
gss1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=SEED)
train_idx, temp_idx = next(gss1.split(X, y, groups))
gss2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=SEED)
val_rel, test_rel = next(gss2.split(X.iloc[temp_idx], y.iloc[temp_idx],
                                    groups.iloc[temp_idx]))
val_idx, test_idx = temp_idx[val_rel], temp_idx[test_rel]

splits = {"train": train_idx, "val": val_idx, "test": test_idx}
log("\n[7] Split by patient (seed 42). No patient appears in more than one set.")
for name, idx in splits.items():
    out = X.iloc[idx].copy()
    out["readmit_30"] = y.iloc[idx].values
    out.to_csv(os.path.join(OUT_DIR, f"{name}.csv"), index=False)
    log(f"      {name}: {len(idx):,} encounters, "
        f"{groups.iloc[idx].nunique():,} patients, "
        f"positive rate {y.iloc[idx].mean():.2%}")

overlap = (set(groups.iloc[train_idx]) & set(groups.iloc[val_idx])) | \
          (set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])) | \
          (set(groups.iloc[val_idx]) & set(groups.iloc[test_idx]))
log(f"    Patient overlap between sets: {len(overlap)} (should be 0)")

with open(os.path.join(OUT_DIR, "prep_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
log("\nDone. Files saved to: " + os.path.abspath(OUT_DIR))
