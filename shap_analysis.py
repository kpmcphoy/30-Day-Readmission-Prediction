"""
SHAP interpretation of the tuned XGBoost model (Aim 2).

Usage:
    python3 shap_analysis.py output results IDS_mapping.csv

    output       folder with test.csv (from data_prep.py)
    results      folder with xgb_best_model.json (from rf_xgb_models.py)
    IDS_mapping  optional; UCI file used to decode admission and discharge codes

Outputs (added to results/):
    shap_importance.csv        mean |SHAP| per feature, with direction and decoded labels
    shap_summary_beeswarm.png  every feature's effect on each patient
    shap_top15_bar.png         top 15 features by mean |SHAP|
    shap_log.txt               printed output

SHAP shows what the MODEL relies on. It does not show cause and effect,
and it can misrepresent model reasoning (Chang et al., 2024).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import shap
except ImportError:
    sys.exit("SHAP is not installed. Run: python3 -m pip install shap")
from xgboost import XGBClassifier

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "output"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "results"
MAP_FILE = sys.argv[3] if len(sys.argv) > 3 else "IDS_mapping.csv"
TARGET = "readmit_30"
N_SAMPLE = 5000
SEED = 42

lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


# ---------------------------------------------------------------- data + model
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
X = test.drop(columns=TARGET)
X.columns = X.columns.str.replace(r"[\[\]<]", "_", regex=True)  # same as training

model = XGBClassifier()
model.load_model(os.path.join(OUT_DIR, "xgb_best_model.json"))

if list(model.get_booster().feature_names) != list(X.columns):
    sys.exit("Column names in test.csv do not match the saved model. "
             "Re-run data_prep.py and rf_xgb_models.py.")

Xs = X.sample(n=min(N_SAMPLE, len(X)), random_state=SEED).reset_index(drop=True)
log(f"Explaining {len(Xs):,} randomly sampled test encounters (seed {SEED}).")

explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(Xs)
sv = np.asarray(sv)
if sv.ndim == 3:  # some versions return one array per class
    sv = sv[..., -1]

# ---------------------------------------------------------------- code lookup
admission, discharge = {}, {}
if os.path.exists(MAP_FILE):
    section = None
    with open(MAP_FILE, encoding="utf-8-sig") as f:
        for raw in f:
            row = raw.strip().strip(",")
            if not row:
                continue
            key = row.split(",")[0]
            if key == "admission_type_id":
                section = admission
            elif key == "discharge_disposition_id":
                section = discharge
            elif key == "admission_source_id":
                section = None
            elif section is not None and "," in row:
                code, desc = row.split(",", 1)
                section[code.strip()] = desc.strip().strip('"')
    log(f"Decoded codes using {MAP_FILE}.")
else:
    log(f"{MAP_FILE} not found: code labels will be blank.")


def label(feat):
    for prefix, table in (("discharge_disposition_id_", discharge),
                          ("admission_type_id_", admission)):
        if feat.startswith(prefix):
            return table.get(feat[len(prefix):], "")
    return ""


# ---------------------------------------------------------------- summary table
mean_abs = np.abs(sv).mean(axis=0)
rows = []
for j, feat in enumerate(Xs.columns):
    col = Xs[feat].to_numpy(dtype=float)
    if np.std(col) > 0 and np.std(sv[:, j]) > 0:
        corr = float(np.corrcoef(col, sv[:, j])[0, 1])
    else:
        corr = 0.0
    direction = ("higher value -> higher risk" if corr > 0.05 else
                 "higher value -> lower risk" if corr < -0.05 else "mixed/unclear")
    rows.append((feat, mean_abs[j], corr, direction, label(feat)))

imp = (pd.DataFrame(rows, columns=["feature", "mean_abs_shap", "corr_value_vs_shap",
                                   "direction", "code_meaning"])
       .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
imp.to_csv(os.path.join(OUT_DIR, "shap_importance.csv"), index=False)

log("\nTop 15 features by mean |SHAP| (log-odds scale):")
for _, r in imp.head(15).iterrows():
    extra = f"  [{r.code_meaning}]" if r.code_meaning else ""
    log(f"  {r.feature}: {r.mean_abs_shap:.4f}  ({r.direction}){extra}")

# ---------------------------------------------------------------- plots
plt.figure()
shap.summary_plot(sv, Xs, max_display=15, show=False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "shap_summary_beeswarm.png"), dpi=200)
plt.close()

top = imp.head(15).iloc[::-1]
plt.figure(figsize=(8, 6))
plt.barh(top["feature"], top["mean_abs_shap"], color="#3b6ea5")
plt.xlabel("Mean |SHAP value| (impact on log-odds of 30-day readmission)")
plt.title("Top 15 features, XGBoost")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "shap_top15_bar.png"), dpi=200)
plt.close()

log("\nSaved shap_importance.csv, shap_summary_beeswarm.png, shap_top15_bar.png")
with open(os.path.join(OUT_DIR, "shap_log.txt"), "w") as f:
    f.write("\n".join(lines))
