"""
Baseline model: logistic regression for 30-day readmission.

Usage:
    python3 baseline_logreg.py output results

    output   folder with train.csv, val.csv, test.csv (made by data_prep.py)
    results  folder where results are saved (created if missing)

What it does:
    1. Scales the numeric columns, fitting the scaler on TRAIN only.
    2. Tries a few regularization strengths and keeps the best on VALIDATION.
    3. Picks the decision threshold on VALIDATION (Youden's J), not on test.
    4. Reports final performance on TEST, once.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "output"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "results"
os.makedirs(OUT_DIR, exist_ok=True)
TARGET = "readmit_30"
SEED = 42

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(msg)


# ---------------------------------------------------------------- load
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
val = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

X_train, y_train = train.drop(columns=TARGET), train[TARGET]
X_val, y_val = val.drop(columns=TARGET), val[TARGET]
X_test, y_test = test.drop(columns=TARGET), test[TARGET]
log(f"Train {len(train):,} | Validation {len(val):,} | Test {len(test):,} | "
    f"Predictors {X_train.shape[1]}")

# Only these columns are true numbers. The rest are 0/1 category columns.
NUMERIC = ["age", "time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_outpatient", "number_emergency",
           "number_inpatient", "number_diagnoses"]
NUMERIC = [c for c in NUMERIC if c in X_train.columns]


def make_model(C):
    scale = ColumnTransformer([("scale", StandardScaler(), NUMERIC)],
                              remainder="passthrough")
    return Pipeline([("prep", scale),
                     ("clf", LogisticRegression(C=C, max_iter=3000,
                                                random_state=SEED))])


# ------------------------------- 1. choose regularization on validation
log("\n[1] Choosing regularization strength (C) on the validation set")
best_auc, best_C, best_model = -1, None, None
for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
    model = make_model(C).fit(X_train, y_train)
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    log(f"      C = {C:<6} validation AUROC = {auc:.4f}")
    if auc > best_auc:
        best_auc, best_C, best_model = auc, C, model
log(f"    Best: C = {best_C} (validation AUROC {best_auc:.4f})")

# ------------------------------ 2. choose the threshold on validation
p_val = best_model.predict_proba(X_val)[:, 1]
fpr, tpr, thresholds = roc_curve(y_val, p_val)
threshold = float(thresholds[np.argmax(tpr - fpr)])
log(f"\n[2] Decision threshold from validation (Youden's J): {threshold:.3f}")
log("    (The default 0.5 would flag very few patients, because only "
    "about 11% are readmitted.)")


# ------------------------------------------------ 3. evaluate on test
def evaluate(y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": round(float(thr), 3),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "f1": f1_score(y_true, pred),
        "accuracy": (tp + tn) / len(y_true),
    }


p_test = best_model.predict_proba(X_test)[:, 1]
results = {
    "model": "logistic_regression",
    "C": best_C,
    "test_roc_auc": roc_auc_score(y_test, p_test),
    "test_pr_auc": average_precision_score(y_test, p_test),
    "test_brier": brier_score_loss(y_test, p_test),
    "test_positive_rate": float(y_test.mean()),
    "at_validation_threshold": evaluate(y_test, p_test, threshold),
    "at_default_0.5": evaluate(y_test, p_test, 0.5),
}

log("\n[3] TEST SET RESULTS (looked at once, after all choices were made)")
log(f"    ROC-AUC:   {results['test_roc_auc']:.4f}")
log(f"    PR-AUC:    {results['test_pr_auc']:.4f}  "
    f"(a no-skill model scores about {results['test_positive_rate']:.3f})")
log(f"    Brier:     {results['test_brier']:.4f}")
for label, key in [("Validation-chosen threshold", "at_validation_threshold"),
                   ("Default 0.5 threshold", "at_default_0.5")]:
    r = results[key]
    log(f"\n    {label} ({r['threshold']}):")
    log(f"      Confusion matrix  TN={r['TN']:,}  FP={r['FP']:,}  "
        f"FN={r['FN']:,}  TP={r['TP']:,}")
    log(f"      Sensitivity {r['sensitivity']:.3f} | Specificity "
        f"{r['specificity']:.3f} | Precision {r['precision']:.3f} | "
        f"F1 {r['f1']:.3f} | Accuracy {r['accuracy']:.3f}")

# ----------------------------------------- 4. strongest predictors (odds ratios)
coefs = best_model.named_steps["clf"].coef_[0]
names = NUMERIC + [c for c in X_train.columns if c not in NUMERIC]
odds = pd.Series(np.exp(coefs), index=names).sort_values(ascending=False)
log("\n[4] Strongest predictors (odds ratios)")
log("    >1 raises risk, <1 lowers it. Numeric columns are per 1 standard "
    "deviation.")
log("    Top 10 raising risk:")
for n, v in odds.head(10).items():
    log(f"      {n}: {v:.2f}")
log("    Top 10 lowering risk:")
for n, v in odds.tail(10)[::-1].items():
    log(f"      {n}: {v:.2f}")

# ----------------------------------------------------------- save outputs
odds.rename("odds_ratio").to_csv(os.path.join(OUT_DIR, "logreg_odds_ratios.csv"))
pd.DataFrame({"y_true": y_test.values, "prob_logreg": p_test}).to_csv(
    os.path.join(OUT_DIR, "test_predictions_logreg.csv"), index=False)
with open(os.path.join(OUT_DIR, "logreg_results.json"), "w") as f:
    json.dump(results, f, indent=2)
with open(os.path.join(OUT_DIR, "logreg_log.txt"), "w") as f:
    f.write("\n".join(log_lines))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f_, t_, _ = roc_curve(y_test, p_test)
    plt.figure(figsize=(5, 5))
    plt.plot(f_, t_, label=f"Logistic regression (AUC {results['test_roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="No skill")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curve, test set")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "roc_logreg.png"), dpi=200)
    log("\nSaved ROC curve plot.")
except ImportError:
    print("\n(Optional: run 'python3 -m pip install matplotlib' to also save an ROC plot.)")

print(f"\nDone. Files saved to: {os.path.abspath(OUT_DIR)}")
