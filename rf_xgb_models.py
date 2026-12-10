"""
Random forest and XGBoost for 30-day readmission, compared with the
logistic regression baseline.

Usage:
    python3 rf_xgb_models.py output results
    python3 rf_xgb_models.py output results --quick     (2 settings each, a fast smoke test)

    output   folder with train.csv, val.csv, test.csv (from data_prep.py)
    results  folder used by baseline_logreg.py (outputs are added here)

Rules that keep the comparison fair:
    - Settings are chosen on VALIDATION AUROC only.
    - The decision threshold is chosen on VALIDATION (Youden's J), same as the baseline.
    - The TEST set is used once, at the end.
    - Both models get a small, seeded random search. Every setting tried is saved.
"""
import itertools
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)

try:
    from xgboost import XGBClassifier
except ImportError:
    sys.exit("XGBoost is not installed. Run: python3 -m pip install xgboost")

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "output"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "results"
QUICK = "--quick" in sys.argv
os.makedirs(OUT_DIR, exist_ok=True)
TARGET = "readmit_30"
SEED = 42
N_RF = 2 if QUICK else 8        # settings tried for random forest
N_XGB = 2 if QUICK else 12      # settings tried for XGBoost
N_BOOT = 200 if QUICK else 1000  # bootstrap resamples

log_lines = []


def log(msg=""):
    print(msg, flush=True)
    log_lines.append(msg)


# ---------------------------------------------------------------- load
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
val = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
X_train, y_train = train.drop(columns=TARGET), train[TARGET]
X_val, y_val = val.drop(columns=TARGET), val[TARGET]
X_test, y_test = test.drop(columns=TARGET), test[TARGET]

# XGBoost does not allow [ ] < in column names, so replace them everywhere.
for d in (X_train, X_val, X_test):
    d.columns = d.columns.str.replace(r"[\[\]<]", "_", regex=True)

log(f"Train {len(train):,} | Validation {len(val):,} | Test {len(test):,} | "
    f"Predictors {X_train.shape[1]}")
if QUICK:
    log("QUICK MODE: small search for a smoke test. Do not report these results.")

# ----------------------------------------------------- search spaces
RF_SPACE = {
    "n_estimators": [200, 300],
    "max_depth": [8, 12, 16],
    "min_samples_leaf": [5, 10, 20, 40],
    "max_features": ["sqrt", 0.3],
}
XGB_SPACE = {
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.03, 0.05, 0.1],
    "min_child_weight": [1, 5, 10],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.5, 0.7, 1.0],
    "reg_lambda": [1, 5, 10],
}


def sample_configs(space, n, seed):
    combos = list(itertools.product(*space.values()))
    chosen = random.Random(seed).sample(combos, min(n, len(combos)))
    return [dict(zip(space.keys(), c)) for c in chosen]


def make_rf(cfg):
    return RandomForestClassifier(**cfg, n_jobs=-1, random_state=SEED)


def make_xgb(cfg):
    return XGBClassifier(n_estimators=1000, tree_method="hist",
                         eval_metric="auc", early_stopping_rounds=30,
                         importance_type="gain", n_jobs=-1,
                         random_state=SEED, **cfg)


tuning_rows = []


def tune(name, make, configs, fit_kwargs=None):
    log(f"\n=== {name}: trying {len(configs)} settings (chosen on validation AUROC) ===")
    best = {"auc": -1}
    for i, cfg in enumerate(configs, 1):
        t0 = time.time()
        model = make(cfg)
        if fit_kwargs:
            model.fit(X_train, y_train, **fit_kwargs)
        else:
            model.fit(X_train, y_train)
        auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        secs = time.time() - t0
        extra = getattr(model, "best_iteration", None)
        log(f"  [{i}/{len(configs)}] val AUROC {auc:.4f}  ({secs:.0f}s)  {cfg}"
            + (f"  trees used: {extra + 1}" if extra is not None else ""))
        tuning_rows.append({"model": name, "val_auroc": auc, "seconds": round(secs, 1),
                            "trees_used": None if extra is None else int(extra) + 1,
                            "config": json.dumps(cfg)})
        if auc > best["auc"]:
            best = {"auc": auc, "cfg": cfg, "model": model}
    log(f"  Best {name}: validation AUROC {best['auc']:.4f}  {best['cfg']}")
    return best


rf_best = tune("random_forest", make_rf, sample_configs(RF_SPACE, N_RF, SEED))
xgb_best = tune("xgboost", make_xgb, sample_configs(XGB_SPACE, N_XGB, SEED),
                fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False})
pd.DataFrame(tuning_rows).to_csv(os.path.join(OUT_DIR, "tuning_log.csv"), index=False)

# ----------------------------------------------------- thresholds + test
probs = {}
thresholds = {}
for name, best in [("random_forest", rf_best), ("xgboost", xgb_best)]:
    p_val = best["model"].predict_proba(X_val)[:, 1]
    fpr, tpr, thr = roc_curve(y_val, p_val)
    thresholds[name] = float(thr[np.argmax(tpr - fpr)])
    probs[name] = best["model"].predict_proba(X_test)[:, 1]

lr_path = os.path.join(OUT_DIR, "test_predictions_logreg.csv")
if os.path.exists(lr_path):
    lr = pd.read_csv(lr_path)
    assert (lr["y_true"].values == y_test.values).all(), \
        "Logistic regression predictions do not line up with this test set."
    probs["logreg"] = lr["prob_logreg"].values
    with open(os.path.join(OUT_DIR, "logreg_results.json")) as f:
        thresholds["logreg"] = json.load(f)["at_validation_threshold"]["threshold"]
else:
    log("\n(Logistic regression predictions not found. Run baseline_logreg.py first "
        "to include it in the comparison.)")


def evaluate(y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"threshold": round(float(thr), 3), "TP": int(tp), "FP": int(fp),
            "TN": int(tn), "FN": int(fn),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
            "f1": f1_score(y_true, pred), "accuracy": (tp + tn) / len(y_true)}


# ----------------------------------------- bootstrap confidence intervals
log(f"\nBootstrapping test AUROC ({N_BOOT} resamples, resampling encounters)...")
rng = np.random.default_rng(SEED)
yt = y_test.values
boot = {m: np.empty(N_BOOT) for m in probs}
for b in range(N_BOOT):
    idx = rng.integers(0, len(yt), len(yt))
    for m, p in probs.items():
        boot[m][b] = roc_auc_score(yt[idx], p[idx])

rows = []
for m, p in probs.items():
    r = evaluate(yt, p, thresholds[m])
    row = {"model": m,
           "test_roc_auc": roc_auc_score(yt, p),
           "auc_ci_low": np.percentile(boot[m], 2.5),
           "auc_ci_high": np.percentile(boot[m], 97.5),
           "test_pr_auc": average_precision_score(yt, p),
           "test_brier": brier_score_loss(yt, p), **{k: r[k] for k in
           ["threshold", "sensitivity", "specificity", "precision", "f1", "accuracy"]}}
    if m != "logreg" and "logreg" in boot:
        d = boot[m] - boot["logreg"]
        row["auc_diff_vs_logreg"] = row["test_roc_auc"] - roc_auc_score(yt, probs["logreg"])
        row["diff_ci_low"], row["diff_ci_high"] = np.percentile(d, [2.5, 97.5])
    rows.append(row)
    if m != "logreg":  # never touch the baseline's own results file
        best_cfg = (rf_best if m == "random_forest" else xgb_best)["cfg"]
        with open(os.path.join(OUT_DIR, f"{m}_results.json"), "w") as f:
            json.dump({**row, "confusion_at_threshold": r, "best_config": best_cfg},
                      f, indent=2, default=float)

comp = pd.DataFrame(rows)
comp.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)

log("\n=== TEST SET RESULTS (looked at once) ===")
for _, r in comp.iterrows():
    log(f"\n{r['model']}")
    log(f"  ROC-AUC {r['test_roc_auc']:.4f}  (95% CI {r['auc_ci_low']:.4f} to {r['auc_ci_high']:.4f})")
    log(f"  PR-AUC {r['test_pr_auc']:.4f} | Brier {r['test_brier']:.4f} | threshold {r['threshold']}")
    log(f"  Sensitivity {r['sensitivity']:.3f} | Specificity {r['specificity']:.3f} | "
        f"Precision {r['precision']:.3f} | F1 {r['f1']:.3f}")
    if "auc_diff_vs_logreg" in r and not pd.isna(r.get("auc_diff_vs_logreg")):
        sig = "CI excludes 0" if (r["diff_ci_low"] > 0 or r["diff_ci_high"] < 0) else "CI includes 0"
        log(f"  Difference vs logistic regression: {r['auc_diff_vs_logreg']:+.4f} "
            f"(95% CI {r['diff_ci_low']:+.4f} to {r['diff_ci_high']:+.4f}; {sig})")

# ----------------------------------------------------------- save outputs
pred_df = pd.DataFrame({"y_true": yt})
for m, p in probs.items():
    pred_df[f"prob_{m}"] = p
pred_df.to_csv(os.path.join(OUT_DIR, "test_predictions_all.csv"), index=False)

for name, best, col in [("rf", rf_best, "impurity_importance"),
                        ("xgb", xgb_best, "gain_importance")]:
    imp = pd.Series(best["model"].feature_importances_, index=X_train.columns)
    imp.sort_values(ascending=False).rename(col).to_csv(
        os.path.join(OUT_DIR, f"{name}_feature_importance.csv"))

log("\nTop 10 features (XGBoost, gain):")
top = pd.Series(xgb_best["model"].feature_importances_, index=X_train.columns)
for n, v in top.sort_values(ascending=False).head(10).items():
    log(f"  {n}: {v:.4f}")
log("\nTop 10 features (random forest, impurity):")
top = pd.Series(rf_best["model"].feature_importances_, index=X_train.columns)
for n, v in top.sort_values(ascending=False).head(10).items():
    log(f"  {n}: {v:.4f}")

xgb_best["model"].save_model(os.path.join(OUT_DIR, "xgb_best_model.json"))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5.5, 5.5))
    for m, p in probs.items():
        f_, t_, _ = roc_curve(yt, p)
        plt.plot(f_, t_, label=f"{m} (AUC {roc_auc_score(yt, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="No skill")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves, test set")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "roc_all_models.png"), dpi=200)
    log("\nSaved ROC curve plot.")
except ImportError:
    pass

with open(os.path.join(OUT_DIR, "rf_xgb_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
print(f"\nDone. Files saved to: {os.path.abspath(OUT_DIR)}")
