"""
Gemini / ChatGPT vs. your models (Aim 4), Part B: row-level prediction.

Step 1 - build the prompts and the answer key:
    python3 ai_comparison.py make output results
  Writes to ai_study/:
    sample_key.csv         row_id, true label, and your models' probabilities (do NOT upload)
    prompt_zero_shot.txt   paste into Gemini / ChatGPT
    prompt_few_shot.txt    same rows, plus 6 labelled examples
    sample_prompt_rows.json  the rows alone (for your records)

Step 2 - save each tool's answer as a CSV in ai_study/responses/, named
    gemini_zero_shot.csv, gemini_few_shot.csv, chatgpt_zero_shot.csv, chatgpt_few_shot.csv
  Each file has lines like:   row_id,probability   (a header line is fine)

Step 3 - score:
    python3 ai_comparison.py score results
  Add --max-row 47 to score only rows 1-47 (for example, when a tool filled the rest with a constant).
  Prints and saves ai_study/ai_vs_models.csv (AUROC with bootstrap 95% CI, sensitivity,
  specificity) for every AI run and for your three models on the SAME rows.

Design follows Brown et al. 2025: sampled rows given as JSON, zero-shot and few-shot prompts.
The sample is enriched with readmitted patients so there are enough positives to score.
AUROC is not affected by this; precision and PR-AUC would be, so they are not reported here.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEED = 42
N_POS, N_NEG = 30, 70
STUDY = "ai_study"
NUMERIC = ["age", "time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_outpatient", "number_emergency",
           "number_inpatient", "number_diagnoses"]
TARGET = "readmit_30"

INSTRUCTIONS = """You are helping with a research study on predicting 30-day hospital readmission \
for patients with diabetes (UCI "Diabetes 130-US Hospitals" data, 1999-2008).

Each record below is one hospital encounter. "age" is the midpoint of the patient's age band. \
"flags_present" lists the category values that apply to the encounter (for example, discharge \
destination, admission type, primary diagnosis group, and medication changes). Anything not \
listed does not apply.

For EVERY record, estimate the probability (0 to 1) that the patient is readmitted to the \
hospital within 30 days of discharge.

Answer with CSV lines only, in exactly this format, one line per record, and no other text:
row_id,probability
"""


def row_to_dict(row, cols, num_cols):
    d = {c: (int(row[c]) if float(row[c]).is_integer() else float(row[c])) for c in num_cols}
    d["flags_present"] = [c for c in cols if c not in num_cols and row[c] == 1]
    return d


def make(data_dir, res_dir):
    os.makedirs(STUDY, exist_ok=True)
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    preds = pd.read_csv(os.path.join(res_dir, "test_predictions_all.csv"))
    assert len(preds) == len(test) and (preds["y_true"].values == test[TARGET].values).all(), \
        "test_predictions_all.csv does not line up with test.csv"

    feats = [c for c in test.columns if c != TARGET]
    num_cols = [c for c in NUMERIC if c in feats]

    pos = test.index[test[TARGET] == 1].to_numpy()
    neg = test.index[test[TARGET] == 0].to_numpy()
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(pos, N_POS, replace=False),
                          rng.choice(neg, N_NEG, replace=False)])
    rng.shuffle(idx)

    key = pd.DataFrame({"row_id": range(1, len(idx) + 1), "test_row": idx,
                        "y_true": test.loc[idx, TARGET].values})
    for c in preds.columns:
        if c.startswith("prob_"):
            key[c] = preds.loc[idx, c].values
    key.to_csv(os.path.join(STUDY, "sample_key.csv"), index=False)

    rows = []
    for rid, i in zip(key["row_id"], idx):
        d = {"row_id": int(rid)}
        d.update(row_to_dict(test.loc[i], feats, num_cols))
        rows.append(d)
    rows_json = json.dumps(rows, indent=None)
    with open(os.path.join(STUDY, "sample_prompt_rows.json"), "w") as f:
        f.write(rows_json)

    with open(os.path.join(STUDY, "prompt_zero_shot.txt"), "w") as f:
        f.write(INSTRUCTIONS + "\nRecords:\n" + rows_json + "\n")

    # few-shot: 3 readmitted + 3 not readmitted from TRAIN (never from the scored rows)
    rng2 = np.random.default_rng(SEED + 1)
    tp = rng2.choice(train.index[train[TARGET] == 1], 3, replace=False)
    tn = rng2.choice(train.index[train[TARGET] == 0], 3, replace=False)
    ex_idx = list(tp) + list(tn)
    rng2.shuffle(ex_idx)
    ex = []
    for k, i in enumerate(ex_idx, 1):
        d = {"example_id": k}
        d.update(row_to_dict(train.loc[i], feats, num_cols))
        d["readmitted_within_30_days"] = "yes" if train.loc[i, TARGET] == 1 else "no"
        ex.append(d)
    with open(os.path.join(STUDY, "prompt_few_shot.txt"), "w") as f:
        f.write(INSTRUCTIONS + "\nHere are six labelled examples for reference (they are not part "
                "of the records to score):\n" + json.dumps(ex) +
                "\n\nRecords to score:\n" + rows_json + "\n")

    print(f"Sample: {len(key)} test encounters ({N_POS} readmitted, {N_NEG} not), seed {SEED}.")
    print("Wrote prompt_zero_shot.txt, prompt_few_shot.txt, sample_prompt_rows.json, sample_key.csv")
    print("Prompt length (characters): zero-shot", len(INSTRUCTIONS) + len(rows_json),
          "| few-shot", len(INSTRUCTIONS) + len(rows_json) + len(json.dumps(ex)))


def parse_response(path):
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip().rstrip("\\").strip()  # copied text can end each line with a backslash
            m = re.match(r"^\s*\"?(\d+)\"?\s*,\s*\"?([0-9]*\.?[0-9]+)\"?\s*$", line)
            if m:
                out[int(m.group(1))] = float(m.group(2))
    return out


def boot_ci(y, p, n=1000):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        b = rng.integers(0, len(y), len(y))
        if y[b].min() == y[b].max():
            continue
        vals.append(roc_auc_score(y[b], p[b]))
    return np.percentile(vals, [2.5, 97.5])


def sens_spec(y, p, thr):
    pred = p >= thr
    tp, fn = (pred & (y == 1)).sum(), (~pred & (y == 1)).sum()
    tn, fp = (~pred & (y == 0)).sum(), (pred & (y == 0)).sum()
    return tp / (tp + fn), tn / (tn + fp)


def score(res_dir, max_row=None):
    key = pd.read_csv(os.path.join(STUDY, "sample_key.csv"))
    if max_row:
        key = key[key["row_id"] <= max_row].reset_index(drop=True)
        print(f"Scoring only rows 1 to {max_row} ({len(key)} rows, {int(key['y_true'].sum())} readmitted).")
    y = key["y_true"].to_numpy()
    results = []

    # your models, on the same rows
    entries = [(c.replace("prob_", ""), key[c].to_numpy(), "Your model")
               for c in key.columns if c.startswith("prob_")]

    resp_dir = os.path.join(STUDY, "responses")
    for fn in sorted(os.listdir(resp_dir)) if os.path.isdir(resp_dir) else []:
        if not fn.endswith(".csv"):
            continue
        got = parse_response(os.path.join(resp_dir, fn))
        missing = sorted(set(key["row_id"]) - set(got))
        p = key["row_id"].map(got)
        if missing:
            print(f"{fn}: {len(missing)} of {len(key)} rows missing from the answer "
                  f"(first few: {missing[:5]}). Missing rows are dropped from scoring.")
        ok = p.notna().to_numpy()
        if ok.sum() < 20 or len(set(y[ok])) < 2:
            print(f"{fn}: too few usable rows, skipped.")
            continue
        entries.append((fn[:-4], p.to_numpy(), "AI tool", ok))

    for e in entries:
        name, p, kind = e[0], e[1], e[2]
        ok = e[3] if len(e) > 3 else np.ones(len(y), bool)
        yy, pp = y[ok], p[ok]
        lo, hi = boot_ci(yy, pp)
        # one rule for everyone: flag the top 30% of rows (the sample is 30% readmitted)
        thr = np.quantile(pp, 0.70)
        se, sp = sens_spec(yy, pp, thr)
        results.append({"run": name, "type": kind, "n_rows": int(ok.sum()),
                        "auroc": round(roc_auc_score(yy, pp), 3),
                        "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                        "cutoff": round(float(thr), 3),
                        "sensitivity": round(se, 3), "specificity": round(sp, 3),
                        "share_flagged": round(float((pp >= thr).mean()), 3)})
    df = pd.DataFrame(results).sort_values("auroc", ascending=False)
    out_name = f"ai_vs_models_rows1to{max_row}.csv" if max_row else "ai_vs_models.csv"
    df.to_csv(os.path.join(STUDY, out_name), index=False)
    print(df.to_string(index=False))
    print(f"\nSaved ai_study/{out_name}")
    print("Note: ~100 rows gives wide confidence intervals. Report this as a pilot comparison.")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("make", "score"):
        sys.exit(__doc__)
    if sys.argv[1] == "make":
        make(sys.argv[2] if len(sys.argv) > 2 else "output",
             sys.argv[3] if len(sys.argv) > 3 else "results")
    else:
        mr = None
        if "--max-row" in sys.argv:
            mr = int(sys.argv[sys.argv.index("--max-row") + 1])
        score(sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "results", mr)
