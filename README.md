# 30-Day Readmission Prediction

Code for the capstone paper **"Using Machine Learning to Predict 30-Day Hospital Readmissions and Support Clinical Decision Making"** (Keisha McPhoy, MS in Biomedical and Health Informatics, SUNY Oswego, 2026).

The project builds logistic regression, random forest and XGBoost models to predict 30-day hospital readmission in patients with diabetes, explains them with feature importance and SHAP, and compares the results with Gemini and ChatGPT given the same data.

## Data

The data are not included. Download **diabetic_data.csv** and **IDS_mapping.csv** from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/296/diabetes+130-us-hospitals+for+years+1999-2008

The dataset was first described by Strack et al. (2014).

## Software

Python 3.13, pandas 3.0, scikit-learn 1.7, XGBoost 3.4, SHAP 0.54 and matplotlib 3.10. Install with:

```
pip install -r requirements.txt
```

A fixed random seed (42) is used for the data splits, the tuning search and the bootstrap.

## How to run

Run the scripts in this order. `output` and `results` are folder names you choose.

| Step | Command | What it does |
|---|---|---|
| 1 | `python data_prep.py diabetic_data.csv output` | Cleans the data, removes death and hospice discharges, splits by patient (70/15/15) and writes `train.csv`, `val.csv`, `test.csv` and `prep_log.txt`. |
| 2 | `python baseline_logreg.py output results` | Logistic regression baseline. |
| 3 | `python rf_xgb_models.py output results` | Random forest and XGBoost with tuning on the validation set. Writes `tuning_log.csv`, `model_comparison.csv`, `test_predictions_all.csv` and feature importance files. |
| 4 | `python shap_analysis.py output results IDS_mapping.csv` | SHAP analysis of the tuned XGBoost model. |
| 5 | `python ai_comparison.py make output results` | Builds the Part B prompts and the answer key for the Gemini and ChatGPT comparison. |
| 6 | `python ai_comparison.py score results` | Scores the saved Gemini and ChatGPT answers against the true outcomes, next to the three models. |

Thresholds are chosen on the validation set (Youden's J), and the test set is used once for final results.

## Repository contents

- `data_prep.py`, `baseline_logreg.py`, `rf_xgb_models.py`, `shap_analysis.py`, `ai_comparison.py`: the analysis scripts.
- `prep_log.txt`, `logreg_log.txt`, `rf_xgb_log.txt`, `tuning_log.csv`: run logs.
- `model_comparison.csv`, `*_results.json`, `test_predictions_all.csv`, feature importance and SHAP files, and the figures: results.
- `prompt_zero_shot.txt`, `sample_prompt_rows.json`, `gemini_*` and `chatgpt_*` files: the Gemini and ChatGPT comparison (Appendix A to C of the paper).

## Notes

- The answer key (`sample_key.csv`) is not included. It holds the true outcomes for the 100 sampled encounters.
- The code was written with help from Claude, an AI assistant, and was run by the author.
- SHAP shows what a model relies on. It does not show that a predictor causes readmission.
