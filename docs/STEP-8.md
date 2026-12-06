# Step 8 - Final Demonstration and Handover

## Project and Checked Version
- **Project**: SC09 — AHPV Credit Risk Detection Model (Banking Loan Approval Prediction)
- **Team Name**: NAME NOT FOUND
- **Program & University**: B.Tech in Computer Science & Engineering (Artificial Intelligence), Galgotias University
- **Faculty Guide**: Bipul Kumar Shahi
- **Branch**: `step-8-final-demo` (created from `step-7-final-documentation`)
- **Tested published code/documentation commit**: `cd9b753`
- **Python version**: `Python 3.14.7` (`.venv`)
- **Date**: 6 December 2026
- **Status**: Submitted for faculty review (no formal faculty approval claimed until published on the portal)

---

## Final Verification Checks
All automated validation and UI/CLI parity checks were re-executed on `step-8-final-demo` and logged to `data/reports/step8_final_checks.txt`:

| Check | Command Executed | Observed Result | Status |
| :--- | :--- | :--- | :--- |
| Automated input validator (`test_product_predict.py`) | `python -m unittest -v test_product_predict` | All 6 validation tests (`test_normal`, `test_age_boundaries`, `test_out_of_range_age`, `test_invalid_numeric_text`, `test_negative_duration`, `test_missing_feature`) passed (`Ran 6 tests ... OK`). | PASS |
| UI vs. Python reference CSV parity (`compare_step6_predictions.py`) | `python src/compare_step6_predictions.py` | Confirmed exact match across all 16 SC09 features, `approval_probability`, `default_risk`, `predicted_class`, and `label` (`PASS`). | PASS |
| Environment consistency (`pip check`) | `python -m pip check` | `No broken requirements found.` against `requirements-step7-runtime.txt`. | PASS |

---

## Demonstration Observations
These observations record our complete end-to-end demonstration walkthrough on the final branch (`http://localhost:8501`):

| Case | What Was Shown | Observed Result |
| :--- | :--- | :--- |
| Normal validation sample | Clicked **Load one existing example** (`data/processed/validation.csv`, row 0) $\rightarrow$ **Predict Loan Approval (ANN)** | Displayed predicted class, decision label, approval probability, default risk, `>= 75.0%` policy threshold, recommended action, and compliance notice. |
| CSV export & parity check | Clicked **Download this result as CSV** and verified against Python reference (`src/check_product_prediction.py`) | Exported single-row CSV matching all 16 features and model outputs (`PASS`). |
| Lower & upper age boundaries | Reloaded sample and tested `age = 18` and `age = 120` with all other 15 fields unchanged | Accepted both exact boundary values (`18` and `120`) and displayed valid predictions. |
| Out-of-range invalid input | Reloaded sample and changed `age` to `15` | Rejected input with `Invalid age '15.0'. Age must be between 18 and 120.` and withheld prediction output. |
| Invalid numeric type | Reloaded sample and changed `balance` to `abc` | Rejected input with `Feature 'balance' must be a valid number, got: abc` and withheld prediction output. |
| Missing model resilience | Historical Step 6 check (`T07`–`T08`) in isolated temporary copy on port `8502` | Displayed clear missing-model error when `ann_pipeline_model.joblib` was renamed and recovered cleanly upon restore. |
| Model vs. baseline performance | Presented saved evaluation metrics (`results/step3_metadata.json`, `report/final_report.pdf`, `presentation/project_presentation.pptx`) | Test Accuracy: `75.31%`, Precision: `77.02%`, Recall: `94.27%`, F1-Score: `0.8478` (Validation Accuracy: `75.25%`, F1: `0.8480`). |

---

## Contributions and Individual Understanding
Every member of **Team: NAME NOT FOUND** can explain the complete SC09 workflow (16-feature ingestion $\rightarrow$ `ColumnTransformer` preprocessing $\rightarrow$ `MLPClassifier(32, 16)` inference $\rightarrow$ `75.0%` policy thresholding), one key design decision, and one project limitation:

- **Ayush Dubey (`24SCSE1410094`)**
  - **Completed Work & Files**: Built the data cleaning and 70/15/15 stratified splitting pipeline (`src/prepare_data.py`), trained and bundled the neural network pipeline (`src/train_ann.py`, `models/ann_pipeline_model.joblib`), implemented input validation and inference (`src/product_predict.py`), developed the Streamlit UI (`app.py`), and authored `report/final_report.md` and `docs/STEP-6.md`–`STEP-8.md`.
  - **Design Choice & Limitation Explained**: Enforced a `>= 75.0%` approval probability cutoff to minimize costly false-approval defaults; highlights that `duration` is a post-call feature and median imputation was applied pre-split in `src/prepare_data.py`.

- **Himanshu (`24SCSE1410339`)**
  - **Completed Work & Files**: Implemented the 6 automated unit tests (`test_product_predict.py`), built the UI/CLI CSV parity script (`src/compare_step6_predictions.py`), and executed boundary, error-handling, and missing-model recovery tests (`T01`–`T10`, `data/reports/step8_final_checks.txt`).
  - **Design Choice & Limitation Explained**: Separated strict input sanitization (`validate_inputs()`) from model inference so malformed inputs fail fast before reaching `MLPClassifier`; notes that categorical fields rely on `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` rather than strict closed-set whitelists.

- **Pradhuman Dixit (`24SCSE1410272`)**
  - **Completed Work & Files**: Conducted dataset profiling and cleaning verification (`data/reports/data_quality_report.md`), verified baseline vs. ANN evaluation metrics (`results/step3_ann_metrics.csv`, `results/step3_metadata.json`), and audited metric consistency across the report and slides.
  - **Design Choice & Limitation Explained**: Used stratified splitting (`random_state=42`) to preserve class proportions across train/validation/test splits; notes that offline evaluation on 100,000 static records does not capture live macroeconomic drift or credit-bureau variables (such as CIBIL/FICO scores).

- **Vinit Sharma (`24SCSE1410006`)**
  - **Completed Work & Files**: Designed the 8-slide project presentation (`presentation/project_presentation.pptx`, `presentation/project_presentation.pdf`), documented reproducible environment setup (`README.md`, `requirements-step7-runtime.txt`), and coordinated demonstration rehearsal and showcase handover.
  - **Design Choice & Limitation Explained**: Bundled `StandardScaler` and `OrdinalEncoder` inside a single `joblib` artifact (`ann_pipeline_model.joblib`) to eliminate training-serving skew; notes that current deployment runs locally on Streamlit without multi-user concurrent load testing.

---

## Known Limitations
1. **Post-hoc feature (`duration`)**: Last contact duration is only known after a customer call ends; pre-call loan underwriting should train on pre-contact features only.
2. **Pre-split median imputation**: Missing numeric values were imputed prior to train/validation/test splitting in `src/prepare_data.py`; future versions should fit imputers strictly on training rows.
3. **Decision-support scope**: The model provides preliminary risk scoring only and does not replace formal regulatory underwriting, KYC/AML checks, or human credit committee review.

---

## Showcase and Handover Links
- **GitHub Repository**: `https://github.com/ayushdubeyjhansi/AHPV_Credit_Risk_Detection_Model`
- **Final Branch**: `https://github.com/ayushdubeyjhansi/AHPV_Credit_Risk_Detection_Model/tree/step-8-final-demo`
- **Final Report (Markdown & PDF)**: `report/final_report.md` and `report/final_report.pdf`
- **Project Presentation (8 Slides, PPTX & PDF)**: `presentation/project_presentation.pptx` and `presentation/project_presentation.pdf`
- **Saved Model Bundle**: `models/ann_pipeline_model.joblib`
- **Final Check Log**: `data/reports/step8_final_checks.txt`
- **LinkedIn Project Showcase Post**: `https://www.linkedin.com/feed/update/urn:li:ugcPost:7535197285874556928/?openCollaboratorList=false`