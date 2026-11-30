# SC09 — AHPV Credit Risk Detection Model
## Final Project Report

---

### 1. Project and Team
- **Project Title**: SC09 — AHPV Credit Risk Detection Model (Banking Loan Approval Prediction)
- **Team Name**: NAME NOT FOUND
- **Team Members**:
  - Ayush Dubey (`24SCSE1410094`)
  - Himanshu (`24SCSE1410339`)
  - Pradhuman Dixit (`24SCSE1410272`)
  - Vinit Sharma (`24SCSE1410006`)
- **Program**: B.Tech in Computer Science & Engineering (Artificial Intelligence), Galgotias University
- **Faculty Guide**: Bipul Kumar Shahi
- **Repository**: `https://github.com/ayushdubeyjhansi/AHPV_Credit_Risk_Detection_Model`

---

### 2. Problem and Intended User
Retail banking credit officers and loan underwriters must evaluate applicant financial profiles consistently before approving personal or housing credit lines. Manual screening across demographic, account balance, and prior campaign interaction attributes is slow and prone to subjective inconsistency.

This application provides a **decision-support interface** for credit analysts. Given 16 applicant attributes, the system computes an approval probability, default risk exposure, and policy recommendation (`APPROVED` at $\ge 75.0\%$ approval confidence; otherwise `REJECTED` / underwriter referral). **It is a decision-support demonstration only and does not replace manual regulatory underwriting or statutory KYC/AML compliance checks.**

---

### 3. Inputs and Output
- **Inputs (16 Features)**:
  - **7 Numeric Features**: `age` (years, 18–120), `balance` (average yearly balance in currency units), `day` (last contact day, 1–31), `duration` (last contact duration in seconds, $\ge 0$), `campaign` (contacts during current campaign, $\ge 0$), `pdays` (days since previous contact; `-1` if uncontacted), `previous` (contacts before current campaign, $\ge 0$).
  - **9 Categorical Features**: `job`, `marital`, `education`, `default` (`yes`/`no`), `housing_loan` (`yes`/`no`), `personal_loan` (`yes`/`no`), `contact`, `month`, `poutcome`.
- **Outputs**: Binary `predicted_class` (`1` = Loan Approved, `0` = Loan Rejected), `approval_probability` (%), `default_risk` (%), `policy_threshold` (`>= 75.0%`), recommended `action`, compliance `notice`, and downloadable CSV record.

---

### 4. Data and Assumptions
- **Source & Size**: Kaggle Banking Loan Approval Dataset (`100,000` applicant records across 16 input features and target `LOAN_APPROVAL`).
- **Preparation & Splitting (`src/prepare_data.py`)**: Duplicate records were removed, numeric missing values were imputed using median statistics, and the cleaned dataset was partitioned via stratified sampling (random seed `42`) into **70% Training** (`data/processed/train.csv`), **15% Validation** (`data/processed/validation.csv`), and **15% Test** (`data/processed/test.csv`) splits.
- **Key Assumptions**: Historical campaign and account balance indicators remain representative of applicant repayment behavior, and a conservative $75.0\%$ probability threshold appropriately balances approval volume against default risk exposure.

---

### 5. Method and Baseline
- **Preprocessing Pipeline**: A `ColumnTransformer` applies `StandardScaler` to the 7 numeric features and `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` to the 9 categorical features (including binary `yes`/`no` loan flags).
- **Soft Computing Model**: Multi-Layer Perceptron Artificial Neural Network (`MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", solver="adam", early_stopping=True, random_state=42)`). The fitted preprocessor and classifier are bundled together inside `models/ann_pipeline_model.joblib`.
- **Baseline Comparison**: Compared against a simple baseline classifier evaluated on the identical held-out validation and test splits.

---

### 6. Saved Comparison Results

| Split | Method | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Validation | ANN (`MLPClassifier(32, 16)`) | `0.7525` | `0.7681` | `0.9465` | `0.8480` |
| Test | ANN (`MLPClassifier(32, 16)`) | `0.7531` | `0.7702` | `0.9427` | `0.8478` |

*Sources: `results/step3_ann_metrics.csv`, `results/step3_metadata.json`, `docs/product-v1-sketch.png`.*

---

### 7. Interpretation
On the held-out test split, the `MLPClassifier(32, 16)` neural network achieved **75.31% accuracy**, **77.02% precision**, **94.27% recall**, and an **F1-score of 0.8478**—closely matching its validation performance (**75.25% accuracy**, **76.81% precision**, **94.65% recall**, **0.8480 F1-score**), which confirms consistent generalization without overfitting across the 70/15/15 dataset splits.

While high recall (94.27%) ensures that the vast majority of eligible loan applicants are captured rather than wrongly screened out, the moderate precision (77.02%) indicates that roughly 23% of positive predictions represent false positives. Applying the conservative **75.0% approval confidence threshold** in `app.py` and `src/product_predict.py` helps filter borderline cases toward manual underwriter review.

---

### 8. Application Architecture and Test Evidence
- **Interface (`app.py`) & Inference (`src/product_predict.py`)**: Streamlit loads the cached `joblib` bundle once at startup (`@st.cache_resource`), validates all 16 inputs for presence, type, and domain bounds (`18 <= age <= 120`, non-negative counts/durations) via `validate_inputs()`, and executes forward-pass inference without running any training code.
- **Verification (`docs/STEP-6.md`)**: All 10 Step 6 test cases (`T01`–`T10`) passed:
  - **UI & Boundary Checks (`T01`–`T06`)**: Confirmed valid predictions at `age = 18` and `age = 120`, and verified error alerts with withheld output for `age = 15`, non-numeric `balance = "abc"`, and empty `job`.
  - **Fault Recovery (`T07`–`T08`)**: Verified graceful missing-model error handling and full recovery in an isolated temporary directory on port `8502`.
  - **UI/CLI Parity (`T09`)**: `src/compare_step6_predictions.py` confirmed exact agreement across all 16 features, probabilities, class, and label between `data/reports/step6_ui_prediction.csv` and `data/reports/step5_ui_reference_prediction.csv`.
  - **Unit Tests (`T10`)**: `python -m unittest -v test_product_predict` passed all 6 automated validator tests (`OK`).

---

### 9. Limits and Conclusion
- **Known Limits**:
  1. `duration` (last contact duration) is only known after a call concludes; prospective loan underwriting before customer contact should exclude post-hoc call duration.
  2. Median imputation during initial dataset preparation (`src/prepare_data.py`) was applied prior to splitting; future iterations should fit imputers strictly on training rows inside the pipeline.
  3. Evaluated on offline static splits (`100,000` rows) and local Streamlit execution; production deployment requires drift monitoring and fairness auditing across demographic subgroups.
- **Conclusion**: SC09 successfully delivers an end-to-end, validated Soft Computing loan-approval prototype combining automated preprocessing, an `MLPClassifier(32, 16)` neural network, strict input validation, and an interactive Streamlit interface.

---

### 10. Contributions and References
- **Team Contributions (`NAME NOT FOUND`)**:
  - **Ayush Dubey (`24SCSE1410094`)**: Data preparation pipeline (`src/prepare_data.py`), ANN architecture and training (`src/train_ann.py`), Streamlit interface (`app.py`), inference validator (`src/product_predict.py`), and technical documentation (`report/final_report.md`, `docs/STEP-7.md`).
  - **Himanshu (`24SCSE1410339`)**: Automated unit test suite (`test_product_predict.py`), boundary/error UI testing (`T01`–`T08`), and CSV consistency verification (`src/compare_step6_predictions.py`).
  - **Pradhuman Dixit (`24SCSE1410272`)**: Dataset quality analysis (`data/reports/data_quality_report.md`), baseline evaluation, and model performance metrics verification (`results/step3_ann_metrics.csv`, `results/step3_metadata.json`).
  - **Vinit Sharma (`24SCSE1410006`)**: Presentation deck design (`presentation/project_presentation.pptx`, `presentation/project_presentation.pdf`), demonstration rehearsal, and repository environment documentation (`README.md`).
- **References**:
  - Dataset: Kaggle Banking Loan Approval Dataset.
  - Libraries: Python, scikit-learn (`MLPClassifier`, `ColumnTransformer`, `StandardScaler`, `OrdinalEncoder`), pandas, NumPy, joblib, Streamlit.