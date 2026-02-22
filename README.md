# ICU Patient Outcome Prediction — Data & AI 5 Machine Learning Project

**Authors:** Maria Alexandra Miron Gavril, Yannis Ftiti, Ervin Lepic
**Program:** Applied Computer Science & AI, Karel de Grote University College
**Course:** Data & AI 5, Machine Learning
**Academic Year:** 2025–2026

---

## Project Overview

This project predicts **in-hospital mortality** of ICU patients using structured **Electronic Health Record (EHR)** data.
It implements a **complete, end-to-end machine learning workflow**: from data preparation and feature engineering to model selection, evaluation, and deployment. 
It follows industry-grade standards for **reproducibility, interpretability, and fairness**.

---

## Dataset

* **Records:** 3,600 ICU stays
* **Features:** 120 clinical variables (demographics, vitals, labs, scores, procedural indicators)
* **Target:** `In-hospital_death` (1 = deceased, 0 = survived)

### Key feature groups

* **Demographics:** Age, Gender, Height, Weight, ICU unit type (CCU, CSRU, SICU)
* **Severity Scores:** SAPS-I, SOFA
* **Vitals:** Heart rate, GCS, MAP, RespRate, SaO₂, Temperature (first/last/min/max/median)
* **Labs:** Lactate, Creatinine, Bilirubin, BUN, WBC, Platelets, etc.
* **Procedural:** Ventilation, urine output

All preprocessing steps ensure **no data leakage**, and the pipeline remains **clinically interpretable**.

---

## Project Structure

```
data5_machinelearning/
│
├── data/
│   ├── raw/               # original ICU data (X_train_2025.csv, y_train_2025.csv)
│   ├── processed/         # split + cleaned datasets
│   └── final/             # preprocessed matrices ready for modeling
│
├── models/
│   ├── preprocessing_pipeline.pkl
│   └── final_model.joblib
│
├── notebooks/
│   ├── 00_DatasetSplit.ipynb   # stratified split + save subsets
│   ├── 01_EDA.ipynb            # exploratory data analysis
│   ├── 02_DataProcessing.ipynb # feature cleaning + pipeline definition
│   ├── 03_ModelTraining.ipynb  # model selection, cross-validation, tuning
│   ├── 04_Evaluation.ipynb     # test set evaluation, visualization, reflection
│   └── 05_Deployment.ipynb     # FastAPI REST deployment
│
├── reports/
│   ├── final_metrics.csv
│   ├── selected_threshold.json
│   └── figures/ (confusion matrix, ROC, PR)
│
└── api/
    ├── app.py
    └── example_payload.json
```

---

## How to Reproduce

```bash
python -m venv .venv
source .venv/bin/activate        # .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Then execute notebooks sequentially:

1) **00_DatasetSplit.ipynb**
→ Performs an 80/20 stratified train-test split on ICU data and saves to `data/processed/`.

2) **01_EDA.ipynb**
→ Conducts train-only exploratory data analysis: missingness, distributions, skewness, outliers, and feature correlations.

3) **02_DataProcessing.ipynb**
→ Builds a reproducible preprocessing pipeline:

* Drops redundant or low-signal features.
* Creates clinically meaningful derived ratios:
  *BMI*, *Shock Index*, *PaO₂/FiO₂*, *BUN/Creatinine*.
* Caps extreme outliers, log-transforms skewed variables.
* Adds missingness indicators (>40%).
* Imputes medians and scales features via `RobustScaler`.
  → Saves clean datasets under `data/final/` and the pipeline as `models/preprocessing_pipeline.pkl`.

4) **03_ModelTraining.ipynb**
→ Evaluates seven classifiers:
`Dummy`, `Logistic Regression`, `Random Forest`, `LightGBM`, `XGBoost`, `SVM`, `Naive Bayes`.
→ Uses 5-fold **Stratified Cross-Validation** with F1 as the main metric.
→ **Logistic Regression** achieves the best balance of recall and interpretability.
→ Final model saved as `models/final_model.joblib`.

5) **04_Evaluation.ipynb**
→ Loads the final model and evaluates it on the unseen test set:
**F1**, **Precision**, **Recall**, **Accuracy**, **ROC-AUC**, **PR-AUC**.
→ Generates and saves figures: Confusion Matrix, ROC, and Precision–Recall Curves.
→ Provides critical reflection on recall–precision trade-offs and clinical implications.

6) **05_Deployment.ipynb**
→ Packages the trained model + preprocessing pipeline into a **FastAPI** app exposing:

* `/health` → API status
* `/schema` → expected feature list
* `/predict` → probability & class prediction
  → Validates via `TestClient` and generates runnable `api/app.py`.
  → The API can be launched with:

```bash
uvicorn api.app:app --reload --port 8000
```

and accessed at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

---

## Modeling Summary

| Model                   | Mean F1 (CV) | ROC-AUC   | Precision | Recall    | Comments                                            |
| ----------------------- | ------------ | --------- | --------- | --------- | --------------------------------------------------- |
| **Logistic Regression** | **0.491**    | **0.855** | 0.362     | **0.764** | Best overall balance; interpretable and high recall |
| **LightGBM**            | 0.482        | 0.849     | **0.553** | 0.428     | Strong precision, lower recall                      |
| **SVM**                 | 0.480        | 0.822     | 0.368     | 0.691     | Consistent, slower to train                         |
| **Naive Bayes**         | 0.461        | 0.821     | 0.369     | 0.614     | Simple baseline, stable                             |
| **XGBoost**             | 0.444        | 0.844     | 0.586     | 0.358     | Conservative; higher precision, low sensitivity     |
| **Dummy**               | 0.134        | 0.493     | 0.129     | 0.139     | Random baseline reference                           |
| **Random Forest**       | 0.091        | 0.848     | 0.762     | 0.050     | Overfit; fails to generalize                        |

**Selected Model:** Logistic Regression
**Decision threshold:** 0.15 (recall-optimized for ICU use)

---

## Clinical Interpretation

**Logistic Regression** coefficients show mortality risk increases with:

* Low GCS (neurological deterioration)
* High BUN & Creatinine (renal dysfunction)
* Advanced age
* High heart rate and low MAP (hemodynamic instability)

These align with clinical intuition, supporting the model’s interpretability and trustworthiness.

---

## Ethical & Practical Considerations

* **Recall prioritized** to reduce missed high-risk cases (false negatives).
* **Transparency:** all features are interpretable and medically relevant.
* **Fairness:** demographic bias controlled by excluding sensitive variables from thresholding.
* **Clinical disclaimer:** outputs support, not replace, professional judgment.

---

## Deployment Summary

**FastAPI endpoints:**

* `/health` → returns `{ "status": "ok" }`
* `/schema` → returns feature names (n=55)
* `/predict` → expects JSON payload; returns:

  ```json
  {
    "probability": 0.74,
    "prediction": 1,
    "threshold": 0.15,
    "explanation": "prediction = 1 if probability >= threshold else 0"
  }
  ```

**Server start command:**

```bash
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload
```

Then open **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)** for Swagger UI.

---

## Status Summary

| Stage                         | Notebook          | Status                                |
| ----------------------------- | ----------------- | ------------------------------------- |
| 0. Dataset Split              | 00_DatasetSplit   | ✅ complete                            |
| 1. Data Exploration (EDA)     | 01_EDA            | ✅ complete                            |
| 2. Data Processing & Pipeline | 02_DataProcessing | ✅ complete                            |
| 3. Model Training & Selection | 03_ModelTraining  | ✅ complete (Logistic Regression best) |
| 4. Evaluation & Reflection    | 04_Evaluation     | ✅ complete                            |
| 5. Deployment (API)           | 05_Deployment     | ✅ complete (FastAPI live demo)        |

---

## References

* KdG *Data & AI 5* Machine Learning lecture material
* scikit-learn 1.5.2 documentation
* FastAPI 0.115.0 documentation
* MIMIC-III Clinical Database (for variable structure inspiration)

---

# AI Tools Log 

1. Tools Used
   - ChatGPT (OpenAI GPT-5, 2025)
   - Claude
   - GitHub Copilot (Visual Studio Code / PyCharm suggestions)

2. Purpose of Use
   - Documentation support: README, .gitignore, requirements.txt
   - Code scaffolding and structure suggestions (EDA template, pipeline setup)
   - Writing assistance for comments and markdown cells
   - Grammar and formatting help (non-technical)

3. Scope of Use
   - No AI-generated data was used.
   - No automated model selection or hyperparameter tuning was performed by AI tools.
   - All final code, parameters, and interpretations were manually verified and executed by the us.

4. Ethical Considerations
   - Transparency: This file discloses all uses of AI.
   - Responsibility: Human verification was performed for all code and outputs.
   - Academic Integrity: AI assistance was limited to allowed forms of support (clarification, formatting, and structure).

5. Verification
   All final results, metrics, and interpretations have been reviewed for correctness and reproducibility.
