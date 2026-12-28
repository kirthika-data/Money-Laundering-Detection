# MONEY LAUNDERING DETECTION

## Enterprise-Level Modular Project Architecture

**Project type:** Supervised Machine Learning – Binary Classification

**Target variable:** `money_laundering_status`

**Application:** FastAPI backend with HTML, CSS and JavaScript frontend

This architecture keeps the complete project as one continuous modular structure. It separates notebook experimentation from reusable Python modules and connects the saved model artifacts to a validated prediction service and web interface. The structure is based on the organization and section flow of the supplied reference architecture.

---

## 1. Project root structure

```text
MONEY_LAUNDERING_DETECTION/
│
├── Dataset/
│   ├── raw/
│   │   └── original_dataset.csv
│   │
│   └── processed/
│       ├── Train_Selected_Features.csv
│       └── Test_Selected_Features.csv
│
├── notebooks/
│   ├── 01_Data_Understanding.ipynb
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 03_Data_Cleaning.ipynb
│   ├── 04_Feature_Selection.ipynb
│   ├── 05_Data_Preprocessing.ipynb
│   ├── 06_Model_Training_Comparison.ipynb
│   ├── 07_Model_Building.ipynb
│   ├── 08_Model_Evaluation.ipynb
│   └── 09_Final_Pipeline.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── feature_selection.py
│   ├── preprocessing.py
│   ├── model_training.py
│   ├── model_comparison.py
│   ├── hyperparameter_tuning.py
│   ├── threshold_tuning.py
│   ├── model_evaluation.py
│   ├── model_pipeline.py
│   └── prediction.py
│
├── models/
│   ├── final_pipeline/
│   │   └── final_money_laundering_pipeline.joblib
│   │
│   ├── preprocessing/
│   │   └── final_scaler.pkl
│   │
│   └── threshold/
│       └── final_threshold.pkl
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── schemas.py
│   └── prediction.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── Results/
│   ├── model_comparison/
│   ├── evaluation/
│   └── visualizations/
│
├── tests/
│   ├── test_prediction.py
│   └── test_api.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

**Note:** This is the proposed logical organization, not a requirement to recreate every file or notebook. Keep the existing names and locations that are already working. The raw dataset filename and notebook names above are illustrative; retain the actual filenames in your project. Move or group existing result files only when needed, and do not create duplicate copies.

---

## 2. Dataset module

The `Dataset` folder stores the original dataset and the prepared feature files used for model development and evaluation. The current project uses the target column `money_laundering_status` and a selected set of 15 input features.

**Dataset structure**

```text
Dataset/
│
├── raw/
│   └── original_dataset.csv
│
└── processed/
    ├── Train_Selected_Features.csv
    └── Test_Selected_Features.csv
```

**Purpose**

| Folder / File | Responsibility |
|---|---|
| `raw/` | Retains the original source dataset without overwriting it. |
| `processed/` | Stores cleaned and selected-feature datasets prepared for training and evaluation. |
| `Train_Selected_Features.csv` | Contains the training records and selected input columns, including the target where applicable. |
| `Test_Selected_Features.csv` | Contains the held-out records used for validation/testing according to the project split. |

**Target column:** `money_laundering_status`

**Selected input features (15):**

1. `account_activity_consistency_score`
2. `high_risk_jurisdiction_transaction_pct`
3. `customer_contact_verification_score`
4. `counterparty_data_quality_score`
5. `historical_review_quality_score`
6. `customer_profile_quality_score`
7. `source_of_funds_confidence_score`
8. `payment_service_availability_pct`
9. `days_since_last_profile_update`
10. `documentation_completeness_pct`
11. `transaction_data_coverage_pct`
12. `kyc_document_age_days`
13. `account_age_days`
14. `average_account_balance_usd`
15. `cross_border_transaction_ratio`

---

## 3. Jupyter Notebook module

Jupyter notebooks are used for data understanding, visualization, experimentation and documenting model development. The existing notebooks remain the working record of the analysis; reusable functions can be moved into `src` only when they are needed by more than one notebook or by the application.

| Notebook / Activity | Responsibility |
|---|---|
| Data understanding | Inspect dataset dimensions, columns, data types and target distribution. |
| Exploratory data analysis | Study feature distributions, relationships, correlations and class imbalance. |
| Data cleaning | Handle duplicates, missing values, invalid values and data-quality issues. |
| Feature selection | Select and verify the 15 input features used by the model. |
| Data preprocessing | Prepare features and apply the approved scaling or transformations. |
| Model training and comparison | Train Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM and CatBoost. |
| Model building and tuning | Tune the selected candidate and determine the classification threshold using validation data. |
| Model evaluation | Evaluate the final model on held-out test data using classification metrics. |
| Final pipeline | Build, save, reload and verify the final prediction artifacts. |

**Important:** The notebook names are descriptive examples. Continue with your actual notebook files, including `07_Model_Building.ipynb`, rather than creating duplicate notebooks solely to match this list.

---

## 4. Source code modular structure

The `src` folder contains reusable Python logic. Each module has a focused responsibility so the same preparation, model and prediction logic can be used consistently by notebooks and the backend.

**Source code structure**

```text
src/
│
├── __init__.py
├── config.py
├── data_loader.py
├── data_cleaning.py
├── feature_selection.py
├── preprocessing.py
├── model_training.py
├── model_comparison.py
├── hyperparameter_tuning.py
├── threshold_tuning.py
├── model_evaluation.py
├── model_pipeline.py
└── prediction.py
```

**Module responsibilities**

| Python module | Responsibility |
|---|---|
| `config.py` | Centralizes project paths, target name, selected feature names and artifact locations. |
| `data_loader.py` | Loads raw and processed datasets from the configured locations. |
| `data_cleaning.py` | Provides reusable duplicate, missing-value and data-quality handling functions. |
| `feature_selection.py` | Maintains the approved feature list and feature-order contract. |
| `preprocessing.py` | Applies the preprocessing/scaling steps used during model training. |
| `model_training.py` | Trains the candidate classification algorithms using the agreed training split. |
| `model_comparison.py` | Compares candidate models using consistent classification metrics. |
| `hyperparameter_tuning.py` | Tunes the selected model using training and validation data. |
| `threshold_tuning.py` | Selects a classification threshold using validation predictions and the chosen objective, such as F1-score. |
| `model_evaluation.py` | Generates confusion matrix, classification report, ROC-AUC and other final metrics. |
| `model_pipeline.py` | Assembles and saves the final reusable inference pipeline and associated artifacts. |
| `prediction.py` | Loads the saved artifacts, validates input features and returns prediction results. |

Keep the notebook code in place unless a function is genuinely reused by the backend or other modules. The source modules describe the intended reusable design; they do not imply that every file must be created immediately.

---

## 5. Model training and selection

The project is a binary classification problem. The target indicates whether an account is labelled as involved in money laundering (1) or not (0). The dataset is imbalanced, so model comparison should consider precision, recall and F1-score rather than relying on accuracy alone.

**Candidate algorithms**

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- CatBoost

Model selection should be based on validation results and the project's objective. Threshold tuning is performed using validation data; the held-out test set is reserved for final evaluation.

The current project records a tuned Logistic Regression threshold of approximately **0.6473** in the latest reported validation run. Treat the saved threshold artifact as the source of truth at inference time, and verify that it corresponds to the exact model artifact being loaded.

---

## 6. Evaluation module

The final model is evaluated using the held-out test dataset.

**Evaluation metrics**

| Metric | Meaning |
|---|---|
| Accuracy | Proportion of all predictions classified correctly. |
| Precision | Proportion of accounts predicted suspicious that are labelled positive. |
| Recall | Proportion of labelled suspicious accounts detected by the model. |
| F1-score | Harmonic mean of precision and recall. |
| ROC-AUC | Measures ranking performance across classification thresholds. |
| Confusion matrix | Shows true negatives, false positives, false negatives and true positives. |

**Evaluation flow**

```text
Testing Features (X_test)
          │
          ▼
      Saved Model
          │
          ▼
  Suspicious Probabilities
          │
          ▼
   Apply Saved Threshold
          │
          ▼
   Predicted Class Labels
          │
          ▼
     Compare with y_test
          │
          ▼
 Precision | Recall | F1 | ROC-AUC | Confusion Matrix
```

The reported test results for the latest Logistic Regression run were:

| Metric | Score |
|---|---:|
| Accuracy | 0.8731 |
| Precision | 0.1329 |
| Recall | 0.2674 |
| F1-score | 0.1775 |
| ROC-AUC | 0.6766 |

The recall result indicates that many labelled suspicious cases were not detected; this limitation should be stated clearly in project reporting.

Use test results for final reporting, not repeated model or threshold tuning. Store comparison tables, classification reports and plots in `Results` without overwriting the original experiment outputs.

---

## 7. Final machine learning pipeline

The final inference flow must apply the same feature order and preprocessing assumptions used during training, then generate a probability and compare it with the saved classification threshold.

**Final inference flow**

```text
New Account / Transaction Features
              │
              ▼
        Input Validation
              │
              ▼
       Feature Order Check
              │
              ▼
  Saved Preprocessing (if required)
              │
              ▼
          Trained Model
              │
              ▼
      Suspicious Probability
              │
              ▼
         Saved Threshold
              │
              ▼
     Normal / Suspicious Result
```

**Current model artifact organization**

```text
models/
│
├── final_pipeline/
│   └── final_money_laundering_pipeline.joblib
│
├── preprocessing/
│   └── final_scaler.pkl
│
└── threshold/
    └── final_threshold.pkl
```

**Artifact integration check:** Inspect what is stored inside `final_money_laundering_pipeline.joblib` before using `final_scaler.pkl` separately. If the joblib pipeline already contains the fitted scaler or other preprocessing, do not scale the input a second time. If preprocessing is external to the saved model, apply the matching scaler exactly once and in the same feature order used during training.

For reliable operation, keep the model, preprocessing artifact (when separately required) and threshold together as one versioned set. Optional metadata such as the feature list, model version, training date and validation metrics can be stored alongside the artifacts when implemented.

---

## 8. Prediction module

The prediction module provides a single reusable inference function. It receives the selected account features, validates the input and loads the saved model artifacts.

**Expected workflow**

1. Receive one account record containing all 15 required features.
2. Check that required feature names are present, values are numeric where expected, and no required value is missing.
3. Arrange the input columns in the exact feature order used during training.
4. Load the matching model pipeline and apply preprocessing exactly once.
5. Generate the suspicious probability and compare it with the saved threshold.
6. Return the predicted class, readable label and probability to the backend.

**Example interface after implementation**

```python
from src.prediction import predict_account


# result = predict_account(account_features)

# Expected result may include:
# {
#     "prediction": 1,
#     "label": "Suspicious",
#     "suspicious_probability": 0.72
# }
```

The example describes the intended interface; the exact return structure must match the implemented prediction function and the backend response schema.

---

## 9. Application module – FastAPI and frontend

The application connects the user interface to the trained model through a FastAPI backend. The frontend collects the required account features and displays the returned risk prediction.

**Backend structure**

```text
backend/
│
├── __init__.py
├── main.py
├── schemas.py
└── prediction.py
```

**Frontend structure**

```text
frontend/
│
├── index.html
├── style.css
└── script.js
```

**Application responsibilities**

| File | Responsibility |
|---|---|
| `backend/main.py` | Creates the FastAPI application, exposes the prediction endpoint and handles API responses. |
| `backend/schemas.py` | Defines and validates the request and response data structures, including the required features. |
| `backend/prediction.py` | Calls the reusable prediction function and returns its result to the API layer. |
| `frontend/index.html` | Provides the form for entering the 15 selected account features and a result area. |
| `frontend/style.css` | Defines the layout, styling, responsive behavior and visual states. |
| `frontend/script.js` | Reads form values, sends a request to FastAPI and displays the prediction response or validation error. |

The backend should return a clear result such as prediction, label and suspicious_probability. It should also handle invalid inputs and model-loading errors without exposing internal file paths or sensitive details.

A suspicious prediction is a model-generated risk flag for further human review. It is not proof that an account holder has committed a crime and should not be presented as a final legal determination.

---

## 10. Project workflow

The complete project follows the workflow below, from the original dataset to the final prediction interface.

```text
Original Dataset
       │
       ▼
Data Understanding
       │
       ▼
Exploratory Data Analysis
       │
       ▼
Data Cleaning
       │
       ▼
Feature Selection
       │
       ▼
Data Preprocessing
       │
       ▼
Train / Validation / Test Preparation
       │
       ▼
Candidate Model Training
       │
       ▼
Model Comparison
       │
       ▼
Hyperparameter Tuning
       │
       ▼
Classification Threshold Tuning
       │
       ▼
Final Model Evaluation
       │
       ▼
Save Model, Preprocessing and Threshold Artifacts
       │
       ▼
Reusable Prediction Module
       │
       ▼
FastAPI Prediction Endpoint
       │
       ▼
HTML / CSS / JavaScript Frontend
       │
       ▼
Display Normal or Suspicious Risk Result
```

---

## 11. Installation and execution

Install the project dependencies from the project root:

**Install dependencies**

```bash
pip install -r requirements.txt
```

**Core machine-learning dependencies may include:**

```text
pandas
numpy
scikit-learn
joblib
matplotlib
seaborn
xgboost
lightgbm
catboost
```

**Application dependencies:**

```text
fastapi
uvicorn
pydantic
```

Keep `requirements.txt` aligned with the packages actually used by the project and the working Python environment. Add only dependencies required by the implemented modules.

**Run the FastAPI backend from the project root:**

```bash
uvicorn backend.main:app --reload
```

Open the frontend page using the local development setup selected for the project, then submit the form to the FastAPI prediction endpoint. The endpoint path and frontend API URL must match the implementation.

---

## 12. Final architecture summary

The project follows one continuous modular machine-learning application workflow:

- **Dataset module:** Stores the original and processed datasets.
- **Notebook module:** Supports analysis, experimentation, training and evaluation.
- **