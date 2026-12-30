# MONEY LAUNDERING DETECTION

## Enterprise-Level Modular Project Architecture

**Project type:** Supervised Machine Learning — Binary Classification  
**Target variable:** `money_laundering_status`  
**Application:** FastAPI backend with a Streamlit frontend  
**Project focus:** Account-level money laundering risk classification

This document describes an enterprise-style modular architecture for the Money Laundering Detection project. It separates data, notebooks, reusable machine-learning code, model artifacts, results, backend APIs, and the frontend application.

The project currently includes data files, notebooks, result folders, and backend files. Sections marked **[PLANNED]** describe modules that can be added as the application is developed. Existing working filenames and locations should be retained unless there is a clear reason to reorganize them.

## 1. Project Root Structure

```text
Money_Laundering_Detection/
│
├── Dataset/
│   ├── raw/
│   │   └── Money_Laundering_Detection.csv
│   ├── processed/
│   │   ├── Cleaned_Money_Laundering_Detection.csv
│   │   └── Preprocessed_Money_Laundering_Detection.csv
│   └── Feature_Engineered_Money_Laundering.csv
│
├── notebooks/
│   ├── 01_Data_Quantity.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Data_Preprocessing.ipynb
│   ├── 04_Exploratory_Data_Analysis.ipynb
│   ├── 05_Feature_Engineering.ipynb
│   ├── 06_Feature_Selection.ipynb
│   ├── 07_Model_Building.ipynb
│   └── catboost_info/
│
├── src/                                      [PLANNED]
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   ├── cleaning.py
│   │   └── preprocessing.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── engineering.py
│   │   └── selection.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── training.py
│   │   ├── comparison.py
│   │   ├── tuning.py
│   │   └── evaluation.py
│   └── pipeline/
│       ├── __init__.py
│       └── prediction.py
│
├── models/                                   [PLANNED]
│   ├── final_pipeline/
│   ├── preprocessing/
│   └── metadata/
│
├── backend/
│   ├── __init__.py
│   ├── main.py                               # Existing
│   ├── schemas.py                            # Existing
│   └── app/                                  [PLANNED MODULAR LAYOUT]
│       ├── __init__.py
│       ├── main.py
│       ├── api/
│       │   └── v1/
│       │       ├── endpoints/
│       │       │   ├── prediction.py
│       │       │   └── health.py
│       │       └── router.py
│       ├── config/
│       │   └── settings.py
│       ├── core/
│       │   ├── logging.py
│       │   └── ml/
│       │       └── model_loader.py
│       ├── services/
│       │   ├── prediction_service.py
│       │   ├── feature_validation_service.py
│       │   └── model_inference_service.py
│       ├── schemas/
│       │   ├── account_schema.py
│       │   └── prediction_schema.py
│       └── utils/
│           └── feature_utils.py
│
├── frontend/                                 [PLANNED]
│   ├── app.py
│   ├── pages/
│   │   ├── dashboard/
│   │   ├── prediction/
│   │   └── model_information/
│   ├── components/
│   │   ├── account_input/
│   │   ├── prediction_result/
│   │   └── dashboard/
│   ├── services/
│   │   └── prediction_api.py
│   ├── config/
│   │   └── settings.py
│   ├── assets/
│   │   ├── css/
│   │   ├── images/
│   │   └── icons/
│   └── tests/                                [PLANNED IF REQUIRED]
│
├── Results/
│   ├── feature_selection/
│   │   └── plots/
│   ├── model_comparison/
│   └── evaluation/
│
├── tests/                                    [PLANNED]
│   ├── backend/
│   │   ├── test_prediction_api.py
│   │   └── test_health_api.py
│   └── frontend/
│       └── test_prediction_ui.py
│
├── documentation/
│   └── Money_Laundering_Detection_Modular_Structure.md
│
├── requirements.txt
├── README.md
└── .gitignore
```

**Structure note:** Keep existing files in their current working locations. The proposed `src/`, `models/`, modular backend, frontend, and tests folders can be added as their functionality is implemented. Do not create duplicate notebooks or duplicate dataset files just to match this example.

## 2. Dataset Module

The `Dataset/` directory stores the original source data and the processed datasets used for analysis and model development.

```text
Dataset/
├── raw/
│   └── Money_Laundering_Detection.csv
├── processed/
│   ├── Cleaned_Money_Laundering_Detection.csv
│   └── Preprocessed_Money_Laundering_Detection.csv
└── Feature_Engineered_Money_Laundering.csv
```

| Location | Responsibility |
|---|---|
| `Dataset/raw/` | Keeps the original dataset unchanged. |
| `Dataset/processed/` | Stores cleaned and preprocessed datasets. |
| `Feature_Engineered_Money_Laundering.csv` | Stores data containing features created during feature engineering. |

**Target column:** `money_laundering_status`

Use the feature names and target values present in the actual dataset. Exclude the target column from model input features.

## 3. Jupyter Notebook Module

The notebooks contain the project’s data analysis, experimentation, visualizations, and model-building work.

| Notebook | Responsibility |
|---|---|
| `01_Data_Quantity.ipynb` | Review dataset dimensions, columns, data types, missing values, and target distribution. |
| `02_Data_Cleaning.ipynb` | Inspect duplicates, missing values, invalid values, and data-quality issues. |
| `03_Data_Preprocessing.ipynb` | Prepare model inputs and apply required preprocessing. |
| `04_Exploratory_Data_Analysis.ipynb` | Explore feature distributions, relationships, correlations, and class imbalance. |
| `05_Feature_Engineering.ipynb` | Create or transform features for modeling. |
| `06_Feature_Selection.ipynb` | Select and review the input features used by the model. |
| `07_Model_Building.ipynb` | Train, compare, tune, and evaluate candidate models. |

Use notebooks for exploration and experiments. Move code into `src/` when it needs to be reused by multiple notebooks or by the application.

### CatBoost Training Logs

`notebooks/catboost_info/` contains files generated during CatBoost training, such as training metrics and timing logs. These files can remain in the project while they are useful for inspecting training progress. They are not required as input to the prediction application.

## 4. Reusable Source Code Module

The proposed `src/` package contains reusable machine-learning logic. Each module has a focused responsibility.

| Module | Responsibility |
|---|---|
| `src/config.py` | Defines shared project paths, target name, feature names, and artifact locations. |
| `src/data/loader.py` | Loads raw and processed datasets. |
| `src/data/cleaning.py` | Provides reusable data-cleaning functions. |
| `src/data/preprocessing.py` | Applies the transformations used during model training. |
| `src/features/engineering.py` | Creates or transforms model features. |
| `src/features/selection.py` | Maintains the selected feature list and expected feature order. |
| `src/models/training.py` | Trains candidate classification models. |
| `src/models/comparison.py` | Compares models using consistent data splits and metrics. |
| `src/models/tuning.py` | Tunes model parameters or a classification threshold using validation data. |
| `src/models/evaluation.py` | Produces final evaluation metrics and reports. |
| `src/pipeline/prediction.py` | Loads the model artifacts, validates prediction input, and returns a result. |

Create these modules as reusable functionality is introduced. The proposed tree does not imply that every file already exists.

## 5. Model Training and Selection

This project is a binary classification problem. The target, `money_laundering_status`, identifies whether an account is labelled as suspicious or non-suspicious.

Candidate algorithms may include:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- CatBoost

Because the dataset is imbalanced, compare models using precision, recall, F1-score, and ROC-AUC in addition to accuracy. Select the final model based on validation results and the project’s detection objective.

Use validation data for model selection and threshold tuning. Reserve the held-out test data for final evaluation.

## 6. Evaluation Module

Evaluate the selected model on held-out test data.

| Metric | Meaning |
|---|---|
| Accuracy | Proportion of all predictions classified correctly. |
| Precision | Proportion of accounts predicted suspicious that are labelled positive. |
| Recall | Proportion of labelled suspicious accounts detected by the model. |
| F1-score | Harmonic mean of precision and recall. |
| ROC-AUC | Measures the model’s ranking performance across classification thresholds. |
| Confusion matrix | Shows true negatives, false positives, false negatives, and true positives. |

### Evaluation Flow

```text
Held-Out Test Features
          │
          ▼
     Saved Model
          │
          ▼
 Suspicious Probabilities
          │
          ▼
 Apply Selected Threshold
          │
          ▼
  Predicted Class Labels
          │
          ▼
 Compare with Test Labels
          │
          ▼
Metrics and Evaluation Report
```

Store evaluation reports, model comparison tables, and plots in `Results/`. Keep test data reserved for final reporting rather than repeated model or threshold tuning.

## 7. Model Artifacts and Inference Pipeline

The application should load the model and any required preprocessing artifacts as a matching set.

```text
models/
├── final_pipeline/
│   └── final_money_laundering_pipeline.joblib
├── preprocessing/
│   └── final_scaler.pkl
└── metadata/
    └── model_metadata.json
```

These artifact names are examples for the proposed layout. Use the actual names of the saved artifacts in the project.

Inspect whether the saved pipeline already contains preprocessing such as scaling. Apply preprocessing exactly once and preserve the same feature order used during training. Keep metadata such as the feature list, model version, and training details alongside the matching model artifacts when available.

## 8. Prediction Module

The prediction module provides one reusable path from validated account data to the model result.

### Expected Workflow

1. Receive an account record with all required model input features.
2. Check that required feature names are present and values are valid.
3. Arrange the input columns in the exact order expected by the model.
4. Apply the matching preprocessing, if required.
5. Generate the suspicious probability.
6. Apply the selected classification threshold.
7. Return the predicted class, readable label, and probability.

Example response:

```json
{
  "prediction": 1,
  "label": "Suspicious",
  "suspicious_probability": 0.72
}
```

The actual response structure must match the implemented backend schema.

## 9. Application Module — FastAPI Backend and Streamlit Frontend

The application is divided into two modules. The FastAPI backend provides prediction endpoints. The Streamlit frontend collects account information, sends it to the API, and displays the prediction result.

### 9.1 Backend Module — FastAPI

```text
backend/                                     [PARTIALLY EXISTING; MODULAR LAYOUT PLANNED]
└── app/
    ├── __init__.py
    ├── main.py
    │
    ├── api/
    │   └── v1/
    │       ├── endpoints/
    │       │   ├── prediction.py
    │       │   └── health.py
    │       └── router.py
    │
    ├── config/
    │   └── settings.py
    │
    ├── core/
    │   ├── logging.py
    │   └── ml/
    │       └── model_loader.py
    │
    ├── services/
    │   ├── prediction_service.py
    │   ├── feature_validation_service.py
    │   └── model_inference_service.py
    │
    ├── schemas/
    │   ├── account_schema.py
    │   └── prediction_schema.py
    │
    └── utils/
        └── feature_utils.py
```

| File or folder | Responsibility |
|---|---|
| `backend/app/main.py` | Creates the FastAPI application and registers API routes. |
| `backend/app/api/v1/endpoints/prediction.py` | Defines the prediction endpoint. |
| `backend/app/api/v1/endpoints/health.py` | Provides an endpoint for checking whether the API is running. |
| `backend/app/api/v1/router.py` | Groups and registers API endpoints. |
| `backend/app/config/settings.py` | Stores backend settings and configured paths. |
| `backend/app/core/logging.py` | Configures application logging. |
| `backend/app/core/ml/model_loader.py` | Loads the model and matching preprocessing artifacts. |
| `backend/app/services/prediction_service.py` | Coordinates a prediction request and prepares the response. |
| `backend/app/services/feature_validation_service.py` | Checks input feature names, values, and order. |
| `backend/app/services/model_inference_service.py` | Runs inference using the loaded model. |
| `backend/app/schemas/account_schema.py` | Defines the account feature input schema. |
| `backend/app/schemas/prediction_schema.py` | Defines the prediction response schema. |
| `backend/app/utils/feature_utils.py` | Provides shared feature-related helper functions. |

The project currently has `backend/main.py` and `backend/schemas.py`. The tree above is a proposed modular organization. If adopted, move or split the existing code into the corresponding `backend/app/` modules and update imports and run commands to match.

### 9.2 Frontend Module — Streamlit

```text
frontend/                                    [PLANNED]
├── app.py
│
├── pages/
│   ├── dashboard/
│   ├── prediction/
│   └── model_information/
│
├── components/
│   ├── account_input/
│   ├── prediction_result/
│   └── dashboard/
│
├── services/
│   └── prediction_api.py
│
├── config/
│   └── settings.py
│
├── assets/
│   ├── css/
│   ├── images/
│   └── icons/
│
└── tests/                                   [PLANNED IF REQUIRED]
```

| File or folder | Responsibility |
|---|---|
| `frontend/app.py` | Starts the Streamlit application and assembles the main interface. |
| `frontend/pages/dashboard/` | Contains dashboard pages and summary views. |
| `frontend/pages/prediction/` | Contains the account prediction page. |
| `frontend/pages/model_information/` | Presents suitable information about the model and its output. |
| `frontend/components/account_input/` | Collects account feature values from the user. |
| `frontend/components/prediction_result/` | Displays the predicted label and suspicious probability. |
| `frontend/components/dashboard/` | Holds reusable dashboard interface components. |
| `frontend/services/prediction_api.py` | Sends prediction requests to FastAPI and handles responses or connection errors. |
| `frontend/config/settings.py` | Stores frontend settings, including the backend API base URL. |
| `frontend/assets/` | Stores interface styles and visual assets. |
| `frontend/tests/` | Holds frontend tests if they are added. |

### 9.3 Backend–Frontend Prediction Flow

```text
User enters account features
            │
            ▼
Streamlit account input
            │
            ▼
Frontend API service sends request
            │
            ▼
FastAPI prediction endpoint
            │
            ▼
Request schema validation
            │
            ▼
Prediction service
            │
            ▼
Model and preprocessing artifacts
            │
            ▼
Prediction response returned
            │
            ▼
Streamlit displays the result
```

The response should follow the implemented API schema and include a prediction label and suspicious probability when available. A suspicious prediction is a model-generated risk flag for further human review. It is not proof of criminal activity or a legal determination.

## 10. Project Workflow

```text
Original Dataset
       │
       ▼
Data Quantity and Quality Review
       │
       ▼
Data Cleaning
       │
       ▼
Exploratory Data Analysis
       │
       ▼
Feature Engineering and Selection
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
Model Comparison and Tuning
       │
       ▼
Final Test Evaluation
       │
       ▼
Save Matching Model Artifacts
       │
       ▼
Reusable Prediction Module
       │
       ▼
FastAPI Prediction Endpoint
       │
       ▼
Streamlit Frontend
       │
       ▼
Display Prediction Result
```

## 11. Dependencies and Execution

Keep dependencies aligned with the modules actually implemented in the project.

Possible machine-learning dependencies:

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

Possible application dependencies:

```text
fastapi
uvicorn
pydantic
streamlit
requests
```

Install project dependencies from the project root:

```bash
pip install -r requirements.txt
```

If the FastAPI application instance is defined as `app` in `backend/main.py`, run it from the project root with:

```bash
uvicorn backend.main:app --reload
```

Run the Streamlit frontend in another terminal after `frontend/app.py` has been implemented:

```bash
streamlit run frontend/app.py
```

The frontend API base URL must match the host and port used by FastAPI. Update the FastAPI command if the app instance is moved to another module.

## 12. Architecture Summary

The project is organized into these modules:

- **Dataset module:** Stores the source and prepared datasets.
- **Notebook module:** Supports analysis, experimentation, and model development.
- **Source module:** Contains reusable data, feature, model, and prediction logic.
- **Model module:** Stores the final model and matching preprocessing artifacts.
- **Results module:** Stores comparisons, evaluation reports, and visualizations.
- **Backend module:** Validates requests and exposes prediction endpoints through FastAPI.
- **Frontend module:** Collects account inputs and displays prediction results through Streamlit.
- **Tests module:** Holds backend and frontend tests as testing is added.
- **Documentation module:** Stores architecture and project documentation.

The central application flow is:

```text
Validated Account Features
        → Matching Preprocessing and Model
        → Suspicious Probability
        → Classification Threshold
        → Prediction Response
        → Frontend Result
```

This is a proposed modular architecture for the Money Laundering Detection project. Existing files remain the source of truth. Add planned modules as their functionality is implemented, and keep application outputs consistent with the model and preprocessing artifacts used during training.