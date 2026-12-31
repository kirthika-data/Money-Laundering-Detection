# MONEY LAUNDERING DETECTION

## Enterprise-Level Modular Project Architecture

**Project Type:** Supervised Machine Learning – Binary Classification  
**Target Variable:** `money_laundering_status`  
**Backend:** FastAPI  
**Frontend:** HTML, CSS and JavaScript  
**Machine Learning Model:** Tuned LightGBM  
**Application:** Account-Level Money Laundering Risk Classification

---

## 1. Project Architecture

The Money Laundering Detection project follows a modular architecture that separates data management, machine learning, model artifacts, backend services, frontend components, testing and documentation.

The architecture is designed to support maintainability, scalability, code reusability and independent development of different application components.

### Complete Project Structure

```text
Money_Laundering_Detection/
│
├── Dataset/
│   ├── raw/
│   │   └── Money_Laundering_Detection.csv
│   │
│   ├── processed/
│   │   ├── Cleaned_Money_Laundering_Detection.csv
│   │   ├── Preprocessed_Money_Laundering_Detection.csv
│   │   └── Feature_Engineered_Money_Laundering.csv
│   │
│   └── split/
│       ├── Train_Selected_Features.csv
│       └── Test_Selected_Features.csv
│
├── notebooks/
│   ├── 01_Data_Quantity.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Data_Preprocessing.ipynb
│   ├── 04_Exploratory_Data_Analysis.ipynb
│   ├── 05_Feature_Engineering.ipynb
│   ├── 06_Feature_Selection.ipynb
│   └── 07_Model_Building.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py
│   │   └── data_cleaning.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── preprocessing.py
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   ├── feature_engineering.py
│   │   └── feature_selection.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── artifact_loader.py
│   │   └── model_utils.py
│   │
│   └── pipelines/
│       ├── __init__.py
│       ├── pipeline.py
│       └── predict.py
│
├── models/
│   ├── final_pipeline/
│   │   └── final_money_laundering_pipeline.joblib
│   │
│   └── threshold/
│       └── final_threshold.pkl
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── schemas.py
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── logging_config.py
│   │   └── exceptions.py
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── v1/
│   │       ├── __init__.py
│   │       ├── router.py
│   │       └── endpoints/
│   │           ├── __init__.py
│   │           ├── prediction.py
│   │           └── health.py
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── prediction_service.py
│   │   └── validation_service.py
│   │
│   ├── ml_integration/
│   │   ├── __init__.py
│   │   ├── model_loader.py
│   │   └── predictor.py
│   │
│   └── utils/
│       ├── __init__.py
│       └── response_handler.py
│
├── frontend/
│   ├── index.html
│   ├── dashboard.html
│   ├── prediction.html
│   │
│   ├── pages/
│   │   ├── account_prediction.html
│   │   └── model_information.html
│   │
│   ├── components/
│   │   ├── navbar.html
│   │   ├── sidebar.html
│   │   ├── account_input.html
│   │   └── prediction_result.html
│   │
│   └── assets/
│       ├── css/
│       │   ├── main.css
│       │   ├── dashboard.css
│       │   ├── prediction.css
│       │   └── responsive.css
│       │
│       ├── js/
│       │   ├── config.js
│       │   ├── api.js
│       │   ├── main.js
│       │   ├── dashboard.js
│       │   └── prediction.js
│       │
│       └── images/
│           └── logo.png
│
├── Results/
│   ├── eda/
│   │   └── plots/
│   │
│   ├── feature_selection/
│   │   └── plots/
│   │
│   ├── model_comparison/
│   │   ├── All_Algorithms_Comparison.csv
│   │   ├── Final_All_Algorithms_Comparison.csv
│   │   └── Final_Model_Comparison.csv
│   │
│   └── model_evaluation/
│       ├── Classification_Report.csv
│       └── Final_Model_Metrics.csv
│
├── tests/
│   ├── __init__.py
│   ├── test_prediction.py
│   ├── test_preprocessing.py
│   ├── test_model_integration.py
│   └── test_prediction_api.py
│
├── documentation/
│   └── Money_Laundering_Detection_Modular_Structure.md
│
├── scripts/
│   ├── run_prediction.py
│   └── run_backend.py
│
├── logs/
│   └── .gitkeep
│
├── requirements.txt
├── README.md
└── .gitignore
```

**Implementation note:** The structure includes existing modules and planned modules. Planned files and folders will be created as their functionality is developed. Existing working files should not be duplicated or moved unnecessarily.

---

## 2. Dataset Module

The `Dataset/` directory stores the original dataset and the datasets generated during the data preparation and machine learning workflow.

| Directory | Responsibility |
|---|---|
| `Dataset/raw/` | Stores the original dataset without modification. |
| `Dataset/processed/` | Stores cleaned, preprocessed and feature-engineered datasets. |
| `Dataset/split/` | Stores the selected training and test datasets. |

The target variable is:

`money_laundering_status`

The target column is excluded from the model input features.

---

## 3. Jupyter Notebook Module

The `notebooks/` directory contains the complete machine learning experimentation workflow.

| Notebook | Responsibility |
|---|---|
| `01_Data_Quantity.ipynb` | Dataset dimensions, columns, data types and target distribution. |
| `02_Data_Cleaning.ipynb` | Missing values, duplicate records and data quality checks. |
| `03_Data_Preprocessing.ipynb` | Data preparation and preprocessing. |
| `04_Exploratory_Data_Analysis.ipynb` | Data distributions, relationships and visualizations. |
| `05_Feature_Engineering.ipynb` | Creation of additional predictive features. |
| `06_Feature_Selection.ipynb` | Feature selection and evaluation of selected features. |
| `07_Model_Building.ipynb` | Model training, comparison, tuning and evaluation. |

Notebooks are used for experimentation. Reusable code is maintained separately in the `src/` package.

---

## 4. Reusable Source Code Module

The `src/` directory contains reusable machine learning functionality.

| Module | Responsibility |
|---|---|
| `config.py` | Defines project paths, feature names, target name and model configuration. |
| `data/data_loader.py` | Loads datasets from configured locations. |
| `data/data_cleaning.py` | Provides reusable data-cleaning functions. |
| `preprocessing/preprocessing.py` | Validates and prepares model input features. |
| `features/feature_engineering.py` | Creates engineered features. |
| `features/feature_selection.py` | Maintains the selected feature list and feature order. |
| `models/artifact_loader.py` | Loads the saved model pipeline and threshold. |
| `models/model_utils.py` | Provides model probability prediction and threshold application. |
| `pipelines/pipeline.py` | Coordinates the complete prediction workflow. |
| `pipelines/predict.py` | Provides the reusable prediction entry point. |

### Prediction Pipeline

```text
Input Account Features
        |
        v
Feature Selection
        |
        v
Input Validation
        |
        v
Saved LightGBM Pipeline
        |
        v
Probability Prediction
        |
        v
Classification Threshold
        |
        v
Prediction Result
```

---

## 5. Model Training and Selection

The project uses supervised binary classification to identify accounts that may be associated with money laundering.

The candidate algorithms evaluated during model development include:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- CatBoost

Model selection considers:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

The final saved model is the tuned LightGBM pipeline.

The selected classification threshold is stored separately and loaded during prediction.

Validation data is used for model selection and threshold tuning. The held-out test dataset is reserved for final evaluation.

---

## 6. Model Artifacts Module

The `models/` directory stores the final trained machine learning artifacts.

```text
models/
├── final_pipeline/
│   └── final_money_laundering_pipeline.joblib
│
└── threshold/
    └── final_threshold.pkl
```

| Artifact | Responsibility |
|---|---|
| `final_money_laundering_pipeline.joblib` | Stores the final trained LightGBM pipeline. |
| `final_threshold.pkl` | Stores the selected classification threshold. |

The saved pipeline and threshold must be loaded together.

The application must use the same feature names, feature order and model artifacts used during training.

---

## 7. Backend Module – FastAPI

The `backend/` directory contains the API and application logic.

FastAPI provides endpoints for receiving account information, validating requests and returning machine learning predictions.

### Backend Structure

```text
backend/
├── main.py
├── schemas.py
│
├── core/
│   ├── config.py
│   ├── logging_config.py
│   └── exceptions.py
│
├── api/
│   └── v1/
│       ├── router.py
│       └── endpoints/
│           ├── prediction.py
│           └── health.py
│
├── services/
│   ├── prediction_service.py
│   └── validation_service.py
│
├── ml_integration/
│   ├── model_loader.py
│   └── predictor.py
│
└── utils/
    └── response_handler.py
```

| Module | Responsibility |
|---|---|
| `main.py` | Initializes the FastAPI application. |
| `schemas.py` | Defines request and response data structures. |
| `core/config.py` | Manages backend configuration. |
| `core/logging_config.py` | Configures application logging. |
| `api/v1/router.py` | Registers API routes. |
| `api/v1/endpoints/prediction.py` | Handles prediction requests. |
| `api/v1/endpoints/health.py` | Provides API health status. |
| `services/prediction_service.py` | Coordinates prediction requests. |
| `services/validation_service.py` | Validates account input. |
| `ml_integration/model_loader.py` | Loads the saved machine learning artifacts. |
| `ml_integration/predictor.py` | Executes model predictions. |
| `utils/response_handler.py` | Structures API responses. |

The existing `backend/main.py` and `backend/schemas.py` remain in place while the modular backend is developed.

---

## 8. Frontend Module – HTML, CSS and JavaScript

The `frontend/` directory contains the user interface.

The frontend communicates with the FastAPI backend through HTTP requests using JavaScript.

### Frontend Structure

```text
frontend/
├── index.html
├── dashboard.html
├── prediction.html
│
├── pages/
│   ├── account_prediction.html
│   └── model_information.html
│
├── components/
│   ├── navbar.html
│   ├── sidebar.html
│   ├── account_input.html
│   └── prediction_result.html
│
└── assets/
    ├── css/
    │   ├── main.css
    │   ├── dashboard.css
    │   ├── prediction.css
    │   └── responsive.css
    │
    ├── js/
    │   ├── config.js
    │   ├── api.js
    │   ├── main.js
    │   ├── dashboard.js
    │   └── prediction.js
    │
    └── images/
        └── logo.png
```

| Module | Responsibility |
|---|---|
| HTML pages | Define the application interface and page structure. |
| CSS files | Manage styling, layouts and responsive design. |
| `config.js` | Stores the backend API base URL. |
| `api.js` | Handles HTTP requests to FastAPI. |
| `main.js` | Handles shared frontend functionality. |
| `dashboard.js` | Manages dashboard interactions. |
| `prediction.js` | Collects account inputs and displays prediction results. |
| Components | Provide reusable interface sections. |

---

## 9. Backend–Frontend Integration

The frontend sends account feature values to the FastAPI prediction endpoint.

The backend validates the request, calls the saved LightGBM pipeline and returns the prediction response.

### Application Flow

```text
User
 |
 v
HTML Account Input Form
 |
 v
JavaScript API Request
 |
 v
FastAPI Prediction Endpoint
 |
 v
Request Schema Validation
 |
 v
Prediction Service
 |
 v
Saved LightGBM Pipeline
 |
 v
Probability Calculation
 |
 v
Classification Threshold
 |
 v
JSON Prediction Response
 |
 v
JavaScript Result Handling
 |
 v
HTML Prediction Result
```

### Example Prediction Response

```json
{
    "money_laundering_probability": 0.85,
    "predicted_status": 1,
    "prediction_label": "Suspicious"
}
```

The response format must match the implemented `PredictionResponse` schema.

A suspicious prediction is a model-generated risk indicator for further human review. It is not proof of criminal activity.

---

## 10. Results Module

The `Results/` directory stores the outputs generated during analysis and model evaluation.

| Directory | Responsibility |
|---|---|
| `Results/eda/` | EDA plots and visualizations. |
| `Results/feature_selection/` | Feature selection plots and analysis. |
| `Results/model_comparison/` | Model comparison results. |
| `Results/model_evaluation/` | Final model evaluation reports. |

These files provide supporting evidence for model development and evaluation.

---

## 11. Testing Module

The `tests/` directory contains automated tests.

```text
tests/
├── __init__.py
├── test_prediction.py
├── test_preprocessing.py
├── test_model_integration.py
└── test_prediction_api.py
```

| Test File | Responsibility |
|---|---|
| `test_prediction.py` | Tests prediction outputs and input validation. |
| `test_preprocessing.py` | Tests feature validation and preprocessing. |
| `test_model_integration.py` | Tests model artifact loading and prediction integration. |
| `test_prediction_api.py` | Tests FastAPI endpoints. |

Testing is performed to verify that individual modules and the complete prediction workflow behave as expected.

---

## 12. Documentation Module

The `documentation/` directory stores technical documentation.

```text
documentation/
└── Money_Laundering_Detection_Modular_Structure.md
```

Documentation describes the project architecture, module responsibilities, workflow and application integration.

---

## 13. Application Execution

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Start FastAPI Backend

Run from the project root:

```bash
uvicorn backend.main:app --reload
```

### Access API Documentation

```text
http://127.0.0.1:8000/docs
```

### Start Frontend

The HTML frontend can be served using a local development server or through FastAPI static-file hosting.

The frontend API configuration must point to the running FastAPI backend.

---

## 14. Complete Project Workflow

```text
Original Dataset
       |
       v
Data Quantity Analysis
       |
       v
Data Cleaning
       |
       v
Data Preprocessing
       |
       v
Exploratory Data Analysis
       |
       v
Feature Engineering
       |
       v
Feature Selection
       |
       v
Model Building
       |
       v
Model Comparison and Tuning
       |
       v
Final Model Evaluation
       |
       v
Save Model Artifacts
       |
       v
Reusable Prediction Pipeline
       |
       v
FastAPI Backend
       |
       v
HTML, CSS and JavaScript Frontend
       |
       v
Display Prediction Results
```

---

## 15. Future Enhancements

The architecture can be extended with additional functionality as the application develops.

Potential future modules include:

- User authentication and access control.
- Database integration for storing prediction history.
- Account and transaction management.
- Batch prediction.
- Risk alerts and investigation management.
- Audit logging.
- Model monitoring.
- Reporting and dashboard analytics.
- Docker-based deployment.

These features are optional extensions and are not considered implemented until their corresponding functionality is developed and tested.

---

## 16. Architecture Summary

The Money Laundering Detection project is divided into the following major modules:

1. **Dataset Module:** Manages raw and processed datasets.
2. **Notebook Module:** Supports data analysis and model experimentation.
3. **Source Code Module:** Contains reusable machine learning functionality.
4. **Model Artifacts Module:** Stores the trained LightGBM pipeline and classification threshold.
5. **Backend Module:** Provides prediction APIs using FastAPI.
6. **Frontend Module:** Provides the user interface using HTML, CSS and JavaScript.
7. **Results Module:** Stores model comparisons and evaluation reports.
8. **Testing Module:** Verifies individual components and application functionality.
9. **Documentation Module:** Maintains technical and architectural documentation.

### Final Application Architecture

```text
       FRONTEND
   HTML + CSS + JavaScript
             |
             v
        FASTAPI
         BACKEND
             |
             v
     PREDICTION SERVICE
             |
             v
      LIGHTGBM PIPELINE
             |
             v
    CLASSIFICATION THRESHOLD
             |
             v
      PREDICTION RESULT
             |
             v
        FRONTEND
```

This modular architecture separates machine learning, backend processing and frontend presentation while allowing each component to be developed, tested and maintained independently.