# Money Laundering Detection

## Modular Project Structure, Integration and Implementation

**Project Type:** Machine Learning – Classification  
**Domain:** Financial Services  
**Model Type:** Binary Classification

The project focuses on identifying potentially suspicious accounts using selected account assessment and transaction-related features. Six machine learning algorithms are evaluated, and a final model pipeline is saved for future application integration.

---

## 1. Root Project Structure

```text
Money_Laundering_Detection/
│
├── Dataset/
│
├── notebooks/
│
├── src/
│
├── models/
│
├── Results/
│
├── backend/
│
├── frontend/
│
├── documentation/
│
├── .gitignore
├── README.md
├── requirements.txt
├── app.py
└── test.py
```

## 2. Dataset Structure

```text
Dataset/
│
├── raw/
│   └── Money_Laundering_Detection.csv
│
├── processed/
│   ├── Cleaned_Money_Laundering_Detection.csv
│   └── Feature_Engineered_Money_Laundering.csv
│
└── split/
    ├── Train_Selected_Features.csv
    └── Test_Selected_Features.csv
```

**Files and organization:**

- `raw/` – Original dataset.
- `processed/` – Cleaned and feature-engineered datasets.
- `split/` – Training and testing datasets containing selected features.

## 3. Jupyter Notebook Structure

```text
notebooks/
│
├── 01_Data_Cleaning.ipynb
├── 01_Data_Quantity.ipynb
├── 02_Data_Cleaning.ipynb
├── 03_Data_Preprocessing.ipynb
├── 04_Exploratory_Data_Analysis.ipynb
├── 05_Feature_Engineering.ipynb
├── 06_Feature_Selection.ipynb
└── 07_Model_Building.ipynb
```

**Notebook workflow:**

| Notebook | Work performed |
|---|---|
| `01_Data_Cleaning` | Initial data inspection and cleaning |
| `01_Data_Quantity` | Dataset dimensions and distribution |
| `02_Data_Cleaning` | Additional cleaning operations |
| `03_Data_Preprocessing` | Data preprocessing |
| `04_Exploratory_Data_Analysis` | Exploratory data analysis |
| `05_Feature_Engineering` | Feature engineering |
| `06_Feature_Selection` | Feature selection |
| `07_Model_Building` | Model training, comparison, tuning, evaluation and pipeline saving |

## 4. Source Code Structure

```text
src/
│
├── __init__.py
├── config.py
├── data_loader.py
├── preprocessing.py
└── model_utils.py
```

**Files created and changes made:**

| File | Changes |
|---|---|
| `__init__.py` | Created to initialize the src package. |
| `config.py` | Added project paths, dataset paths, model artifact paths, target column, selected features and class labels. |
| `data_loader.py` | Created for reusable dataset-loading operations. |
| `preprocessing.py` | Created for feature validation and preprocessing operations. |
| `model_utils.py` | Created for model, pipeline and threshold-loading utilities. |

**Configuration maintained in `config.py`:**

- Project root path.
- Dataset directory path.
- Models directory path.
- Results directory path.
- Final pipeline path.
- Trained model path.
- Scaler path.
- Threshold path.
- Target column: `money_laundering_status`.
- 15 selected feature names.
- Normal Account and Suspicious Account class labels.

## 5. Model Artifacts Structure

```text
models/
│
├── final_pipeline/
│   └── final_money_laundering_pipeline.joblib
│
├── trained_model/
│   └── final_money_laundering_model.pkl
│
├── preprocessing/
│   └── final_scaler.pkl
│
└── threshold/
    └── final_threshold.pkl
```

**Files organized:**

| Folder | File |
|---|---|
| `final_pipeline/` | `final_money_laundering_pipeline.joblib` |
| `trained_model/` | `final_money_laundering_model.pkl` |
| `preprocessing/` | `final_scaler.pkl` |
| `threshold/` | `final_threshold.pkl` |

The Joblib pipeline is the primary artifact intended for prediction integration. The separate model, scaler and threshold files are retained.

## 6. Results Structure

```text
Results/
│
├── model_comparison/
│   ├── All_Algorithms_Comparison.csv
│   ├── Final_All_Algorithms_Comparison.csv
│   └── Final_Model_Comparison.csv
│
└── model_evaluation/
    ├── Classification_Report.csv
    └── Final_Model_Metrics.csv
```

**Files organized:**

- `All_Algorithms_Comparison.csv`
- `Final_All_Algorithms_Comparison.csv`
- `Final_Model_Comparison.csv`
- `Classification_Report.csv`
- `Final_Model_Metrics.csv`

**Additional visualizations planned:**

```text
Results/
└── visualizations/
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── algorithm_comparison.png
    └── feature_importance.png
```

These PNG files are proposed outputs and should be added only after generating and saving the plots.

## 7. Machine Learning Algorithms

The following algorithms are included in the model-building notebook:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost
5. LightGBM
6. CatBoost

Model comparison focuses on Accuracy, Precision, Recall, F1-score and ROC-AUC. F1-score is particularly important because the dataset has an imbalanced target distribution.

## 8. Selected Features

The final model uses 15 selected input features.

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

**Target column:** `money_laundering_status`

- `0` – Normal Account
- `1` – Potentially Suspicious Account

`account_id` is not included as a model input.

## 9. Backend Structure – Planned

The backend will be developed using FastAPI.

```text
backend/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── prediction_schema.py
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   └── prediction_service.py
│   │
│   └── api/
│       ├── __init__.py
│       └── prediction.py
│
├── tests/
│   └── test_prediction_api.py
│
├── requirements.txt
└── README.md
```

**Files planned:**

- `main.py` – FastAPI application entry point.
- `config.py` – Backend configuration and model paths.
- `prediction_schema.py` – Prediction input and output validation.
- `prediction_service.py` – Model loading and prediction logic.
- `prediction.py` – Prediction API endpoint.
- `test_prediction_api.py` – API testing.

## 10. Frontend Structure – Planned

The frontend will use HTML, CSS and vanilla JavaScript.

```text
frontend/
│
├── index.html
│
├── pages/
│   └── prediction.html
│
├── assets/
│   ├── css/
│   │   └── style.css
│   │
│   └── js/
│       ├── config.js
│       ├── api.js
│       └── prediction.js
│
├── README.md
└── .gitignore
```

**Files planned:**

- `index.html` – Main application page.
- `prediction.html` – Account prediction form.
- `style.css` – Frontend styling.
- `config.js` – API configuration.
- `api.js` – Backend API communication.
- `prediction.js` – Form handling and prediction result display.

## 11. Testing Structure – Planned

```text
tests/
│
├── test_data_loader.py
├── test_preprocessing.py
├── test_model_utils.py
└── test_prediction.py
```

These files will be used to test dataset loading, preprocessing, model loading and prediction functionality.

## 12. Documentation Structure

```text
documentation/
│
├── Project_Overview.docx
├── Dataset_Description.docx
├── Model_Documentation.docx
└── Application_Documentation.docx
```

These are proposed documentation files for the project. They have not yet been created.

## 13. Integration Architecture

The planned integration connects the existing machine learning components with the future application.

```text
Dataset
   |
   v
Jupyter Notebooks
   |
   v
Model Development
   |
   v
Final Model Pipeline
   |
   v
models/
   |
   v
src/ Utilities
   |
   v
FastAPI Backend
   |
   v
Prediction API
   |
   v
HTML / CSS / JavaScript
   |
   v
Prediction Result
```

**Integration components:**

1. Dataset files are accessed from `Dataset/`.
2. Notebooks perform model development.
3. Reusable modules are maintained in `src/`.
4. Final artifacts are stored in `models/`.
5. FastAPI will load the final pipeline and threshold.
6. The frontend will submit account features to the API.
7. The backend will return the classification result.

## 14. Implementation Workflow

### Machine Learning Implementation

```text
Data Collection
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
Model Training
      |
      v
Model Comparison
      |
      v
Threshold Selection
      |
      v
Final Evaluation
      |
      v
Pipeline Saving
```

### Application Implementation – Planned

```text
Backend Setup
      |
      v
Model Integration
      |
      v
Prediction API Development
      |
      v
Input Validation
      |
      v
Frontend Development
      |
      v
API Connection
      |
      v
Application Testing
      |
      v
Final Application
```

## 15. Current Project Status

| Component | Status |
|---|---|
| Dataset organization | Completed |
| Notebook organization | Completed |
| Data preprocessing and feature selection | Completed |
| Model training and comparison | Completed |
| Source code modularization | Created |
| Model artifact organization | Completed |
| Results organization | Completed |
| Backend development | Pending |
| Frontend development | Pending |
| Testing modules | Pending |
| Documentation files | Pending |
| Full application integration | Pending |

## 16. Final Project Structure Summary

The project currently contains the organized dataset, Jupyter notebooks, reusable source code modules, saved model artifacts and evaluation results.

The next stage is to implement the FastAPI backend and frontend, integrate the saved Joblib pipeline, connect the prediction API and test the complete application.

The final application will classify an account as either a Normal Account or a Potentially Suspicious Account. The prediction will serve as a screening indicator for further human review rather than definitive confirmation of money laundering.
