MONEY LAUNDERING DETECTION
Enterprise-Level Modular Project Architecture
Project type: Supervised Machine Learning – Binary Classification
Target variable: money_laundering_status
Application: FastAPI backend with HTML, CSS and JavaScript frontend
This architecture keeps the complete project as one continuous modular structure. It separates notebook experimentation from reusable Python modules and connects the saved model artifacts to a validated prediction service and web interface. The structure is based on the organization and section flow of the supplied reference architecture.

1. Project root structure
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
│   ├── preprocessing/
│   │   └── final_scaler.pkl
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
Note: This is the proposed logical organization, not a requirement to recreate every file or notebook. Keep the existing names and locations that are already working. The raw dataset filename and notebook names above are illustrative; retain the actual filenames in your project. Move or group existing result files only when needed, and do not create duplicate copies.
2. Dataset module
The Dataset folder stores the original dataset and the prepared feature files used for model development and evaluation. The current project uses the target column money_laundering_status and a selected set of 15 input features.
Dataset/
├── raw/
│   └── original_dataset.csv
└── processed/
    ├── Train_Selected_Features.csv
    └── Test_Selected_Features.csv
Purpose
•	raw/ – Retains the original source dataset without overwriting it.
•	processed/ – Stores cleaned and selected-feature datasets prepared for training and evaluation.
•	Train_Selected_Features.csv – Contains the training records and selected input columns, including the target where applicable.
•	Test_Selected_Features.csv – Contains the held-out records used for validation/testing according to the project split.
Target column: money_laundering_status.
Selected input features: account_activity_consistency_score, high_risk_jurisdiction_transaction_pct, customer_contact_verification_score, counterparty_data_quality_score, historical_review_quality_score, customer_profile_quality_score, source_of_funds_confidence_score, payment_service_availability_pct, days_since_last_profile_update, documentation_completeness_pct, transaction_data_coverage_pct, kyc_document_age_days, account_age_days, average_account_balance_usd and cross_border_transaction_ratio.
3. Jupyter Notebook module
Jupyter notebooks are used for data understanding, visualization, experimentation and documenting model development. The existing notebooks remain the working record of the analysis; reusable functions can be moved into src only when they are needed by more than one notebook or by the application.
Notebook / activity	Responsibility
Data understanding	Inspect dataset dimensions, columns, data types and target distribution.
Exploratory data analysis	Study feature distributions, relationships, correlations and class imbalance.
Data cleaning	Handle duplicates, missing values, invalid values and data-quality issues.
Feature selection	Select and verify the 15 input features used by the model.
Data preprocessing	Prepare features and apply the approved scaling or transformations.
Model training and comparison	Train Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM and CatBoost.
Model building and tuning	Tune the selected candidate and determine the classification threshold using validation data.
Model evaluation	Evaluate the final model on held-out test data using classification metrics.
Final pipeline	Build, save, reload and verify the final prediction artifacts.

Important: The notebook names are descriptive examples. Continue with your actual notebook files, including 07_Model_Building.ipynb, rather than creating duplicate notebooks solely to match this list.
4. Source code modular structure
The src folder contains reusable Python logic. Each module has a focused responsibility so the same preparation, model and prediction logic can be used consistently by notebooks and the backend.
src/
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
File	Responsibility
config.py	Centralize project paths, target name, selected feature names and artifact locations.
data_loader.py	Load raw and processed datasets from the configured locations.
data_cleaning.py	Provide reusable duplicate, missing-value and data-quality handling functions.
feature_selection.py	Maintain the approved feature list and feature-order contract.
preprocessing.py	Apply the preprocessing/scaling steps used during model training.
model_training.py	Train the candidate classification algorithms using the agreed training split.
model_comparison.py	Compare candidate models using consistent classification metrics.
hyperparameter_tuning.py	Tune the selected model using training and validation data.
threshold_tuning.py	Select a classification threshold using validation predictions and the chosen objective, such as F1-score.
model_evaluation.py	Generate confusion matrix, classification report, ROC-AUC and other final metrics.
model_pipeline.py	Assemble and save the final reusable inference pipeline and associated artifacts.
prediction.py	Load the saved artifacts, validate input features and return prediction results.

Keep the notebook code in place unless a function is genuinely reused by the backend or other modules. The source modules describe the intended reusable design; they do not imply that every file must be created immediately.
5. Model training and selection
The project is a binary classification problem. The target indicates whether an account is labelled as involved in money laundering (1) or not (0). The dataset is imbalanced, so model comparison should consider precision, recall and F1-score rather than relying on accuracy alone.
Candidate algorithms
•	Logistic Regression
•	Decision Tree
•	Random Forest
•	XGBoost
•	LightGBM
•	CatBoost
Model selection should be based on validation results and the project's objective. Threshold tuning is performed using validation data; the held-out test set is reserved for final evaluation.
The current project records a tuned Logistic Regression threshold of approximately 0.6473 in the latest reported validation run. Treat the saved threshold artifact as the source of truth at inference time, and verify that it corresponds to the exact model artifact being loaded.
6. Evaluation module
The final model is evaluated using the held-out test dataset.
Metric	Meaning
Accuracy	Proportion of all predictions classified correctly.
Precision	Proportion of accounts predicted suspicious that are labelled positive.
Recall	Proportion of labelled suspicious accounts detected by the model.
F1-score	Harmonic mean of precision and recall.
ROC-AUC	Measures ranking performance across classification thresholds.
Confusion matrix	Shows true negatives, false positives, false negatives and true positives.

Evaluation flow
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
The reported test results for the latest Logistic Regression run were accuracy 0.8731, precision 0.1329, recall 0.2674, F1-score 0.1775 and ROC-AUC 0.6766. The recall result indicates that many labelled suspicious cases were not detected; this limitation should be stated clearly in project reporting.
Use test results for final reporting, not repeated model or threshold tuning. Store comparison tables, classification reports and plots in Results without overwriting the original experiment outputs.
7. Final machine learning pipeline
The final inference flow must apply the same feature order and preprocessing assumptions used during training, then generate a probability and compare it with the saved classification threshold.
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
Current model artifact organization
models/
├── final_pipeline/
│   └── final_money_laundering_pipeline.joblib
├── preprocessing/
│   └── final_scaler.pkl
└── threshold/
    └── final_threshold.pkl
Artifact integration check: inspect what is stored inside final_money_laundering_pipeline.joblib before using final_scaler.pkl separately. If the joblib pipeline already contains the fitted scaler or other preprocessing, do not scale the input a second time. If preprocessing is external to the saved model, apply the matching scaler exactly once and in the same feature order used during training.
For reliable operation, keep the model, preprocessing artifact (when separately required) and threshold together as one versioned set. Optional metadata such as the feature list, model version, training date and validation metrics can be stored alongside the artifacts when implemented.
8. Prediction module
The prediction module provides a single reusable inference function. It receives the selected account features, validates the input and loads the saved model artifacts.
Expected workflow
•	Receive one account record containing all 15 required features.
•	Check that required feature names are present, values are numeric where expected, and no required value is missing.
•	Arrange the input columns in the exact feature order used during training.
•	Load the matching model pipeline and apply preprocessing exactly once.
•	Generate the suspicious probability and compare it with the saved threshold.
•	Return the predicted class, readable label and probability to the backend.
Example interface after implementation
from src.prediction import predict_account

# result = predict_account(account_features)
# Expected result may include:
# {
#     "prediction": 1,
#     "label": "Suspicious",
#     "suspicious_probability": 0.72
# }
The example describes the intended interface; the exact return structure must match the implemented prediction function and the backend response schema.
9. Application module – FastAPI and frontend
The application connects the user interface to the trained model through a FastAPI backend. The frontend collects the required account features and displays the returned risk prediction.
backend/
├── __init__.py
├── main.py
├── schemas.py
└── prediction.py

frontend/
├── index.html
├── style.css
└── script.js
File	Responsibility
backend/main.py	Create the FastAPI application, expose the prediction endpoint and handle API responses.
backend/schemas.py	Define and validate the request and response data structures, including the required features.
backend/prediction.py	Call the reusable prediction function and return its result to the API layer.
frontend/index.html	Provide the form for entering the 15 selected account features and a result area.
frontend/style.css	Define the layout, styling, responsive behavior and visual states.
frontend/script.js	Read form values, send a request to FastAPI and display the prediction response or validation error.

The backend should return a clear result such as prediction, label and suspicious_probability. It should also handle invalid inputs and model-loading errors without exposing internal file paths or sensitive details.
A suspicious prediction is a model-generated risk flag for further human review. It is not proof that an account holder has committed a crime and should not be presented as a final legal determination.
10. Project workflow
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
11. Installation and execution
Install the project dependencies from the project root:
pip install -r requirements.txt
Core machine-learning dependencies may include:
pandas
numpy
scikit-learn
joblib
matplotlib
seaborn
xgboost
lightgbm
catboost
Application dependencies:
fastapi
uvicorn
pydantic
Keep requirements.txt aligned with the packages actually used by the project and the working Python environment. Add only dependencies required by the implemented modules.
Run the FastAPI backend from the project root:
uvicorn backend.main:app --reload
Open the frontend page using the local development setup selected for the project, then submit the form to the FastAPI prediction endpoint. The endpoint path and frontend API URL must match the implementation.
12. Final architecture summary
The project follows one continuous modular machine-learning application workflow:
•	Dataset module: stores the original and processed datasets.
•	Notebook module: supports analysis, experimentation, training and evaluation.
•	Source module: contains reusable data, model, threshold and prediction functions.
•	Model module: stores the final model pipeline and the matching preprocessing and threshold artifacts.
•	Results module: stores model comparisons, evaluation reports and visualizations.
•	Backend module: validates requests and exposes the prediction service through FastAPI.
•	Frontend module: collects account features and displays the model output.
•	Tests module: checks prediction behavior and API request/response handling as tests are added.
The central application flow is: validated account features → saved preprocessing and model → suspicious probability → saved threshold → prediction response → frontend display. The architecture is a proposed modular organization based on the supplied reference and the project details available; it does not claim that every suggested module, test or interface feature has already been implemented.
