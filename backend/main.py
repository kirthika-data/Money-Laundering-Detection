
# Money Laundering Detection - FastAPI Backend

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import TransactionInput, PredictionResponse
from src.models.artifact_loader import load_artifacts
from src.pipelines.predict import predict_money_laundering


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model artifacts once when the API starts
    pipeline, threshold = load_artifacts()

    app.state.pipeline = pipeline
    app.state.threshold = threshold

    yield


app = FastAPI(
    title="Money Laundering Detection API",
    description="API for detecting potentially suspicious accounts using a Tuned LightGBM model.",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Money Laundering Detection API is running"
    }


@app.get("/health")
def health():
    loaded = (
        hasattr(app.state, "pipeline")
        and app.state.pipeline is not None
        and hasattr(app.state, "threshold")
        and app.state.threshold is not None
    )

    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "model": "Tuned LightGBM",
        "feature_count": 15,
        "classification_threshold": (
            app.state.threshold if loaded else None
        ),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(data: TransactionInput):
    try:
        input_data = pd.DataFrame([data.model_dump()])

        result = predict_money_laundering(
            input_data,
            model_pipeline=app.state.pipeline,
            threshold=app.state.threshold,
        )

        prediction = result.iloc[0]

        return {
            "money_laundering_probability": float(
                prediction["Money_Laundering_Probability"]
            ),
            "predicted_status": int(
                prediction["Predicted_Status"]
            ),
            "prediction_label": str(
                prediction["Prediction_Label"]
            ),
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error.",
        ) from error
