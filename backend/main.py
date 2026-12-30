# Money Laundering Detection - FastAPI Backend
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import PredictionResponse, TransactionInput
from src.config import FEATURE_COLUMNS
from src.model_utils import load_artifacts
from src.predict import predict_account


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline, threshold = load_artifacts()
    app.state.pipeline = pipeline
    app.state.threshold = threshold
    yield


app = FastAPI(
    title="Money Laundering Detection API",
    description="API for detecting potentially suspicious accounts.",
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
        "message": "Money Laundering Detection API is running",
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
        "feature_count": len(FEATURE_COLUMNS),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(data: TransactionInput):
    try:
        return predict_account(
            data.model_dump(),
            model_pipeline=app.state.pipeline,
            threshold=app.state.threshold,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error.",
        ) from error
