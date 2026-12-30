
import joblib

from src.config import MODEL_PATH


def load_trained_model():
    """Load the saved final Tuned LightGBM model."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Final model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    print("Final trained model loaded successfully.")

    return model


if __name__ == "__main__":
    load_trained_model()
