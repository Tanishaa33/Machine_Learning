from pathlib import Path
import joblib

from sklearn.ensemble import GradientBoostingRegressor

from src.preprocessing import preprocess_data

from src.feature_engineering import (
    apply_feature_engineering,
    fit_feature_transformers,
    transform_features
)


# PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "medical_insurance_model.pkl"


# BEST MODEL CONFIGURATION
BEST_MODEL_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_split": 10,
    "min_samples_leaf": 4,
    "subsample": 0.8,
    "max_features": "sqrt",
    "random_state": 42
}


#  CREATE BEST MODEL

def create_best_model():

    model = GradientBoostingRegressor(
        **BEST_MODEL_PARAMS
    )

    return model


# TRAIN BEST MODEL

def train_best_model(X_train, y_train):

    model = create_best_model()

    model.fit(X_train, y_train)

    print("\nModel training completed successfully.")

    return model


#  SAVE MODEL AND PREPROCESSING ARTIFACTS
def save_model_bundle(
    model,
    encoder,
    scaler,
    preprocessing_info,
    feature_names
):

    model_bundle = {
        "model": model,
        "encoder": encoder,
        "scaler": scaler,
        "preprocessing_info": preprocessing_info,
        "feature_names": feature_names,
        "model_name": "Tuned Gradient Boosting Regressor",
        "model_parameters": BEST_MODEL_PARAMS
    }

    joblib.dump(model_bundle, MODEL_PATH)

    print("\nModel and preprocessing artifacts saved.")
    print(f"Saved location: {MODEL_PATH}")


#  COMPLETE TRAINING PIPELINE
# 

def run_training_pipeline():


    print("\nLoading and preprocessing dataset...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessing_info
    ) = preprocess_data()

    print("\nTraining data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    # Apply feature engineering
    print("\nApplying feature engineering...")

    X_train = apply_feature_engineering(X_train)

    # Fit transformers only on training data
    print("Fitting encoder and scaler...")

    encoder, scaler = fit_feature_transformers(X_train)

    # Transform training data
    X_train_processed = transform_features(
        X_train,
        encoder,
        scaler
    )

    print(
        "\nProcessed training shape:",
        X_train_processed.shape
    )

    # Train only the selected model
    model = train_best_model(
        X_train_processed,
        y_train
    )

    # Save all required artifacts
    save_model_bundle(
        model=model,
        encoder=encoder,
        scaler=scaler,
        preprocessing_info=preprocessing_info,
        feature_names=list(X_train_processed.columns)
    )


# MAIN

if __name__ == "__main__":

    run_training_pipeline()
