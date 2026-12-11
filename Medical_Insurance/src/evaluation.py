
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.preprocessing import preprocess_data

from src.feature_engineering import (
    apply_feature_engineering,
    transform_features
)


# PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "medical_insurance_model.pkl"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# FEATURE TRANSFORMATION

def prepare_processed_features(X, encoder, scaler, feature_names):

    # Apply feature engineering
    X_engineered = apply_feature_engineering(X.copy())

    # Transform using saved encoder and scaler
    X_processed = transform_features(
        X_engineered,
        encoder,
        scaler
    )

    # Ensure correct feature order
    X_processed = X_processed.reindex(
        columns=feature_names,
        fill_value=0
    )

    return X_processed


# MODEL EVALUATION
def evaluate_model():

    print("\n" + "=" * 60)
    print("STARTING MODEL EVALUATION")
    print("=" * 60)

    
    # 1. LOAD TRAINED MODEL

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    gb_model = bundle["model"]

    encoder = bundle["encoder"]

    scaler = bundle["scaler"]

    feature_names = bundle["feature_names"]

    print("\nModel loaded successfully.")
    print("Model:", bundle["model_name"])


    
    # 2. LOAD AND PREPROCESS DATA

    X_train, X_test, y_train, y_test, preprocessing_info = (
        preprocess_data()
    )

    print("\nData preprocessing completed.")

    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)


    # 3. FEATURE ENGINEERING AND TRANSFORMATION

    X_train_processed = prepare_processed_features(
        X_train,
        encoder,
        scaler,
        feature_names
    )

    X_test_processed = prepare_processed_features(
        X_test,
        encoder,
        scaler,
        feature_names
    )

    print("\nFeature transformation completed.")

    print("Processed training shape:", X_train_processed.shape)
    print("Processed testing shape:", X_test_processed.shape)


    
    # 4. TRAINING AND TESTING PREDICTIONS

    train_predict = gb_model.predict(X_train_processed)

    test_predict = gb_model.predict(X_test_processed)


    # 5. TRAINING AND TESTING R2 SCORES
    
    train_r2 = r2_score(y_train, train_predict)

    test_r2 = r2_score(y_test, test_predict)

    gap = train_r2 - test_r2


    print("OVERFITTING AND UNDERFITTING ANALYSIS")
  
    print(f"Training R2 Score : {train_r2:.4f}")
    print(f"Testing R2 Score  : {test_r2:.4f}")
    print(f"Performance Gap   : {gap:.4f}")


    # 6. MODEL GENERALIZATION CHECK

    if gap > 0.10 and train_r2 > 0.80:

        performance_status = "Overfitting"
        print("\nModel is Overfitting.")

    elif train_r2 < 0.70 and test_r2 < 0.70:

        performance_status = "Underfitting"
        print("\nModel is Underfitting.")

    elif (
        abs(gap) <= 0.10
        and train_r2 >= 0.70
        and test_r2 >= 0.70
    ):

        performance_status = "Generalizing Well"
        print("\nModel is Generalizing Well.")

    else:

        performance_status = "Needs Further Investigation"
        print("\nModel Performance Needs Further Investigation.")


    # 7. TEST SET PERFORMANCE METRICS

    mae = mean_absolute_error(y_test, test_predict)

    mse = mean_squared_error(y_test, test_predict)

    rmse = np.sqrt(mse)

    test_r2_final = r2_score(y_test, test_predict)

    print("FINAL TEST SET PERFORMANCE")

    print(f"MAE  : {mae:.4f}")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {test_r2_final:.4f}")


    # 8. SAVE EVALUATION METRICS
    

    metrics = {
        "model_name": bundle["model_name"],
        "training_r2": float(train_r2),
        "testing_r2": float(test_r2),
        "performance_gap": float(gap),
        "performance_status": performance_status,
        "test_mae": float(mae),
        "test_mse": float(mse),
        "test_rmse": float(rmse),
        "test_r2": float(test_r2_final)
    }

    metrics_path = OUTPUT_DIR / "evaluation_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)


    # 9. SAVE TEST PREDICTIONS

    predictions_df = pd.DataFrame({
        "Actual_Charges": np.asarray(y_test),
        "Predicted_Charges": test_predict,
        "Prediction_Error": (
            np.asarray(y_test) - test_predict
        )
    })

    predictions_path = OUTPUT_DIR / "test_predictions.csv"

    predictions_df.to_csv(
        predictions_path,
        index=False
    )


    # 10. ACTUAL VS PREDICTED PLOT
    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        test_predict,
        alpha=0.6
    )

    min_value = min(
        np.min(y_test),
        np.min(test_predict)
    )

    max_value = max(
        np.max(y_test),
        np.max(test_predict)
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual Insurance Charges")
    plt.ylabel("Predicted Insurance Charges")

    plt.title("Actual vs Predicted Insurance Charges")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "actual_vs_predicted.png"
    )

    plt.close()

    # 11. RESIDUAL PLOT
    

    residuals = np.asarray(y_test) - test_predict

    plt.figure(figsize=(8, 6))

    plt.scatter(
        test_predict,
        residuals,
        alpha=0.6
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel("Predicted Insurance Charges")
    plt.ylabel("Residuals")

    plt.title("Residual Plot")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "residual_plot.png"
    )

    plt.close()


    
    # 12. FINAL OUTPUT

    print("RESULTS SAVED SUCCESSFULLY")

    print("Metrics:", metrics_path)
    print("Predictions:", predictions_path)
    print("Actual vs Predicted:", OUTPUT_DIR / "actual_vs_predicted.png")
    print("Residual Plot:", OUTPUT_DIR / "residual_plot.png")

    print("\nEvaluation completed successfully.")


# MAIN
if __name__ == "__main__":

    evaluate_model()
