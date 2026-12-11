
"""
Feature Engineering Module
Medical Insurance Cost Prediction

Responsibilities:
1. Create age groups.
2. Create BMI categories.
3. Convert smoker into numerical values.
4. Create smoker-BMI interaction feature.
5. Apply OneHotEncoding to categorical features.
6. Apply StandardScaler to numerical features.
7. Return processed DataFrames with feature names.
"""

import pandas as pd
import numpy as np

from sklearn.preprocessing import OneHotEncoder, StandardScaler


# FEATURE CONFIGURATION

NUMERICAL_FEATURES = [
    "age",
    "bmi",
    "children",
    "smoker_numeric",
    "smoker_bmi"
]

CATEGORICAL_FEATURES = [
    "sex",
    "smoker",
    "region",
    "age_group",
    "bmi_category"
]


# AGE GROUP FEATURE

def create_age_group(df):

    df = df.copy()

    def age_group(age):

        if age <= 25:
            return "Young"

        elif age <= 40:
            return "adult"

        elif age <= 60:
            return "Middles_Aged"

        else:
            return "senior"

    df["age_group"] = df["age"].apply(age_group)

    return df


#  BMI CATEGORY FEATURE

def create_bmi_category(df):
    df = df.copy()

    def bmi_category(bmi):

        if bmi < 18.5:
            return "Underweight"

        elif bmi < 25:
            return "Normal"

        elif bmi < 30:
            return "Overweight"

        else:
            return "Obese"

    df["bmi_category"] = df["bmi"].apply(bmi_category)

    return df


# SMOKER NUMERICAL FEATURE

def create_smoker_numeric(df):

    df = df.copy()

    smoker_mapping = {
        "yes": 1,
        "no": 0
    }

    df["smoker_numeric"] = df["smoker"].map(smoker_mapping)

    return df


# SMOKER-BMI INTERACTION FEATURE

def create_smoker_bmi(df):

    df = df.copy()

    df["smoker_bmi"] = (
        df["bmi"] * df["smoker_numeric"]
    )

    return df


# APPLY ALL FEATURE ENGINEERING

def apply_feature_engineering(df):

    df = create_age_group(df)

    df = create_bmi_category(df)

    df = create_smoker_numeric(df)

    df = create_smoker_bmi(df)

    return df


#  ENCODING AND SCALING

def fit_feature_transformers(X_train):

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    scaler = StandardScaler()

    # Fit encoder on training categorical features
    encoder.fit(
        X_train[CATEGORICAL_FEATURES]
    )

    # Fit scaler on training numerical features
    scaler.fit(
        X_train[NUMERICAL_FEATURES]
    )

    return encoder, scaler


#  TRANSFORM FEATURES

def transform_features(X, encoder, scaler):

    X = X.copy()

    # Numerical scaling
    X_scaled = scaler.transform(
        X[NUMERICAL_FEATURES]
    )

    # Categorical encoding
    X_encoded = encoder.transform(
        X[CATEGORICAL_FEATURES]
    )

    # Combine both feature arrays
    X_processed = np.concatenate(
        [X_scaled, X_encoded],
        axis=1
    )

    # Generate feature names
    feature_names = (
        NUMERICAL_FEATURES
        + list(
            encoder.get_feature_names_out(
                CATEGORICAL_FEATURES
            )
        )
    )

    # Convert into DataFrame
    X_processed = pd.DataFrame(
        X_processed,
        columns=feature_names,
        index=X.index
    )

    return X_processed


#  COMPLETE FEATURE ENGINEERING PIPELINE

def prepare_features(X_train, X_test):

    # Create features
    X_train = apply_feature_engineering(X_train)

    X_test = apply_feature_engineering(X_test)

    # Fit transformers only on training data
    encoder, scaler = fit_feature_transformers(X_train)

    # Transform training and testing data
    X_train_processed = transform_features(
        X_train,
        encoder,
        scaler
    )

    X_test_processed = transform_features(
        X_test,
        encoder,
        scaler
    )

    return (
        X_train_processed,
        X_test_processed,
        encoder,
        scaler
    )


# MAIN EXECUTION

if __name__ == "__main__":

    print("Feature Engineering module loaded successfully.")
