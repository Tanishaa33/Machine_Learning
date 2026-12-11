import pandas as pd
import numpy as np 

from pathlib import Path

from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "insurance.csv"

print(PROJECT_ROOT)
print(PROJECT_ROOT.exists())
print(DATA_PATH)
print(DATA_PATH.exists())

TARGET_COLUMN = "charges"

NUMERICAL_FEATURES = [
    "age",
    "bmi",
    "children"
    ]
CATEGORICAL_FEATURES = [
    "sex",
    "smoker",
    "region"
]

# Load Dataset

def load_data(file_path = DATA_PATH):

    df = pd.read_csv(DATA_PATH)
    print("DATASET LOADED")
    print("Original Shape", df.shape)

    return df

# Remove Duplicates

def remove_duplicates(df):

    print("Duplicate records ")

    before = df.duplicated().sum()
    print("Before Removal: ",df.shape)

    df = df.drop_duplicates().copy()
    print("After Removal: ",df.shape)

    return df


# Correct data types

def correct_dtype(df):

    print(df.dtypes)

    for col in NUMERICAL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("category")

    print(df.dtypes)

    return df

#  STANDARDIZE CATEGORICAL VALUES

def standardize_categories(df):

    print("\nStandardizing Categorical Values...")

    for col in CATEGORICAL_FEATURES:

        df[col] = (
            df[col]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    corrections = {

        "sex": {
            "m": "male",
            "men": "male",
            "man": "male",
            "f": "female",
            "w": "female",
            "women": "female",
            "woman": "female"
        },

        "smoker": {
            "y": "yes",
            "n": "no"
        },

        "region": {
            "north east": "northeast",
            "north west": "northwest",
            "south east": "southeast",
            "south west": "southwest"
        }
    }

    for col, mapping in corrections.items():

        df[col] = df[col].replace(mapping)

    print("\nCategorical Standardization Completed.")

    return df


# HANDLE MISSING TARGET VALUES
def remove_missing_target(df):

    print("\nRemoving Missing Target Values...")

    before = df.shape[0]

    df = df.dropna(
        subset=[TARGET_COLUMN]
    ).copy()

    after = df.shape[0]

    print("Rows Removed:", before - after)
    print("Remaining Rows:", after)

    return df


# 6. TRAIN TEST SPLIT
def split_data(df):

    print("\nPerforming Train-Test Split...")

    X = df.drop(
        columns=[TARGET_COLUMN]
    )

    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("\nTraining Shape:", X_train.shape)
    print("Testing Shape:", X_test.shape)

    print("\nTraining Target Shape:", y_train.shape)
    print("Testing Target Shape:", y_test.shape)

    return X_train, X_test, y_train, y_test


#  HANDLE NUMERICAL MISSING VALUES

def handle_numerical_missing_values(
    X_train,
    X_test
):

    print("\nHandling Numerical Missing Values...")

    median_values = {}

    for col in NUMERICAL_FEATURES:

        median_value = X_train[col].median()

        median_values[col] = median_value

        X_train[col] = X_train[col].fillna(
            median_value
        )

        X_test[col] = X_test[col].fillna(
            median_value
        )

    print("Numerical Missing Values Handled.")

    return X_train, X_test, median_values


# 8. HANDLE CATEGORICAL MISSING VALUES
def handle_categorical_missing_values(
    X_train,
    X_test
):

    print("\nHandling Categorical Missing Values...")

    mode_values = {}

    for col in CATEGORICAL_FEATURES:

        mode_value = X_train[col].mode().iloc[0]

        mode_values[col] = mode_value

        X_train[col] = X_train[col].fillna(
            mode_value
        )

        X_test[col] = X_test[col].fillna(
            mode_value
        )

    print("Categorical Missing Values Handled.")

    return X_train, X_test, mode_values


# DETECT OUTLIERS USING IQR

def calculate_outlier_bounds(X_train):
    print("\nCalculating IQR Outlier Bounds...")

    outlier_bounds = {}

    for col in NUMERICAL_FEATURES:

        Q1 = X_train[col].quantile(0.25)

        Q3 = X_train[col].quantile(0.75)

        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR

        upper = Q3 + 1.5 * IQR

        outlier_bounds[col] = (
            lower,
            upper
        )

        print(f"\nFeature: {col}")
        print("Q1:", Q1)
        print("Q3:", Q3)
        print("IQR:", IQR)
        print("Lower Limit:", lower)
        print("Upper Limit:", upper)

    return outlier_bounds


# HANDLE OUTLIERS USING CAPPING

def cap_outliers(
    X_train,
    X_test,
    outlier_bounds
):

    print("\nApplying Outlier Capping...")

    for col, (lower, upper) in outlier_bounds.items():

        X_train[col] = X_train[col].clip(
            lower=lower,
            upper=upper
        )

        X_test[col] = X_test[col].clip(
            lower=lower,
            upper=upper
        )

    print("Outlier Capping Completed.")

    return X_train, X_test

# 11. COMPLETE PREPROCESSING PIPELINE

def preprocess_data(file_path=DATA_PATH):

    # Load data
    df = load_data(file_path)

    # Remove duplicates
    df = remove_duplicates(df)

    # Correct data types
    df = correct_dtype(df)

    # Standardize categorical values
    df = standardize_categories(df)

    # Remove missing target
    df = remove_missing_target(df)

    # Train-test split
    X_train, X_test, y_train, y_test = split_data(df)

    # Numerical missing values
    X_train, X_test, median_values = (
        handle_numerical_missing_values(
            X_train,
            X_test
        )
    )

    # Categorical missing values
    X_train, X_test, mode_values = (
        handle_categorical_missing_values(
            X_train,
            X_test
        )
    )

    # Calculate outlier bounds
    outlier_bounds = calculate_outlier_bounds(
        X_train
    )

    # Cap outliers
    X_train, X_test = cap_outliers(
        X_train,
        X_test,
        outlier_bounds
    )

    # Final missing value check
    print("\nFinal Missing Values:")

    print(
        "Training:",
        X_train.isnull().sum().sum()
    )

    print(
        "Testing:",
        X_test.isnull().sum().sum()
    )

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY.")

    preprocessing_info = {
        "median_values": median_values,
        "mode_values": mode_values,
        "outlier_bounds": outlier_bounds
    }

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessing_info
    )

# MAIN EXECUTION

if __name__ == "__main__":

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessing_info
    ) = preprocess_data()

    print("\nFinal Dataset Shapes:")

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)
