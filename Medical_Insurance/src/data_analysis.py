
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# PROJECT CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "insurance.csv"

CATEGORICAL_FEATURES = [
    'sex',
    'smoker',
    'region'
]

NUMERICAL_FEATURES = [
    'age',
    'bmi',
    'children',
    'charges'
]

# 1. LOAD DATASET
def load_dataset(file_path=DATA_PATH):

    df = pd.read_csv(file_path)

    return df


# 2. BASIC DATASET INFORMATION
def basic_dataset_analysis(df):

    # Dataset shape
    print("\nDataset Shape:")
    print(df.shape)

    # Column names
    print("\nDataset Columns:")
    print(df.columns.to_list())

    # Dataset information
    print("\nDataset Information:")
    df.info()

    # Data types
    print("\nData Types:")
    print(df.dtypes)

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Missing value percentage
    print("\nMissing Value Percentage:")
    missing_percentage = (
        df.isnull().sum() / len(df)
    ) * 100

    print(missing_percentage.round(2))

    # Duplicate records
    print("\nDuplicate Records:")
    print(df.duplicated().sum())


# 3. CATEGORICAL FEATURE ANALYSIS

def categorical_analysis(df):

    for col in CATEGORICAL_FEATURES:

        print(f"\nDistribution of {col}:")

        # Frequency distribution
        print(df[col].value_counts(dropna=False))

        # Percentage distribution
        print("\nDistribution Percentage:")

        print(
            (df[col].value_counts(normalize=True, dropna=False) * 100)
            .round(2)
        )


# 4. CATEGORICAL FEATURE VISUALIZATION

def plot_categorical_features(df):

    for col in CATEGORICAL_FEATURES:

        plt.figure(figsize=(7, 4))

        sns.countplot(
            data=df,
            x=col,
            hue=col,
            legend=False
        )

        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Count")

        plt.xticks(rotation=20)
        plt.tight_layout()

        plt.show()


# 5. NUMERICAL FEATURE ANALYSIS

def numerical_analysis(df):

    for col in NUMERICAL_FEATURES:

        values = pd.to_numeric(
            df[col],
            errors='coerce'
        )

        print(f"\nDistribution of {col}:")

        print(values.describe())

        print("\nUnique Values:")
        print(values.nunique())

        print("\nMissing / Invalid Numeric Values:")
        print(values.isna().sum())


# 6. NUMERICAL FEATURE VISUALIZATION

def plot_numerical_features(df):

    for col in NUMERICAL_FEATURES:

        values = pd.to_numeric(
            df[col],
            errors='coerce'
        ).dropna()

        fig, axes = plt.subplots(
            1, 2,
            figsize=(12, 4)
        )

        # Distribution plot
        sns.histplot(
            values,
            kde=True,
            ax=axes[0]
        )

        axes[0].set_title(
            f"Distribution of {col}"
        )

        axes[0].set_xlabel(col)

        # Boxplot
        sns.boxplot(
            y=values,
            ax=axes[1]
        )

        axes[1].set_title(
            f"Boxplot of {col}"
        )

        plt.tight_layout()
        plt.show()


# 7. COMPLETE DATASET ANALYSIS

def run_dataset_analysis(df):

    basic_dataset_analysis(df)

    categorical_analysis(df)

    numerical_analysis(df)

    plot_categorical_features(df)

    plot_numerical_features(df)

# MAIN EXECUTION
if __name__ == "__main__":

    df = load_dataset()

    run_dataset_analysis(df)
