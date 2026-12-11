
# MediPredict – Medical Insurance Cost Prediction

MediPredict is a Machine Learning-based web application that predicts estimated medical insurance charges using personal, demographic, and lifestyle information.

The project uses a **Gradient Boosting Regressor** trained on medical insurance data and provides an interactive dashboard built with Streamlit.

---

## Project Overview

Medical insurance charges depend on several factors, including age, BMI, smoking habits, number of children, and residential region.

MediPredict uses these features to estimate insurance costs through a trained regression model.

### Objectives

- Analyze and understand medical insurance data.
- Perform data cleaning and preprocessing.
- Detect and handle missing values and outliers.
- Apply feature engineering.
- Train and evaluate multiple Machine Learning models.
- Select an appropriate regression model.
- Deploy the trained model using Streamlit.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Machine Learning and preprocessing |
| Joblib | Saving and loading trained models |
| Streamlit | Interactive web application |

---

## Project Structure

```text
Medical_Insurance/
│
├── data/
│   └── raw/
│       └── insurance.csv
│
├── notebooks/
│   └── experiment.ipynb
│
├── src/
│   ├── dataset_analysis.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── evaluation.py
│
├── models/
│   └── medical_insurance_model.pkl
│
├── outputs/
│   ├── evaluation_metrics.json
│   ├── test_predictions.csv
│   ├── actual_vs_predicted.png
│   └── residual_plot.png
│
├── app.py
├── requirements.txt
└── README.md
```

---

## Dataset Information

The project uses a medical insurance dataset containing demographic and lifestyle information.

### Features

| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Sex of the individual |
| bmi | Body Mass Index |
| children | Number of dependent children |
| smoker | Smoking status |
| region | Residential region |
| charges | Medical insurance charges (target) |

**Target Variable:** `charges`

**Problem Type:** Supervised Machine Learning – Regression

---

## Machine Learning Workflow

### 1. Data Collection
- Load the original insurance dataset.
- Understand dataset dimensions and feature types.

### 2. Data Cleaning
- Remove duplicate records.
- Correct data types.
- Standardize categorical values.
- Identify logically invalid values.
- Remove records with missing target values.

### 3. Exploratory Data Analysis (EDA)
- Analyze numerical and categorical features.
- Study feature distributions.
- Examine relationships between features and insurance charges.
- Investigate correlations.

### 4. Missing Value Handling
- Numerical missing values: Median imputation.
- Categorical missing values: Most-frequent imputation.

Imputation values are learned from the training data.

### 5. Outlier Handling
- Use the Interquartile Range (IQR) method.
- Calculate outlier boundaries using training data.
- Cap extreme feature values.
- Apply the same boundaries to test data.
- Keep the target variable unchanged.

### 6. Feature Engineering

Create additional features to improve model learning:

- Age groups
- BMI categories
- Numeric smoker representation
- Smoker-BMI interaction feature

### 7. Feature Transformation
- One-Hot Encoding for categorical features.
- Standard Scaling for numerical features.
- Fit transformations on training data only.

### 8. Model Training
Train and compare regression algorithms.

The selected model is:

**Gradient Boosting Regressor**

Selected hyperparameters:

```python
{
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_split": 10,
    "min_samples_leaf": 4,
    "subsample": 0.8,
    "max_features": "sqrt",
    "random_state": 42
}
```

### 9. Model Evaluation

Evaluate the model using:

| Metric | Purpose |
|---|---|
| MAE | Average absolute prediction error |
| MSE | Mean squared prediction error |
| RMSE | Root mean squared prediction error |
| R² Score | Explained variance in the target |

Additional evaluation:
- Training vs testing R² comparison.
- Overfitting and underfitting analysis.
- Actual vs predicted visualization.
- Residual analysis.

---

## Model Performance

Latest recorded test-set results:

| Metric | Score |
|---|---:|
| MAE | 2618.70 |
| MSE | 19685691.67 |
| RMSE | 4436.86 |
| R² Score | 0.8600 |

**Interpretation:**

The model achieved an R² score of approximately 0.86, meaning it explains around 86% of the variation in insurance charges in the test dataset.

MAE and RMSE represent prediction errors in the same units as the target variable.

These results are specific to the current dataset split and model configuration.

---

## MediPredict Dashboard

The application allows users to enter:

- Age
- Sex
- BMI
- Number of children
- Smoking status
- Residential region

After submitting the information, the application displays the estimated medical insurance charges.

---

## Model Deployment Workflow

```text
User Input
    |
    v
Streamlit Dashboard
    |
    v
Input DataFrame
    |
    v
Feature Engineering
    |
    v
Saved Encoder and Scaler
    |
    v
Gradient Boosting Regressor
    |
    v
Predicted Insurance Charges
    |
    v
Display Result
```

---

## Important Notes

- The model is trained using the provided dataset.
- The saved preprocessing components are reused during prediction.
- The encoder and scaler are not refitted on user inputs.
- Predictions are estimates, not official insurance quotations.
- Model performance may vary on different datasets.

---

## Future Improvements

- Add more regression algorithms and compare their performance.
- Improve hyperparameter optimization.
- Add explainable AI using SHAP.
- Improve dashboard visualizations.
- Deploy the application on Streamlit Community Cloud.
- Evaluate the model on additional datasets.

---

## Conclusion

MediPredict demonstrates the practical application of Machine Learning in the healthcare insurance domain by predicting estimated medical insurance charges from demographic and lifestyle-related factors. The project covers the complete Machine Learning workflow, including data cleaning, exploratory data analysis, missing value handling, outlier treatment, feature engineering, model training, hyperparameter tuning, and performance evaluation. By implementing a Gradient Boosting Regressor and integrating it with a Streamlit web application, the project transforms a trained ML model into an interactive prediction system.
