# Customer Churn Prediction

A machine learning project that predicts whether a bank customer will leave (churn) using classification models trained on structured customer data.

## Project Overview

Customer churn is a critical business problem for banks. Identifying customers who are likely to leave allows the business to take proactive retention steps. This project builds and evaluates multiple classification models, with a focus on handling class imbalance and maximizing the F1 score.

**Final model:** Random Forest with upsampling  
**Test F1 Score:** ~0.61  
**Test AUC-ROC:** ~0.86

---

## Dataset

The dataset (`Churn.csv`) contains 10,000 bank customer records with the following features:

| Feature | Description |
|---|---|
| `CreditScore` | Customer credit score |
| `Geography` | Country of residence (France, Germany, Spain) |
| `Gender` | Customer gender |
| `Age` | Customer age |
| `Tenure` | Number of years as a bank customer |
| `Balance` | Account balance |
| `NumOfProducts` | Number of bank products used |
| `HasCrCard` | Whether the customer has a credit card |
| `IsActiveMember` | Whether the customer is an active member |
| `EstimatedSalary` | Estimated annual salary |
| `Exited` | **Target** — 1 if the customer churned, 0 otherwise |

---

## Workflow

### 1. Data Preparation
- Loaded and inspected the dataset
- Identified and handled missing values in the `Tenure` column using the **median** (chosen over mean due to skewed distribution with outliers)
- Dropped non-predictive identifier columns: `RowNumber`, `CustomerId`, `Surname`
- Applied one-hot encoding to categorical variables (`Geography`, `Gender`)

### 2. Data Splitting
- **60%** training set
- **20%** validation set (for model selection and tuning)
- **20%** test set (for final evaluation only)

### 3. Class Imbalance Analysis
The training set was heavily imbalanced:
- Class 0 (No Churn): ~80%
- Class 1 (Churn): ~20%

Two strategies were used to address this:
- **Class weighting** (`class_weight='balanced'`): penalizes misclassification of the minority class more heavily
- **Upsampling**: randomly duplicating minority-class samples to match majority-class size

### 4. Model Training & Comparison
Three models were evaluated on the validation set:

| Model | Imbalance Strategy | Validation F1 |
|---|---|---|
| Decision Tree | None (baseline) | ~0.50 |
| Decision Tree | Class weighting | Tuned via depth search |
| Logistic Regression | Class weighting | Compared |
| **Random Forest** | **Upsampling** | **Best** |

Hyperparameter tuning for the Decision Tree explored `max_depth` values from 2 to 10.

### 5. Final Evaluation
The best-performing model (Random Forest with upsampling) was evaluated on the held-out test set:

- **F1 Score:** ~0.61 (exceeds the 0.59 threshold)
- **AUC-ROC:** ~0.86

---

## Tech Stack

- **Python 3.9**
- `pandas` — data manipulation
- `scikit-learn` — modeling, preprocessing, evaluation
- `matplotlib` — visualization

---

## How to Run

1. Clone the repository and navigate to the project folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place `Churn.csv` in a `/datasets/` directory (or update the path in the notebook).
4. Open and run `Beta_ML_Model.ipynb` from top to bottom.

---

## Results Summary

The Random Forest model trained on upsampled data outperformed both the Decision Tree and Logistic Regression baselines. The AUC-ROC score of 0.86 indicates strong discrimination between churning and non-churning customers across classification thresholds, making this model suitable for practical deployment in a churn-prediction pipeline.
