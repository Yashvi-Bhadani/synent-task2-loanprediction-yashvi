# synent-task2-loanprediction-yashvi
Binary classification to predict loan approval using Logistic Regression, Random Forest, Decision Tree, and KNN.
# Loan Prediction — Classification with ML Models

## Problem Statement
Predicting whether a loan application should be approved or rejected based on applicant details such as income, education, credit history, and property area. This is a binary classification problem.

## Dataset Details
- Source: Analytics Vidhya / Kaggle Loan Prediction Dataset
- File: loan_prediction_dataset.csv
- Key columns: Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area, Loan_Status

## Approach

### 1. Missing Value Treatment
- LoanAmount: Filled with median (right-skewed distribution)
- Loan_Amount_Term: Filled with mean (normal distribution)
- Credit_History: Filled with mode
- Gender, Dependents, Self_Employed: Filled with mode (categorical)

### 2. EDA & Visualizations
- Count plots for Gender, Marital Status, Education vs Loan Status
- Correlation heatmap for numerical features
- Distribution plots before and after log transformation

### 3. Feature Engineering
- Created Total_Income = ApplicantIncome + CoapplicantIncome
- Applied log transformation on LoanAmount, Total_Income to handle skewness
- Dropped low-variance and redundant columns

### 4. Encoding
- Applied Label Encoding to all categorical columns

### 5. Handling Class Imbalance
- Used RandomOverSampler from imbalanced-learn to balance Loan_Status classes

### 6. Model Training & Evaluation
Trained and evaluated 4 classification models:

| Model                | Accuracy (approx) |
|---------------------|------------------|
| Logistic Regression  | ~80%             |
| Decision Tree        | ~70%             |
| Random Forest        | ~78%             |
| KNN (k=3)            | ~72%             |

- Used 5-fold Cross Validation for Logistic Regression and KNN
- Generated Classification Reports for all models

## Results
- Logistic Regression performed best with approximately 80% accuracy
- Credit History was identified as the strongest predictor
- Log transformation significantly improved distribution normality

## Tools Used
- Python, Pandas, NumPy, Scikit-learn, Imbalanced-learn
- Seaborn, Matplotlib
- Jupyter Notebook
