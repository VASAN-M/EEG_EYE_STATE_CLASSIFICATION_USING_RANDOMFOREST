# EEG Eye State Classification using Random Forest

This project builds a machine learning model to classify whether a
person’s eyes are open or closed based on EEG signal features using
a Random Forest classifier.

---

## Dataset
- File: `EEG_Eye_State_Classification.csv`
- Target column: `eyeDetection`
  - `0` → Eyes Open
  - `1` → Eyes Closed
- The dataset consists of multiple EEG sensor readings representing
  brain activity.

---

## Workflow

### 1. Data Loading & Inspection
- Loaded EEG data using pandas
- Checked:
  - Column data types and non-null counts
  - Number of unique values per feature
  - Statistical summary
  - Missing values

### 2. Feature and Target Separation
- Features (`X`): All EEG signal columns
- Target (`y`): `eyeDetection`

---

### 3. Train-Test Split
The dataset is split into:
- 80% Training
- 20% Testing

Random seed is fixed to ensure reproducibility.

---

### 4. Model Training
A Random Forest classifier is used with:
- 400 decision trees
- Maximum tree depth = 30
- Out-of-Bag (OOB) score enabled for internal validation

This configuration balances model complexity and generalization.

---

### 5. Prediction and Evaluation
- The trained model predicts eye state on the test set
- Accuracy score is computed using `sklearn.metrics.accuracy_score`

---

## Libraries Used
- pandas
- numpy
- scikit-learn

---

## How to Run

1. Install dependencies:
```bash
pip install pandas numpy scikit-learn
python randomforestclassifier.py

