import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Load dataset (relative path for GitHub)
df = pd.read_csv("dataset/EEG_Eye_State_Classification.csv")

# Basic info
print(df.info())
print("\nUnique values per column:")
for col in df.columns:
    print(col, ":", df[col].nunique())

print("\nMissing values:")
print(df.isnull().sum())

# Features and target
X = df.drop("eyeDetection", axis=1)
y = df["eyeDetection"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=39, stratify=y
)

# Model
model = RandomForestClassifier(
    n_estimators=400,
    max_depth=30,
    oob_score=True,
    random_state=39,
    n_jobs=-1
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
print("\nClassification Report:")
print((y_test, y_pred))
