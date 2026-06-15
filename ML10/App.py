import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# ===============================
# Load Dataset
# ===============================
data = pd.read_csv("data.csv")

print("Dataset Shape:")
print(data.shape)

print("\nColumns:")
print(data.columns)

print("\nMissing Values:")
print(data.isnull().sum())


# ===============================
# Data Cleaning
# ===============================

# Remove missing values
data = data.dropna()

# Remove date column
if "Formatted Date" in data.columns:
    data.drop("Formatted Date", axis=1, inplace=True)


# ===============================
# Prepare Target Variable
# ===============================
y = data["Daily Summary"]

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

print("\nNumber of Classes:")
print(len(label_encoder.classes_))


# ===============================
# Prepare Features
# ===============================
X = data.drop("Daily Summary", axis=1)

# Convert categorical features to numeric
X = pd.get_dummies(X, drop_first=True)

print("\nFeature Shape Before Scaling:")
print(X.shape)


# ===============================
# Feature Scaling
# ===============================
scaler = StandardScaler()
X = scaler.fit_transform(X)


# ===============================
# Create Model
# ===============================
model = LogisticRegression(
    solver="saga",
    max_iter=1000,
    random_state=1
)


# ===============================
# Stratified K-Fold Cross Validation
# ===============================
skf = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=1
)

accuracy_scores = cross_val_score(
    model,
    X,
    y,
    cv=skf,
    scoring="accuracy"
)

print("\nK-Fold Accuracy Scores:")
print(accuracy_scores)

print("\nMean K-Fold Accuracy:")
print(accuracy_scores.mean())


# ===============================
# Train Model
# ===============================
model.fit(X, y)


# ===============================
# Prediction
# ===============================
y_pred = model.predict(X)


# ===============================
# Model Evaluation
# ===============================
accuracy = accuracy_score(y, y_pred)

print("\nTraining Accuracy:")
print(accuracy)


# ===============================
# Confusion Matrix
# ===============================
cm = confusion_matrix(y, y_pred)

print("\nConfusion Matrix:")
print(cm)


# ===============================
# Classification Report
# ===============================
print("\nClassification Report:")
print(
    classification_report(
        y,
        y_pred,
        target_names=label_encoder.classes_
    )
)