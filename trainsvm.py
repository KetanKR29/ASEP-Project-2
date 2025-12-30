import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, classification_report

# -------------------------
# 1. Load data
# -------------------------
df = pd.read_csv("paysim.csv")

# Use subset for speed (optional but recommended)
df = df.sample(n=200000, random_state=42)

# -------------------------
# 2. Target
# -------------------------
y = df["isFraud"]

# -------------------------
# 3. Drop useless ID columns
# -------------------------
X = df.drop(columns=[
    "isFraud",
    "isFlaggedFraud",
    "nameOrig",
    "nameDest"
])

# -------------------------
# 4. Column groups
# -------------------------
numeric_features = [
    "step",
    "amount"
]

categorical_features = ["type"]

# -------------------------
# 5. Preprocessing
# -------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

# -------------------------
# 6. Train-test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# -------------------------
# 7. Linear SVM + Calibration
# -------------------------
svm = LinearSVC(
    class_weight="balanced",
    max_iter=5000,
    random_state=42
)

model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("svm", CalibratedClassifierCV(svm))
])

# -------------------------
# 8. Train
# -------------------------
model.fit(X_train, y_train)

# -------------------------
# 9. Evaluate
# -------------------------
y_proba = model.predict_proba(X_test)[:, 1]
roc = roc_auc_score(y_test, y_proba)

print("SVM ROC-AUC:", roc)

y_pred = (y_proba >= 0.5).astype(int)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
