import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, classification_report

from sklearn.ensemble import RandomForestClassifier

# ---------------------------
# 1. Load dataset (PaySim)
# ---------------------------
df = pd.read_csv("paysim.csv")

df = df.sample(n=500000, random_state=42)
print("Initial shape:", df.shape)



# ---------------------------
# 2. Target
# ---------------------------
y = df["isFraud"]

# ---------------------------
# 3. Drop ID-like columns
# ---------------------------
df.drop(columns=["nameOrig", "nameDest", "isFlaggedFraud"], inplace=True)

X = df.drop(columns=["isFraud"])

# ---------------------------
# 4. Feature groups
# ---------------------------
numeric_features = [
    "step",
    "amount"
]

categorical_features = ["type"]

# ---------------------------
# 5. Preprocessing
# ---------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# ---------------------------
# 6. Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ---------------------------
# 7. Random Forest model
# ---------------------------
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# ---------------------------
# 8. Pipeline
# ---------------------------
model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", rf)
])

# ---------------------------
# 9. Train
# ---------------------------
model.fit(X_train, y_train)

# ---------------------------
# 10. Evaluate
# ---------------------------
y_proba = model.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

roc = roc_auc_score(y_test, y_proba)

print("\nRandom Forest ROC-AUC:", roc)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
