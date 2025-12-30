import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score

from xgboost import XGBClassifier

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------
df = pd.read_csv("paysim.csv")
df = df.sample(n=500000, random_state=42)




print("Initial shape:", df.shape)

# --------------------------------------------------
# 2. Target
# --------------------------------------------------
y = df["isFraud"]
X = df.drop(columns=["isFraud", "isFlaggedFraud"])

# --------------------------------------------------
# 3. Feature Engineering (CRITICAL)
# --------------------------------------------------
# Balance changes (very important for fraud)
X["orig_balance_delta"] = X["oldbalanceOrg"] - X["newbalanceOrig"]
X["dest_balance_delta"] = X["newbalanceDest"] - X["oldbalanceDest"]

# Avoid division by zero
X["orig_balance_ratio"] = X["amount"] / (X["oldbalanceOrg"] + 1)
X["dest_balance_ratio"] = X["amount"] / (X["oldbalanceDest"] + 1)

# --------------------------------------------------
# 4. Drop IDs (they leak info, hurt generalization)
# --------------------------------------------------
X = X.drop(columns=["nameOrig", "nameDest"])

# --------------------------------------------------
# 5. Column groups
# --------------------------------------------------
numeric_features = [
    "step",
    "amount"
    
]

categorical_features = ["type"]

# --------------------------------------------------
# 6. Preprocessing
# --------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

# --------------------------------------------------
# 7. Train-test split
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# --------------------------------------------------
# 8. Handle class imbalance (VERY IMPORTANT)
# --------------------------------------------------
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# --------------------------------------------------
# 9. XGBoost Model (PaySim-tuned)
# --------------------------------------------------
model = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="auc",
    random_state=42,
    n_jobs=-1
)

# --------------------------------------------------
# 10. Pipeline
# --------------------------------------------------
pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", model)
])

# --------------------------------------------------
# 11. Train
# --------------------------------------------------
pipeline.fit(X_train, y_train)

# --------------------------------------------------
# 12. Evaluate
# --------------------------------------------------
y_proba = pipeline.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

roc = roc_auc_score(y_test, y_proba)

print("\nROC-AUC:", roc)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as model.pkl")
