import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# ----------------------------
# Load dataset
# ----------------------------
df = pd.read_csv("data/processed/final_dataset.csv")

# ----------------------------
# Features / target
# ----------------------------
X = df.drop("result", axis=1)
y = df["result"]

# ----------------------------
# Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------------
# Model
# ----------------------------
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss"
)

# ----------------------------
# Train
# ----------------------------
model.fit(X_train, y_train)

# ----------------------------
# Evaluate
# ----------------------------
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

print("Accuracy:", acc)

# ----------------------------
# SAVE MODEL (IMPORTANT FIX)
# ----------------------------
os.makedirs("src", exist_ok=True)

joblib.dump(model, "src/worldcup_final_model.pkl")

print("Model saved successfully at: src/worldcup_final_model.pkl 🚀")