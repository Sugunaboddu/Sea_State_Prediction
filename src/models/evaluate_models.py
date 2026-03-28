import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# Paths
# --------------------------------------------------

DATA_PATH = "../../data/processed/sea_state_features.csv"
MODEL_PATH = "../../results/models"
RESULT_PATH = "../../results"

os.makedirs(RESULT_PATH, exist_ok=True)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

print("Loading dataset for evaluation...")

df = pd.read_csv(DATA_PATH)

df = df.select_dtypes(include=[np.number])

print("Dataset shape:", df.shape)

# --------------------------------------------------
# Features and Target
# --------------------------------------------------

X = df.drop("swh", axis=1)
y = df["swh"]

# --------------------------------------------------
# Train/Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Testing samples:", X_test.shape)

# --------------------------------------------------
# Load Trained Models
# --------------------------------------------------

print("\nLoading trained models...")

rf = joblib.load(f"{MODEL_PATH}/random_forest.pkl")
xgb_model = joblib.load(f"{MODEL_PATH}/xgboost.pkl")
lgb_model = joblib.load(f"{MODEL_PATH}/lightgbm.pkl")
tabnet = joblib.load(f"{MODEL_PATH}/tabnet.pkl")

models = {
    "Random Forest": rf,
    "XGBoost": xgb_model,
    "LightGBM": lgb_model,
    "TabNet": tabnet
}

# --------------------------------------------------
# Evaluate Models
# --------------------------------------------------

results = []

print("\nEvaluating models...\n")

for name, model in models.items():

    print(f"Evaluating {name}...")

    # TabNet needs numpy input
    if name == "TabNet":
        predictions = model.predict(X_test.values)
    else:
        predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append([name, mae, rmse, r2])

# --------------------------------------------------
# Create Results Table
# --------------------------------------------------

results_df = pd.DataFrame(
    results,
    columns=["Model", "MAE", "RMSE", "R2"]
)

print("\nModel Evaluation Results:\n")
print(results_df)

# --------------------------------------------------
# Save Results
# --------------------------------------------------

results_df.to_csv(f"{RESULT_PATH}/model_metrics.csv", index=False)

print("\nResults saved to:")
print(f"{os.path.abspath(RESULT_PATH)}/model_metrics.csv")

# --------------------------------------------------
# Best Model Selection
# --------------------------------------------------

best_model = results_df.sort_values("RMSE").iloc[0]

print("\nBest Model Based on Lowest RMSE:")
print(best_model)