import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
from pytorch_tabnet.tab_model import TabNetRegressor

# --------------------------------------------------
# Create folder for saving trained models
# --------------------------------------------------

MODEL_PATH = "../../results/models"
os.makedirs(MODEL_PATH, exist_ok=True)

print("Model save directory:", os.path.abspath(MODEL_PATH))

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

print("\nLoading dataset...")

df = pd.read_csv("../../data/processed/sea_state_features.csv")

# keep numeric columns
df = df.select_dtypes(include=[np.number])

print("Dataset shape:", df.shape)
print("Columns:", list(df.columns))

# --------------------------------------------------
# Features and Target
# --------------------------------------------------

X = df.drop("swh", axis=1)
y = df["swh"]

print("\nNumber of features:", X.shape[1])

# --------------------------------------------------
# Train/Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", X_train.shape)
print("Testing samples :", X_test.shape)

# --------------------------------------------------
# Random Forest
# --------------------------------------------------

print("\nTraining Random Forest model...")

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

joblib.dump(rf, f"{MODEL_PATH}/random_forest.pkl")

print("Random Forest model saved.")

# --------------------------------------------------
# XGBoost
# --------------------------------------------------

print("\nTraining XGBoost model...")

xgb_model = xgb.XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    eval_metric="rmse",
    n_jobs=-1
)

xgb_model.fit(X_train, y_train)

joblib.dump(xgb_model, f"{MODEL_PATH}/xgboost.pkl")

print("XGBoost model saved.")

# --------------------------------------------------
# LightGBM
# --------------------------------------------------

print("\nTraining LightGBM model...")

lgb_model = lgb.LGBMRegressor(
    n_estimators=100,
    learning_rate=0.1,
    n_jobs=-1
)

lgb_model.fit(X_train, y_train)

joblib.dump(lgb_model, f"{MODEL_PATH}/lightgbm.pkl")

print("LightGBM model saved.")

# --------------------------------------------------
# TabNet
# --------------------------------------------------

print("\nTraining TabNet model...")

tabnet = TabNetRegressor()

tabnet.fit(
    X_train.values,
    y_train.values.reshape(-1,1),
    max_epochs=20,
    patience=5,
    batch_size=1024,
    virtual_batch_size=128
)

joblib.dump(tabnet, f"{MODEL_PATH}/tabnet.pkl")

print("TabNet model saved.")

# --------------------------------------------------
# Training Completed
# --------------------------------------------------

print("\nAll models trained successfully!")
print("Models saved in:", os.path.abspath(MODEL_PATH))