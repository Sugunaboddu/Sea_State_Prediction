import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ----------------------------------
# Paths
# ----------------------------------

RESULT_PATH = "../../results"
METRICS_FILE = "../../results/model_metrics.csv"

os.makedirs(f"{RESULT_PATH}/graphs", exist_ok=True)

# ----------------------------------
# Load Model Metrics
# ----------------------------------

print("Loading model evaluation results...")

df = pd.read_csv(METRICS_FILE)

print(df)

# ----------------------------------
# 1️⃣ RMSE Comparison Graph
# ----------------------------------

plt.figure(figsize=(8,5))

sns.barplot(x="Model", y="RMSE", data=df)

plt.title("Model Comparison (RMSE - Lower is Better)")
plt.ylabel("RMSE")
plt.xlabel("Models")

plt.tight_layout()

plt.savefig(f"{RESULT_PATH}/graphs/rmse_comparison.png")

plt.show()

# ----------------------------------
# 2️⃣ MAE Comparison Graph
# ----------------------------------

plt.figure(figsize=(8,5))

sns.barplot(x="Model", y="MAE", data=df)

plt.title("Model Comparison (MAE - Lower is Better)")
plt.ylabel("MAE")
plt.xlabel("Models")

plt.tight_layout()

plt.savefig(f"{RESULT_PATH}/graphs/mae_comparison.png")

plt.show()

# ----------------------------------
# 3️⃣ R2 Comparison Graph
# ----------------------------------

plt.figure(figsize=(8,5))

sns.barplot(x="Model", y="R2", data=df)

plt.title("Model Comparison (R² Score - Higher is Better)")
plt.ylabel("R² Score")
plt.xlabel("Models")

plt.tight_layout()

plt.savefig(f"{RESULT_PATH}/graphs/r2_comparison.png")

plt.show()

print("\nGraphs saved in results/graphs folder")