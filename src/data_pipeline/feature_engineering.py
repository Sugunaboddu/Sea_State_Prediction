import pandas as pd
import numpy as np

file_path = "data/processed/sea_state_sample.csv"

print("Loading sampled dataset...")

df = pd.read_csv(file_path)

print("Original dataset shape:", df.shape)

# Remove rows where target (wave height) is missing
df = df.dropna(subset=["swh"])

print("After removing missing wave height:", df.shape)

# Create wind speed feature
df["wind_speed"] = np.sqrt(df["u10"]**2 + df["v10"]**2)

print("Wind speed feature created")

# Save feature dataset
output_path = "data/processed/sea_state_features.csv"
df.to_csv(output_path, index=False)

print("Feature dataset saved at:", output_path)