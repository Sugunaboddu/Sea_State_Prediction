import pandas as pd

file_path = "data/processed/sea_state_clean.csv"

print("Loading dataset for sampling...")

# Read only first 2 million rows 
df = pd.read_csv(file_path, nrows=2000000)

print("Loaded subset shape:", df.shape)

# Take random sample
sample_size = 500000

df_sample = df.sample(n=sample_size, random_state=42)

print("Sample dataset shape:", df_sample.shape)

# Save sample dataset
df_sample.to_csv("data/processed/sea_state_sample.csv", index=False)

print("Sample dataset saved.")