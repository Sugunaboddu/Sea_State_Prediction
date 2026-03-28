import pandas as pd

file_path = "data/processed/sea_state_5years.csv"

print("Cleaning dataset...")

# Read large CSV in chunks (prevents memory crash)
chunks = pd.read_csv(file_path, chunksize=500000)

clean_chunks = []

for chunk in chunks:

    # Remove rows where wave height is missing
    chunk = chunk.dropna(subset=["swh"])

    # Fill missing sea surface temperature with mean
    chunk["sst"] = chunk["sst"].fillna(chunk["sst"].mean())

    clean_chunks.append(chunk)

# Combine all cleaned chunks
df_clean = pd.concat(clean_chunks)

print("Final cleaned shape:", df_clean.shape)

# Save cleaned dataset
df_clean.to_csv("data/processed/sea_state_clean.csv", index=False)

print("Clean dataset saved.")