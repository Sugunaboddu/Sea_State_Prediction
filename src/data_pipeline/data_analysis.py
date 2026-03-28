import pandas as pd

# Path to the processed dataset
file_path = "data/processed/sea_state_5years.csv"

print("Loading sample from large dataset...")

# Read only first 200,000 rows (safe for large file)
df = pd.read_csv(file_path, nrows=200000)

print("\n-------------------------------")
print("Dataset Sample Shape")
print("-------------------------------")
print(df.shape)

print("\n-------------------------------")
print("Columns in Dataset")
print("-------------------------------")
print(df.columns)

print("\n-------------------------------")
print("Data Types")
print("-------------------------------")
print(df.dtypes)

print("\n-------------------------------")
print("Missing Values")
print("-------------------------------")
print(df.isnull().sum())

print("\n-------------------------------")
print("Basic Statistics")
print("-------------------------------")
print(df.describe())

print("\n-------------------------------")
print("First 5 Rows")
print("-------------------------------")
print(df.head())

print("\n-------------------------------")
print("Last 5 Rows")
print("-------------------------------")
print(df.tail())

print("\n-------------------------------")
print("Wave Height Check")
print("-------------------------------")

# Check if wave height column exists
if "swh" in df.columns:
    print("✔ Wave height column FOUND (swh)")
else:
    print("✘ Wave height column NOT found")

print("\nAnalysis completed successfully.")