import pandas as pd

file_path = "data/processed/sea_state_features.csv"

print("Loading dataset...")

df = pd.read_csv(file_path)

print("\n==============================")
print("DATASET SHAPE")
print("==============================")
print(df.shape)

print("\n==============================")
print("COLUMNS")
print("==============================")
print(df.columns)

print("\n==============================")
print("MISSING VALUES")
print("==============================")
print(df.isnull().sum())

print("\n==============================")
print("DUPLICATE ROWS")
print("==============================")
print(df.duplicated().sum())

print("\n==============================")
print("BASIC STATISTICS")
print("==============================")
print(df.describe())

print("\nDataset validation completed.")