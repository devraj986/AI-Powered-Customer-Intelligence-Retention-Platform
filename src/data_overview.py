
import pandas as pd
from pathlib import Path

# Locate the project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the customer dataset
file_path = BASE_DIR / "data" / "Client Data Set for Student Project Workbook.xlsx"

df = pd.read_excel(file_path)

# Display basic dataset information
print("\n--- DATASET OVERVIEW ---")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- FIRST FIVE RECORDS ---")
print(df.head())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

print("\n--- CHURN DISTRIBUTION ---")
print(df["Churned"].value_counts())

print("\n--- CHURN PERCENTAGE ---")
print(df["Churned"].value_counts(normalize=True) * 100)
