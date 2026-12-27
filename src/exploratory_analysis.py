
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

file_path = BASE_DIR / "data" / "Client Data Set for Student Project Workbook.xlsx"
output_dir = BASE_DIR / "static"

output_dir.mkdir(exist_ok=True)

df = pd.read_excel(file_path)

sns.set_theme(style="whitegrid")

# 1. Churn Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churned")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")
plt.savefig(output_dir / "churn_distribution.png", bbox_inches="tight")
plt.close()

# 2. Churn by Region
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Region", hue="Churned")
plt.title("Customer Churn by Region")
plt.xlabel("Region")
plt.ylabel("Number of Customers")
plt.savefig(output_dir / "churn_by_region.png", bbox_inches="tight")
plt.close()

# 3. Churn by Customer Segment
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Customer_Segment", hue="Churned")
plt.title("Customer Churn by Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.savefig(output_dir / "churn_by_segment.png", bbox_inches="tight")
plt.close()

# 4. Satisfaction Score by Churn Status
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churned", y="Satisfaction_Score")
plt.title("Satisfaction Score and Customer Churn")
plt.xlabel("Churn Status")
plt.ylabel("Satisfaction Score")
plt.savefig(output_dir / "satisfaction_by_churn.png", bbox_inches="tight")
plt.close()

print("Exploratory Data Analysis completed successfully!")
print("Four charts have been saved in the static folder.")
