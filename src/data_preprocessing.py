
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

BASE_DIR = Path(__file__).resolve().parent.parent

def prepare_data():

    # Load dataset
    file_path = BASE_DIR / "data" / "Client Data Set for Student Project Workbook.xlsx"
    df = pd.read_excel(file_path)

    # Remove customer ID
    df = df.drop(columns=["Customer_ID"])

    # Convert target into numerical values
    df["Churned"] = df["Churned"].map({"No": 0, "Yes": 1})

    # Separate features and target
    X = df.drop(columns=["Churned"])
    y = df["Churned"]

    # Identify numerical and categorical columns
    numerical_columns = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing steps
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_pipeline, numerical_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ])

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":

    X_train, X_test, y_train, y_test, preprocessor = prepare_data()

    print("\n--- DATA PREPROCESSING SUMMARY ---")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Numerical and categorical preprocessing configured successfully.")
    print("Target values:", sorted(y_train.unique()))
