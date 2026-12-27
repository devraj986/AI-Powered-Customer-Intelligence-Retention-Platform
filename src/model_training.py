
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from data_preprocessing import prepare_data

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


def train_models():

    X_train, X_test, y_train, y_test, preprocessor = prepare_data()

    models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            class_weight="balanced",
            random_state=42
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=7
        ),

        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            class_weight="balanced",
            random_state=42
        )
    }

    results = []
    trained_models = {}

    for name, classifier in models.items():

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1-Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, probabilities)
        })

        trained_models[name] = pipeline

        print(f"{name} training completed.")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        BASE_DIR / "model_comparison.csv",
        index=False
    )

    # Select the model with the highest F1-score
    best_model_name = results_df.loc[
        results_df["F1-Score"].idxmax(), "Model"
    ]

    best_model = trained_models[best_model_name]

    joblib.dump(
        best_model,
        MODEL_DIR / "best_churn_model.pkl"
    )

    print("\n--- MODEL COMPARISON ---")
    print(results_df.round(4).to_string(index=False))

    print("\nSelected Model:", best_model_name)
    print("Model saved successfully.")

    return results_df, best_model_name


if __name__ == "__main__":
    train_models()
