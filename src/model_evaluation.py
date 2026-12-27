
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

from data_preprocessing import prepare_data

BASE_DIR = Path(__file__).resolve().parent.parent

def evaluate_model():

    X_train, X_test, y_train, y_test, _ = prepare_data()

    model_path = BASE_DIR / "models" / "best_churn_model.pkl"
    model = joblib.load(model_path)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    print("\n--- CONFUSION MATRIX ---")
    print(cm)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Churned", "Churned"],
        yticklabels=["Not Churned", "Churned"]
    )
    plt.title("SVM Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(
        BASE_DIR / "static" / "svm_confusion_matrix.png",
        bbox_inches="tight"
    )
    plt.close()

    # Classification Report
    print("\n--- CLASSIFICATION REPORT ---")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Not Churned", "Churned"],
            zero_division=0
        )
    )

    # ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, probabilities)
    auc_score = roc_auc_score(y_test, probabilities)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"SVM (AUC = {auc_score:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - SVM Model")
    plt.legend()
    plt.savefig(
        BASE_DIR / "static" / "svm_roc_curve.png",
        bbox_inches="tight"
    )
    plt.close()

    print("\nEvaluation completed successfully.")
    print("Evaluation charts saved in the static folder.")


if __name__ == "__main__":
    evaluate_model()
