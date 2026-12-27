
import pandas as pd
import joblib

from pathlib import Path
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)

# Load dataset
DATA_PATH = BASE_DIR / "data" / "Client Data Set for Student Project Workbook.xlsx"
df = pd.read_excel(DATA_PATH)

# Load trained model
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.pkl"
model = joblib.load(MODEL_PATH)


@app.route("/")
def dashboard():

    total_customers = len(df)

    churned_customers = (df["Churned"] == "Yes").sum()

    retained_customers = (df["Churned"] == "No").sum()

    churn_rate = round(
        (churned_customers / total_customers) * 100, 2
    )

    return render_template(
        "dashboard.html",
        total_customers=total_customers,
        churned_customers=churned_customers,
        retained_customers=retained_customers,
        churn_rate=churn_rate
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():

    prediction = None
    probability = None

    if request.method == "POST":

        customer_data = {
            "Age_Group": request.form["Age_Group"],
            "Region": request.form["Region"],
            "Customer_Segment": request.form["Customer_Segment"],
            "Tenure_Months": float(request.form["Tenure_Months"]),
            "Monthly_Spend_INR": float(request.form["Monthly_Spend_INR"]),
            "Transactions_90D": int(request.form["Transactions_90D"]),
            "Support_Tickets_90D": int(request.form["Support_Tickets_90D"]),
            "Avg_Response_Hours": float(request.form["Avg_Response_Hours"]),
            "Satisfaction_Score": int(request.form["Satisfaction_Score"]),
            "App_Logins_30D": int(request.form["App_Logins_30D"]),
            "Days_Since_Last_Purchase": int(request.form["Days_Since_Last_Purchase"]),
            "Discount_Usage_Pct": int(request.form["Discount_Usage_Pct"]),
            "Payment_Failures_90D": int(request.form["Payment_Failures_90D"])
        }

        input_df = pd.DataFrame([customer_data])

        result = model.predict(input_df)[0]
        probability = round(
            model.predict_proba(input_df)[0][1] * 100, 2
        )

        prediction = "Churn" if result == 1 else "Not Churn"

    return render_template(
        "prediction.html",
        prediction=prediction,
        probability=probability
    )


@app.route("/analysis")
def analysis():

    region_data = (
        df.groupby("Region")["Churned"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
        .to_dict()
    )

    segment_data = (
        df.groupby("Customer_Segment")["Churned"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
        .to_dict()
    )

    return render_template(
        "analysis.html",
        region_data=region_data,
        segment_data=segment_data
    )


@app.route("/performance")
def performance():

    return render_template(
        "performance.html"
    )


@app.route("/customer-insights", methods=["GET", "POST"])
def customer_insights():

    customer = None
    prediction = None
    probability = None
    error = None

    if request.method == "POST":

        customer_id = request.form["Customer_ID"].strip()

        matching_customer = df[
            df["Customer_ID"].astype(str).str.strip() == customer_id
        ]

        if not matching_customer.empty:

            customer = matching_customer.iloc[0]

            feature_columns = [
                "Age_Group",
                "Region",
                "Customer_Segment",
                "Tenure_Months",
                "Monthly_Spend_INR",
                "Transactions_90D",
                "Support_Tickets_90D",
                "Avg_Response_Hours",
                "Satisfaction_Score",
                "App_Logins_30D",
                "Days_Since_Last_Purchase",
                "Discount_Usage_Pct",
                "Payment_Failures_90D"
            ]

            input_df = pd.DataFrame([
                customer[feature_columns]
            ])

            result = model.predict(input_df)[0]

            probability = round(
                model.predict_proba(input_df)[0][1] * 100, 2
            )

            prediction = "Churn" if result == 1 else "Not Churn"

        else:
            error = "Customer ID not found."

    return render_template(
        "customer_insights.html",
        customer=customer,
        prediction=prediction,
        probability=probability,
        error=error
    )

if __name__ == "__main__":
    app.run(debug=True)
