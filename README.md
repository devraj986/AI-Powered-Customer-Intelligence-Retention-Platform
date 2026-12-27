
# AI-Powered Customer Intelligence and Retention Platform

## Project Information
- Project ID: BCA-S6-MAJOR-AI-001
- Course: Bachelor of Computer Applications (BCA)
- Semester: 6
- Project Type: Major Project

## Project Overview
This project is an AI-based customer intelligence and retention platform designed to analyze customer data and predict potential customer churn.

It uses machine learning techniques to identify customer behavior patterns and provide insights that can help businesses understand customer retention.

## Objectives
- Analyze customer information and behavior.
- Identify patterns related to customer churn.
- Predict whether a customer is likely to churn.
- Display customer statistics through a dashboard.
- Provide region-wise and segment-wise customer insights.
- Evaluate machine learning model performance.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- Matplotlib
- Seaborn
- HTML
- CSS
- SQLite (planned / not implemented)

## Machine Learning Models
The following models were evaluated:
1. Decision Tree
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)

The SVM model was selected based on its F1-score.

## Application Features
1. Customer Dashboard
2. Customer Churn Prediction
3. Customer Analysis
4. Model Performance Evaluation
5. Customer-Level Insights

## Dataset
The project uses the customer dataset provided for the student project.

- Total records: 2,200
- Total columns: 15
- Target variable: Churned

## Project Structure
```text
AI_Cust_Retention_Proj/
├── app.py
├── requirements.txt
├── data/
├── models/
├── src/
├── static/
├── templates/
└── tests/
```

## How to Run the Project

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the Flask application
```bash
python app.py
```

### Step 3: Open in browser
```text
http://127.0.0.1:5000
```

## Testing
The application was tested using Pytest.

Current result:
- 5 automated tests passed.

## Model Evaluation
The selected SVM model achieved:
- Accuracy: 56.14%
- Precision: 32.02%
- Recall: 44.19%
- F1-Score: 37.13%
- ROC-AUC: 54.27%

The model provides decision-support predictions and does not guarantee customer behavior.

## Future Enhancements
- Database integration.
- Cloud deployment.
- Advanced customer segmentation.
- Improved churn prediction accuracy.
