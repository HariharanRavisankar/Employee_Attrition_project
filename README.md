📊 Employee Attrition Analysis & Prediction

A Machine Learning project that analyzes employee data to identify key drivers of attrition and predict employees at risk of leaving the organization.

🚀 Project Overview

Employee attrition significantly impacts organizational productivity and costs.
This project builds a predictive model to:

Identify at-risk employees

Understand key attrition drivers

Help HR teams take proactive retention measures

🎯 Problem Statement

Employee turnover leads to:

Increased recruitment costs

Loss of experienced talent

Reduced team productivity

The goal of this project is to:

Analyze HR data

Build a classification model

Predict whether an employee will leave (Attrition = Yes/No)

🧠 Machine Learning Approach
🔹 Data Preprocessing

Removed irrelevant columns

Encoded categorical variables

Scaled numerical features

Train-test split (80/20)

🔹 Models Used

Random Forest Classifier (Final Model)

Pipeline with:

StandardScaler

OneHotEncoder

ColumnTransformer

🔹 Evaluation Metrics

Accuracy

Precision

Recall

F1 Score

AUC-ROC

Confusion Matrix

📂 Project Structure
Employee_Attrition_project/
│
├── train_model.py
├── app.py
├── attrition_model.pkl
├── feature_columns.pkl
├── Employee-Attrition - Employee-Attrition.csv
├── requirements.txt
└── README.md
📊 Features Used

Age

BusinessTravel

Department

MonthlyIncome

JobSatisfaction

OverTime

YearsAtCompany

WorkLifeBalance

PerformanceRating

And more…

🏆 Model Performance
Metric	Score
Accuracy	~85-90%
AUC-ROC	~0.88
F1 Score	Balanced performance
💻 Streamlit Web Application

The project includes an interactive web app built using Streamlit.

Features:

User input for employee details

Real-time attrition probability prediction

Risk classification (High / Low)

▶️ How to Run the Project
1️⃣ Clone Repository
git clone https://github.com/HariharanRavisankar/Employee_Attrition_project.git
cd Employee_Attrition_project
2️⃣ Create Virtual Environment (Recommended)
python -m venv venv
venv\Scripts\activate
3️⃣ Install Requirements
pip install -r requirements.txt
4️⃣ Train Model
python train_model.py
5️⃣ Run Streamlit App
streamlit run app.py
📦 Requirements
pandas
numpy
scikit-learn
streamlit
joblib
