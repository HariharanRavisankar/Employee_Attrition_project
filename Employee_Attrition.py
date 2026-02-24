import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score


# 1️⃣ Load dataset (NO dtype conversion)
df = pd.read_csv("Employee-Attrition - Employee-Attrition.csv")

print("Dataset Shape:", df.shape)

# 2️⃣ Drop unnecessary columns
drop_cols = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]
df.drop(columns=drop_cols, inplace=True)

# 3️⃣ Encode target
df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

# 4️⃣ Split features & target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# 5️⃣ Define categorical columns manually (IMPORTANT)
categorical_cols = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime"
]

# 6️⃣ Everything else is numerical
numerical_cols = [col for col in X.columns if col not in categorical_cols]

# 7️⃣ Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

# 8️⃣ Full pipeline
model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=300, random_state=42))
])

# 9️⃣ Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 🔟 Train
model.fit(X_train, y_train)

# 11️⃣ Evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\nModel Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("AUC-ROC:", roc_auc_score(y_test, y_prob))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 12️⃣ Save model & column order
joblib.dump(model, "attrition_model.pkl")
joblib.dump(X.columns.tolist(), "feature_columns.pkl")

print("\nModel saved successfully.")