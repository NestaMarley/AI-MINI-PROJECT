# ===============================
# STUDENT DROPOUT PREDICTION APP
# ===============================

# ----------- IMPORTS -----------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ----------- LOAD DATA -----------
@st.cache_data
def load_data():
    df = pd.read_csv("student_data.csv")  # Make sure your dataset is named this
    return df

df = load_data()

st.title("🎓 Student Dropout Prediction System")

# ----------- DATA CLEANING -----------
df = df.drop_duplicates()

# Fill numeric missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Encode target column
le = LabelEncoder()
df["Target"] = le.fit_transform(df["Target"])

# ----------- FEATURE ENGINEERING -----------
# Example: create average grade if columns exist
grade_cols = [col for col in df.columns if "grade" in col.lower()]
if len(grade_cols) >= 2:
    df["Average_Grade"] = df[grade_cols].mean(axis=1)

# ----------- SPLIT DATA -----------
X = df.drop("Target", axis=1)
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------- SCALING -----------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------- MODEL TRAINING -----------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    results[name] = acc

# ----------- BEST MODEL SELECTION -----------
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

st.subheader("📊 Model Performance")
for name, acc in results.items():
    st.write(f"{name} Accuracy: {acc:.2f}")

st.success(f"Best Model: {best_model_name}")

# Save best model
joblib.dump(best_model, "best_model.pkl")
joblib.dump(scaler, "scaler.pkl")

# ----------- CONFUSION MATRIX -----------
st.subheader("Confusion Matrix")

y_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
st.pyplot(fig)

# ----------- PREDICTION SECTION -----------
st.subheader("🔮 Predict Student Risk")

input_data = []

for col in X.columns:
    value = st.number_input(f"Enter {col}", value=0.0)
    input_data.append(value)

if st.button("Predict"):
    input_array = np.array(input_data).reshape(1, -1)
    input_array = scaler.transform(input_array)
    prediction = best_model.predict(input_array)

    if prediction[0] == 1:
        st.error("⚠ High Risk of Dropout")
    else:
        st.success("✅ Low Risk of Dropout")
