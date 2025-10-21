import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# ------------------------------
# Streamlit Configuration
# ------------------------------
st.set_page_config(page_title="Employee Attrition Predictor", layout="wide")
st.title("💼 AI-Powered Employee Attrition Prediction System")
st.markdown("This system predicts whether an employee is likely to leave or stay based on HR analytics data.")

# ------------------------------
# Load Dataset
# ------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("employee.csv")

data = load_data()

# ------------------------------
# Sidebar Navigation
# ------------------------------
st.sidebar.header("⚙️ Configuration")
option = st.sidebar.radio("Choose View", 
                          ["Dataset Overview", "Data Visualization", "Model Training", "Predict Attrition"])

# ------------------------------
# Data Preprocessing
# ------------------------------
le = LabelEncoder()
for col in data.select_dtypes('object').columns:
    data[col] = le.fit_transform(data[col])

X = data.drop('Attrition', axis=1)
y = data['Attrition']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Handle imbalance
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------
# App Sections
# ------------------------------

# 1️⃣ Dataset Overview
if option == "Dataset Overview":
    st.subheader("📘 Dataset Overview")
    st.write(data.head())
    st.write(f"Shape: {data.shape}")
    st.write("Missing Values:", int(data.isnull().sum().sum()))
    st.write("Attrition Distribution:")
    st.bar_chart(data['Attrition'].value_counts())

# 2️⃣ Data Visualization
elif option == "Data Visualization":
    st.subheader("📊 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(data.corr(), cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.subheader("📈 Age vs Monthly Income (Colored by Attrition)")
    fig, ax = plt.subplots()
    sns.scatterplot(x=data['Age'], y=data['MonthlyIncome'], hue=data['Attrition'], palette="Set2", ax=ax)
    st.pyplot(fig)

# 3️⃣ Model Training
elif option == "Model Training":
    st.subheader("🧠 Train Machine Learning Models")
    model_choice = st.selectbox("Select Model", ["Random Forest", "XGBoost"])
    
    if st.button("🚀 Train Model"):
        if model_choice == "Random Forest":
            model = RandomForestClassifier(n_estimators=200, random_state=42)
        else:
            model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)

        st.success(f"✅ {model_choice} Accuracy: {acc:.2f}")
        st.write("### 📊 Classification Report")
        st.code(classification_report(y_test, preds))
        st.write("### 🔢 Confusion Matrix")
        st.write(confusion_matrix(y_test, preds))

# 4️⃣ Predict Attrition
elif option == "Predict Attrition":
    st.subheader("🔮 Predict Employee Attrition")

    # Collect user input
    age = st.slider("Age", 18, 60, 30)
    salary = st.number_input("Monthly Income", min_value=1000, max_value=20000, value=5000)
    years = st.slider("Years at Company", 0, 40, 5)
    job_sat = st.selectbox("Job Satisfaction (1=Low, 4=High)", [1, 2, 3, 4])
    worklife = st.selectbox("Work-Life Balance (1=Poor, 4=Excellent)", [1, 2, 3, 4])
    overtime = st.selectbox("OverTime (Yes=1, No=0)", [0, 1])

    # Use only selected features for prediction
    cols = ['Age', 'MonthlyIncome', 'YearsAtCompany', 'JobSatisfaction', 'WorkLifeBalance', 'OverTime']
    subset_X = data[cols]
    subset_y = data['Attrition']

    # Prepare and train smaller model
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(subset_X, subset_y, test_size=0.2, random_state=42)
    scaler_s = StandardScaler()
    X_train_s = scaler_s.fit_transform(X_train_s)
    X_test_s = scaler_s.transform(X_test_s)

    rf = RandomForestClassifier(n_estimators=150, random_state=42)
    rf.fit(X_train_s, y_train_s)

    # Prepare user input for prediction
    input_data = np.array([[age, salary, years, job_sat, worklife, overtime]])
    input_data = scaler_s.transform(input_data)

    # Prediction
    prediction = rf.predict(input_data)[0]
    proba = rf.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"🚫 The employee is **likely to leave** (Attrition Probability: {proba:.2f})")
    else:
        st.success(f"✅ The employee is **likely to stay** (Attrition Probability: {1-proba:.2f})")

    st.markdown("---")
    st.info("💡 *Tip: Higher job satisfaction and work-life balance reduce attrition probability.*")
