import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="wide"
)

FEATURES = [
    "CGPA", "Internships", "Projects", "Aptitude_Score",
    "Communication_Score", "Technical_Skills"
]
MODEL_PATH = Path("student_placement_model.pkl")


@st.cache_resource
def train_models():
    # Same synthetic dataset-generation method as Experiment 10.
    np.random.seed(42)
    n = 500
    data = {
        "CGPA": np.round(np.random.uniform(5, 10, n), 2),
        "Internships": np.random.randint(0, 5, n),
        "Projects": np.random.randint(0, 7, n),
        "Aptitude_Score": np.random.randint(30, 101, n),
        "Communication_Score": np.random.randint(30, 101, n),
        "Technical_Skills": np.random.randint(30, 101, n)
    }
    df = pd.DataFrame(data)

    score = (
        df["CGPA"] * 8
        + df["Internships"] * 5
        + df["Projects"] * 3
        + df["Aptitude_Score"] * 0.25
        + df["Communication_Score"] * 0.15
        + df["Technical_Skills"] * 0.30
    )
    score = score + np.random.normal(0, 5, n)
    df["Placement"] = (score >= 105).astype(int)

    X = df[FEATURES]
    y = df["Placement"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42
        ),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ])
    }

    for model in models.values():
        model.fit(X_train, y_train)

    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        {
            "n_estimators": [50, 100, 150],
            "max_depth": [3, 5, 7, 10],
            "min_samples_split": [2, 5]
        },
        cv=5, scoring="accuracy", n_jobs=-1
    )
    grid.fit(X_train, y_train)
    models["Tuned Random Forest"] = grid.best_estimator_

    rows = []
    predictions = {}
    for name, model in models.items():
        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1 Score": f1_score(y_test, pred, zero_division=0)
        })

    results = pd.DataFrame(rows)
    best_name = results.loc[results["F1 Score"].idxmax(), "Model"]
    best_model = models[best_name]
    joblib.dump(best_model, MODEL_PATH)

    return df, X_test, y_test, models, predictions, results, best_name, best_model, grid.best_params_


df, X_test, y_test, models, predictions, results, best_name, best_model, best_params = train_models()

st.title("🎓 Student Placement Prediction")
st.write(
    "Enter student academic and skill details to estimate placement status. "
    "This demonstration uses the synthetic dataset created in Experiment 10."
)

with st.sidebar:
    st.header("Student Details")
    cgpa = st.number_input("CGPA", min_value=5.0, max_value=10.0, value=7.0, step=0.01)
    internships = st.number_input("Number of Internships", min_value=0, max_value=4, value=1, step=1)
    projects = st.number_input("Number of Projects", min_value=0, max_value=6, value=2, step=1)
    aptitude = st.slider("Aptitude Score", 30, 100, 70)
    communication = st.slider("Communication Score", 30, 100, 70)
    technical = st.slider("Technical Skills Score", 30, 100, 70)
    predict_clicked = st.button("Predict Placement", type="primary", use_container_width=True)

st.subheader("Model Performance")
st.caption("Models are evaluated on the same 20% test split used in the experiment.")
st.dataframe(results.style.format({
    "Accuracy": "{:.3f}", "Precision": "{:.3f}",
    "Recall": "{:.3f}", "F1 Score": "{:.3f}"
}), use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Accuracy comparison**")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=results, x="Model", y="Accuracy", ax=ax)
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.markdown(f"**Confusion matrix — {best_name}**")
    best_pred = predictions[best_name]
    cm = confusion_matrix(y_test, best_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Not Placed", "Placed"],
        yticklabels=["Not Placed", "Placed"]
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Placement Prediction")
st.write(f"**Selected best model (highest test F1-score):** {best_name}")

if predict_clicked:
    student = pd.DataFrame([{
        "CGPA": cgpa,
        "Internships": internships,
        "Projects": projects,
        "Aptitude_Score": aptitude,
        "Communication_Score": communication,
        "Technical_Skills": technical
    }], columns=FEATURES)

    prediction = int(best_model.predict(student)[0])
    if hasattr(best_model, "predict_proba"):
        probability = float(best_model.predict_proba(student)[0][prediction])
    else:
        probability = None

    if prediction == 1:
        st.success("Student is likely to be PLACED.")
    else:
        st.warning("Student is likely to be NOT PLACED.")

    if probability is not None:
        st.metric("Model confidence for predicted class", f"{probability * 100:.1f}%")
        st.progress(probability)

st.info(
    "Educational demonstration only: the dataset is randomly generated, not real student "
    "placement data. Predictions should not be used for actual hiring or admission decisions."
)

with st.expander("View dataset sample and dataset details"):
    st.dataframe(df.head(10), use_container_width=True)
    st.write("Dataset shape:", df.shape)
    st.write("Placement counts (0 = Not Placed, 1 = Placed):")
    st.write(df["Placement"].value_counts().sort_index())
    st.write("Best Random Forest parameters:", best_params)

with st.expander("Classification report for selected model"):
    st.text(classification_report(
        y_test, predictions[best_name],
        labels=[0, 1], target_names=["Not Placed", "Placed"],
        zero_division=0
    ))
