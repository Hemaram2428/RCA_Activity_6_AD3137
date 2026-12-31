# Experiment 10 – Student Placement Prediction

A Streamlit application based on the Experiment 10 workflow:
- Generate the same 500-row synthetic student dataset
- Train Logistic Regression, Decision Tree, Random Forest and KNN
- Tune Random Forest using GridSearchCV
- Compare Accuracy, Precision, Recall and F1-score
- Select the model with the highest test F1-score
- Predict placement from student inputs

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and this README.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select your repository and branch, and set the main file path to `app.py`.
4. Deploy. Streamlit will provide a public `*.streamlit.app` URL.

## Important note

The experiment creates a synthetic dataset using random values. It is suitable for demonstrating the ML workflow, but it is not real placement data and should not be used for real hiring decisions.
