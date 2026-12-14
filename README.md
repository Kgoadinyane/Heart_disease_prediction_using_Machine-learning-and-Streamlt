# Heart Disease Project: Code Explanation

This is a supplementary README that explains how the project works. It does not replace or modify the existing `README.md`.

## What the Project Does

The project contains a Streamlit web application that predicts whether a patient is at low or high risk for heart disease. The application loads a previously trained machine learning model from `model.pkl` and uses seven clinical values entered by the user.

The application does not train the model while it is running. Training and model tuning are performed in the Jupyter notebook.

## Repository Files

- `app.py` - defines the Streamlit interface and performs predictions.
- `model.pkl` - the serialized trained AdaBoost model.
- `Sathvi.csv` - the 531-row heart-disease dataset used for the notebook and saved model workflow.
- `Stratified_K_fold_Optimization.ipynb` - data exploration, feature selection, cross-validation, and model tuning experiments.
- `requirements.txt` - Python packages needed by the project.
- `.gitignore` - files and directories Git should ignore.
- `README.md` - the project's existing overview.

## How `app.py` Works

### 1. Import dependencies

```python
import streamlit as st
import numpy as np
import joblib
```

- `streamlit` creates the web interface.
- `numpy` arranges the entered values into the two-dimensional array required by scikit-learn.
- `joblib` loads the serialized model.

### 2. Load the trained model

```python
model = joblib.load("model.pkl")
```

This reads `model.pkl` from the project directory. The serialized model is an:

- `AdaBoostClassifier`
- trained with `DecisionTreeClassifier(max_depth=3)` base estimators
- configured with 200 estimators and a learning rate of `0.8`
- trained for the following seven features:

```text
Age, CP, chol, thalach, exang, oldpeak, slope
```

The model has 7 input features, 0/1 output classes, and one of these exact feature orders must be used for prediction.

### 3. Configure the page

```python
st.set_page_config(...)
st.title(...)
st.write(...)
```

These statements set the browser title, page icon, heading, and introductory text.

### 4. Collect patient details

The app collects:

| Input | UI control | Allowed values |
|---|---|---|
| Age | number input | 1-120 |
| Chest Pain Type (`CP`) | select box | 1-4 |
| Cholesterol (`chol`) | number input | 100-600 mg/dl |
| Maximum Heart Rate (`thalach`) | number input | 60-220 |
| Exercise-Induced Angina (`exang`) | select box | 0 or 1 |
| ST Depression (`oldpeak`) | number input | 0.0-10.0 |
| Peak ST Segment Slope (`slope`) | select box | 1-3 |

The UI controls provide the values, but they do not contain medical validation beyond numeric ranges.

### 5. Create the prediction input

When **Predict** is selected:

```python
features = np.array([[age, cp, chol, thalach, exang, oldpeak, slope]])
prediction = model.predict(features)
```

The outer pair of square brackets creates one patient record. The inner pair creates that patient's seven values. The resulting shape is `(1, 7)`, which is the shape scikit-learn requires for one prediction.

The value order must remain:

```text
[Age, CP, Cholesterol, Maximum Heart Rate, Exang, Oldpeak, Slope]
```

### 6. Interpret the prediction

```python
if prediction[0] == 1:
    st.error("High Risk of Heart Disease")
else:
    st.success("Low Risk of Heart Disease")
```

- `1` means the model predicts high risk.
- `0` means the model predicts low risk.

The app does not currently display the model's probability or confidence score.

## How the Notebook Works

The notebook is an experiment and model-development document, not the Streamlit application itself.

Its main stages are:

1. Import pandas, NumPy, scikit-learn, visualization, and boosting libraries.
2. Load and inspect heart-disease data.
3. Handle missing values.
4. Separate features from the target.
5. Convert the dataset's target into a binary variable: `0` means no disease and every nonzero disease label means disease.
6. Split the data for training and testing.
7. Run 10-fold and 15-fold stratified cross-validation.
8. Test XGBoost baselines and hyperparameter searches.
9. Compare accuracy, precision, recall, F1-score, and ROC-AUC.
10. Save the resulting/deployed model as `model.pkl`.

### Boruta feature selection

The notebook uses Boruta with a random forest to identify features that are more useful than randomized shadow features. The result is printed, but the deployed app's input list comes from the actual saved model and is verified to be the seven features described above.

### Stratified cross-validation

`cross_validate_model` uses `StratifiedKFold`, which preserves the proportion of both classes in every fold. For each fold, it:

- clones the model so that one fold does not reuse fitted state from another;
- fits the clone on the training portion;
- predicts the test portion;
- records accuracy and aggregated predictions;
- prints the classification report and confusion matrix.

The function also reports mean accuracy and standard deviation.

### Hyperparameter tuning

The notebook also demonstrates:

- `GridSearchCV` for XGBoost parameters;
- `RandomizedSearchCV` for a broader parameter search;
- Optuna trials for additional XGBoost tuning.

These are experiments. The deployed file is specifically an AdaBoost model, not an XGBoost model.

## Dataset Behavior

`Sathvi.csv` has 531 rows and 12 columns:

```text
Age, Sex, CP, trestbps, chol, fbs, restecg,
thalach, exang, oldpeak, slope, target
```

The raw `target` column contains values `0`, `1`, `2`, `3`, and `4`. The notebook converts every nonzero value to binary class `1`, representing disease, before binary classification.

## Running the App

Create a virtual environment and install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit in a browser.

## Important Runtime and Maintenance Notes

- The saved model was created with scikit-learn 1.7.2. `requirements.txt` does not currently pin scikit-learn or joblib versions, so a newer environment may fail to load or predict with the old `.pkl` file.
- The notebook contains a separate first data-loading section that refers to `heart_disease_uci.csv`, which is not present in this repository. Run the `Sathvi.csv` section if working only with the included dataset.
- The notebook includes both XGBoost tuning and an AdaBoost deployment workflow. It should not be assumed that every cell produces the currently deployed `model.pkl`.
- The prediction is a machine-learning estimate and is not a medical diagnosis.
