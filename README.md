# Heart Disease Prediction App

A Streamlit application that predicts whether a patient is at high or low risk of heart disease. The application loads a serialized AdaBoost classifier and presents seven clinical inputs in a simple web interface.

## How It Works

1. `app.py` loads `model.pkl` with `joblib`.
2. Streamlit collects the patient's age, chest pain type, cholesterol, maximum heart rate, angina status, oldpeak, and ST slope.
3. The values are passed to the model as one NumPy feature array in the order used during training.
4. The AdaBoost model predicts binary class `0` (low risk) or `1` (high risk).
5. Streamlit displays a success or warning message based on the prediction.

The `Stratified_K_fold_Optimization.ipynb` notebook contains the data analysis and model comparison workflow. It:

- Loads and explores the heart disease dataset.
- Converts the target into a binary low-risk/high-risk label.
- Uses Boruta to select informative features.
- Compares AdaBoost, XGBoost, logistic regression, KNN, and CatBoost.
- Applies Stratified K-fold cross-validation and hyperparameter tuning.
- Trains an AdaBoost classifier and saves the trained ensemble.

## Model

The deployed `model.pkl` is an AdaBoost classifier trained with:

| Setting | Value |
| --- | --- |
| Base estimator | `DecisionTreeClassifier` |
| Base estimator depth | 3 |
| Number of estimators | 200 |
| Learning rate | 0.8 |
| Random state | 42 |

The notebook's 15-fold cross-validation experiment with AdaBoost reported:

| Metric | Result |
| --- | --- |
| Mean accuracy | 81.19% |
| Accuracy standard deviation | 5.51% |
| Low-risk precision / recall | 78.31% / 71.50% |
| High-risk precision / recall | 82.75% / 87.35% |

The initial test split produced 74.77% accuracy and a 0.8305 ROC-AUC score before cross-validation tuning.

## Input Features

The seven inputs must match the order and meaning expected by `model.pkl`:

| Input | Units or values | Description |
| --- | --- | --- |
| Age | Years | Patient age |
| CP | 1-4 | Chest pain type: 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic |
| Cholesterol | mg/dl | Serum cholesterol |
| Thalach | Beats/minute | Maximum heart rate achieved |
| Exang | 0 or 1 | Exercise-induced angina: 0 no, 1 yes |
| Oldpeak | Numeric | ST depression induced by exercise |
| Slope | 1-3 | Peak exercise ST segment slope |

## Project Files

- `app.py`: Streamlit user interface and model prediction entry point.
- `model.pkl`: Serialized, trained AdaBoost model.
- `Sathvi.csv`: Dataset containing 531 observations and the seven selected features plus the binary target.
- `Stratified_K_fold_Optimization.ipynb`: Dataset analysis, feature selection, model experiments, cross-validation, and tuning.
- `requirements.txt`: Python dependencies.

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, typically `http://localhost:8501`.

> **Python compatibility:** `model.pkl` was serialized with scikit-learn 1.7.2. The pinned dependency avoids an incompatible unpickling error with newer scikit-learn releases.

## Dataset

The checked-in `Sathvi.csv` has 531 rows. The original target has values from 0 to 4, and the notebook maps target `0` to low risk and every non-zero value to high risk. The resulting binary target has 207 low-risk and 324 high-risk observations.

## Important Note

This application is for educational and demonstration purposes only. It is not a medical diagnosis tool and should not replace assessment by a qualified healthcare professional.
