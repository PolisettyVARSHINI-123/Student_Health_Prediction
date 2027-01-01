# 🧠 Student Mental Health Prediction

### Machine Learning-Based Analysis of Student Mental Health Survey Data

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview

Student Mental Health Prediction is a machine learning project that analyzes student survey data from the **2023 Youth Risk Behavior Survey (YRBS)** to predict the reported frequency of poor mental health.

The project explores how factors such as sleep, social media usage, physical activity, bullying, academic performance, and school connectedness relate to students' reported mental health.

The goal is to develop and evaluate machine learning regression models using survey-weighted evaluation metrics and group-based cross-validation.

> **Disclaimer:** This project predicts a survey response, not a clinical diagnosis. It is intended for educational and research purposes only.

## 🎯 Project Objectives

- Analyze student mental health survey data.
- Perform exploratory data analysis (EDA).
- Clean and preprocess survey data.
- Identify relevant lifestyle and school-related features.
- Train multiple machine learning regression models.
- Compare models using survey-weighted evaluation metrics.
- Perform hyperparameter tuning.
- Select and save trained models.

## 📂 Dataset Information

- **Dataset:** YRBS 2023 Student Health Dataset
- **Total records loaded:** 20,103
- **Features selected:** 20
- **Target variable:** `q84_poor_mental_health_frequency`
- **Valid records after preprocessing:** 15,705

### Target Variable

`q84_poor_mental_health_frequency`

The target represents the reported frequency of poor mental health on an ordinal scale:

| Value | Meaning |
|---|---|
| 1 | Never |
| 2 | Rarely |
| 3 | Sometimes |
| 4 | Most of the time |
| 5 | Always |

## 🛠️ Technologies Used

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
- Joblib

## ⚙️ Machine Learning Workflow

1. Data loading
2. Exploratory Data Analysis
3. Data cleaning and preprocessing
4. Feature selection
5. Missing-value imputation
6. One-hot encoding
7. Group-based cross-validation
8. Model training
9. Model comparison
10. Model evaluation
11. Hyperparameter tuning
12. Final model and preprocessor serialization

## 🤖 Models Implemented

Five regression algorithms were evaluated:

- Ridge Regression
- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor
- Hist Gradient Boosting Regressor

### Model Comparison

| Model | Weighted RMSE | Weighted R² |
|---|---:|---:|
| Gradient Boosting | **1.0737** | **0.2071** |
| Hist Gradient Boosting | 1.0802 | 0.1976 |
| Ridge Regression | 1.0814 | 0.1958 |
| Random Forest | 1.1095 | 0.1535 |
| Extra Trees | 1.4267 | -0.3998 |

**Selected model:** Gradient Boosting Regressor.

## 🎯 Hyperparameter Tuning

Hyperparameter tuning was performed using `GradientBoostingRegressor`.

- Used `GroupKFold` cross-validation with 3 folds.
- Evaluated different hyperparameter configurations.
- Selected the best configuration based on mean survey-weighted RMSE.
- Trained and saved the tuned model.
- Compared predictions against a weighted-mean baseline.

Tuning results are available in:

- `outputs/results/gradient_boosting_tuning_results.csv`
- `outputs/results/final_tuning_summary.csv`

## 📊 Final Model Evaluation

The original selected Gradient Boosting model was evaluated using a held-out group-based test split.

| Evaluation Metric | Result |
|---|---:|
| Weighted MAE | 0.9796 |
| Weighted RMSE | 1.1861 |
| Weighted R² | 0.1469 |
| Baseline Weighted RMSE | 1.2919 |

The original model achieved a lower weighted RMSE than the weighted-mean baseline.

Evaluation results are saved in `outputs/results/final_model_evaluation.csv`.

## 📈 Visualizations

The project includes visualizations such as:

- Target distribution
- Correlation heatmap
- Missing values heatmap
- Model comparison
- Actual vs predicted values
- Prediction error distribution
- Residuals vs predicted values
- Model vs baseline comparison
- Model evaluation heatmap
- Actual vs predicted heatmap

All plots are available in `outputs/plots/`.

## 📁 Project Structure

```text
student_mental_health_prediction/
│
├── data/
│   └── student_health_yrbs2023.csv
│
├── models/
│   ├── best_model.pkl
│   ├── final_mental_health_model.pkl
│   ├── preprocessor.pkl
│   ├── tuned_mental_health_model.pkl
│   └── tuned_preprocessor.pkl
│
├── notebooks/
│   ├── 01.EDA.ipynb
│   ├── 02.Data_Preprocessing.ipynb
│   ├── 03.ModelTraining.ipynb
│   ├── 04.ModelEvaluation.ipynb
│   └── 05.Model_Tuning.ipynb
│
├── outputs/
│   ├── plots/
│   └── results/
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/PolisettyVARSHINI-123/.git
cd Student_Health_Prediction
```



### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Train machine learning models

```bash
python -m src.train
```

### 6. Evaluate the model

```bash
python -m src.evaluate
```

## 💾 Model Artifacts

The trained models and preprocessing artifacts are saved in the `models/` directory.

- `best_model.pkl`
- `final_mental_health_model.pkl`
- `preprocessor.pkl`
- `tuned_mental_health_model.pkl`
- `tuned_preprocessor.pkl`

Evaluation and tuning results are saved in `outputs/results/`.

## 🔮 Future Improvements

- Improve predictive performance and generalization.
- Explore permutation importance and SHAP for model explainability.
- Build an interactive Streamlit application.
- Explore ordinal regression approaches.
- Evaluate performance across different student groups.

## 👩‍💻 Author

**Varshini Polisetty**

GitHub: [PolisettyVARSHINI-123](https://github.com/PolisettyVARSHINI-123)

## 📜 Disclaimer

This project is developed for educational and research purposes. It does not provide medical advice, diagnose mental health conditions, or replace professional mental healthcare.