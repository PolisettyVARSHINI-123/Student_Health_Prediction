from pathlib import Path
import pickle

import pandas as pd

from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import load_data
from src.preprocessing import prepare_data, build_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


MODELS = {
    "Ridge": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    ),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    ),
    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        random_state=42
    ),
}


def evaluate_model():
    df = load_data()
    X, y, weights, groups = prepare_data(df)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_weights = weights.iloc[train_idx]
    test_weights = weights.iloc[test_idx]

    # Select the model using the saved cross-validation results.
    cv_results_path = RESULTS_DIR / "weighted_group_cv_results.csv"

    if not cv_results_path.exists():
        raise FileNotFoundError(
            "Run src/train.py first to generate model comparison results."
        )

    results_df = pd.read_csv(cv_results_path)
    best_model_name = results_df.iloc[0]["Model"]

    model = MODELS[best_model_name]

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )

    pipeline.fit(
        X_train,
        y_train,
        model__sample_weight=train_weights,
    )

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions,
        sample_weight=test_weights,
    )

    rmse = mean_squared_error(
        y_test,
        predictions,
        sample_weight=test_weights,
    ) ** 0.5

    r2 = r2_score(
        y_test,
        predictions,
        sample_weight=test_weights,
    )

    baseline_prediction = (
        (y_train * train_weights).sum()
        / train_weights.sum()
    )

    baseline_predictions = [baseline_prediction] * len(y_test)

    baseline_rmse = mean_squared_error(
        y_test,
        baseline_predictions,
        sample_weight=test_weights,
    ) ** 0.5

    evaluation_results = pd.DataFrame([{
        "Best_Model": best_model_name,
        "Weighted_MAE": mae,
        "Weighted_RMSE": rmse,
        "Weighted_R2": r2,
        "Baseline_Weighted_RMSE": baseline_rmse,
    }])

    evaluation_results.to_csv(
        RESULTS_DIR / "final_model_evaluation.csv",
        index=False,
    )

    with open(MODEL_DIR / "final_mental_health_model.pkl", "wb") as file:
        pickle.dump(pipeline, file)

    print("\nFinal Model Evaluation")
    print(evaluation_results.to_string(index=False))
    print("\nFinal model saved successfully!")


if __name__ == "__main__":
    evaluate_model()
