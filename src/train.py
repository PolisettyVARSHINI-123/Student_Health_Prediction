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
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import load_data
from src.preprocessing import prepare_data, build_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def weighted_rmse(y_true, y_pred, weights):
    return mean_squared_error(
        y_true, y_pred, sample_weight=weights
    ) ** 0.5


def train_models():
    df = load_data()
    X, y, weights, groups = prepare_data(df)

    models = {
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

    cv = GroupKFold(n_splits=5)
    results = []

    for model_name, model in models.items():
        print(f"\nTraining: {model_name}")

        fold_actual = []
        fold_predictions = []
        fold_weights = []

        for train_idx, valid_idx in cv.split(X, y, groups):
            X_train = X.iloc[train_idx]
            X_valid = X.iloc[valid_idx]

            y_train = y.iloc[train_idx]
            y_valid = y.iloc[valid_idx]

            train_weights = weights.iloc[train_idx]
            valid_weights = weights.iloc[valid_idx]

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

            predictions = pipeline.predict(X_valid)

            fold_actual.extend(y_valid.tolist())
            fold_predictions.extend(predictions.tolist())
            fold_weights.extend(valid_weights.tolist())

        mae = mean_absolute_error(
            fold_actual,
            fold_predictions,
            sample_weight=fold_weights,
        )

        rmse = weighted_rmse(
            fold_actual,
            fold_predictions,
            fold_weights,
        )

        r2 = r2_score(
            fold_actual,
            fold_predictions,
            sample_weight=fold_weights,
        )

        results.append({
            "Model": model_name,
            "Weighted_MAE": mae,
            "Weighted_RMSE": rmse,
            "Weighted_R2": r2,
        })

        print(f"Weighted MAE: {mae:.4f}")
        print(f"Weighted RMSE: {rmse:.4f}")
        print(f"Weighted R2: {r2:.4f}")

    results_df = pd.DataFrame(results).sort_values(
        by="Weighted_RMSE"
    )

    results_df.to_csv(
        RESULTS_DIR / "weighted_group_cv_results.csv",
        index=False,
    )

    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    print("\nBest model:", best_model_name)

    return results_df


if __name__ == "__main__":
    train_models()
