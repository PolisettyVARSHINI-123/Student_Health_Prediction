import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


FEATURES = [
    "q1_age",
    "q2_sex",
    "q3_grade_level",
    "race_ethnicity",
    "q80_social_media_frequency",
    "q85_school_night_sleep_hours",
    "q87_self_reported_grades",
    "q76_days_active_60_minutes",
    "q77_pe_class_days",
    "q78_sports_teams",
    "q97_muscle_strengthening_days",
    "q75_breakfast_days",
    "q69_fruit_frequency",
    "q70_green_salad_frequency",
    "q74_soda_frequency",
    "q96_plain_water_frequency",
    "q24_bullied_at_school",
    "q25_electronically_bullied",
    "q103_feel_close_to_people_at_school",
    "q86_usual_sleeping_place",
]

TARGET = "q84_poor_mental_health_frequency"


def prepare_data(df: pd.DataFrame):
    """
    Prepare features, target and survey weights.
    """
    required_columns = FEATURES + [TARGET, "survey_weight", "stratum", "psu"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = df.copy()

    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data["survey_weight"] = pd.to_numeric(
        data["survey_weight"], errors="coerce"
    )

    data = data.dropna(
        subset=[TARGET, "survey_weight", "stratum", "psu"]
    )

    data = data[
        data[TARGET].between(1, 5)
        & (data["survey_weight"] > 0)
    ].copy()

    X = data[FEATURES].copy()
    y = data[TARGET].astype(int)
    weights = data["survey_weight"].astype(float)

    groups = (
        data["stratum"].astype(str)
        + "_"
        + data["psu"].astype(str)
    )

    return X, y, weights, groups


def build_preprocessor():
    """
    Build preprocessing pipeline for categorical survey features.
    """
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, FEATURES)
        ],
        remainder="drop",
    )

    return preprocessor


