"""Shared dataset rules and preprocessing for the student performance notebooks."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


NUMERIC_FEATURES = ["age"]
CODED_FEATURES = ["failures", "traveltime", "Medu", "Fedu"]
NOMINAL_FEATURES = ["nursery", "reason"]
MODEL_FEATURES = NUMERIC_FEATURES + CODED_FEATURES + NOMINAL_FEATURES
AUDIT_FEATURES = ["school", "sex", "address"]
LATER_FIELDS = ["G1", "G2", "absences"]
TARGET_FIELD = "G3"
RISK_LABELS = ["High risk", "Near pass threshold", "Lower risk"]
RISK_BINS = [-1, 9, 11, 20]
ENGINEERED_FEATURES = ["parent_education_max", "long_commute_with_past_failure"]
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_students(path="student-por.csv"):
    """Read the source CSV and check the conditions documented during EDA."""
    students = pd.read_csv(Path(path), sep=";")
    grades = students[TARGET_FIELD]
    if not (
        pd.api.types.is_integer_dtype(grades)
        and grades.notna().all()
        and grades.between(0, 20).all()
    ):
        raise ValueError("G3 must contain whole-number final grades from 0 to 20.")

    text_fields = students.select_dtypes(include=["object", "string"]).columns
    has_blank_text = any(students[column].str.strip().eq("").any() for column in text_fields)
    if students.isna().any().any() or has_blank_text or students.duplicated().any():
        raise ValueError("Review the data quality checks before continuing with a changed CSV.")

    return students


def risk_from_grade(grades):
    """Assign the three grade-based risk labels used throughout the project."""
    return pd.cut(grades, bins=RISK_BINS, labels=RISK_LABELS, ordered=True).rename("risk_category")


def split_rows(index, risk):
    """Keep the same held-out student records for classification and regression."""
    return train_test_split(index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=risk)


def add_intake_features(frame):
    """Apply the two row-wise intake feature rules before imputation."""
    highest_education = frame[["Medu", "Fedu"]].max(axis=1, skipna=False)
    commute_and_failure = frame[["traveltime", "failures"]]
    inputs_known = commute_and_failure.notna().all(axis=1)
    combined_flag = (
        frame["traveltime"].ge(3) & frame["failures"].gt(0)
    ).astype(float).where(inputs_known)
    return frame.assign(
        parent_education_max=highest_education,
        long_commute_with_past_failure=combined_flag,
    )


def make_preprocessor(with_engineered_features=False):
    """Return an unfitted pipeline for original or engineered intake features."""
    age_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    category_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    categorical_columns = CODED_FEATURES + NOMINAL_FEATURES
    stages = []
    if with_engineered_features:
        stages.append(("engineer", FunctionTransformer(add_intake_features, validate=False)))
        categorical_columns += ENGINEERED_FEATURES

    prepare = ColumnTransformer([
        ("numeric", age_steps, NUMERIC_FEATURES),
        ("categorical", category_steps, categorical_columns),
    ], remainder="drop")
    stages.append(("prepare", prepare))
    return Pipeline(stages)
