"""Fit the notebook-selected models and prepare aggregate cohort results."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from student_preprocessing import (
    MODEL_FEATURES,
    RANDOM_STATE,
    RISK_LABELS,
    TARGET_FIELD,
    load_students,
    make_preprocessor,
    risk_from_grade,
    split_rows,
)


INTAKE_FIELDS = {
    "age": ("Age", {age: str(age) for age in range(15, 23)}),
    "failures": ("Past class failures", {0: "None", 1: "One", 2: "Two", 3: "Three"}),
    "traveltime": ("Travel time to school", {
        1: "Under 15 minutes", 2: "15–30 minutes", 3: "30–60 minutes", 4: "Over 60 minutes",
    }),
    "Medu": ("Mother's education", {
        0: "None", 1: "Primary, through grade 4", 2: "Grades 5–9",
        3: "Secondary", 4: "Higher education",
    }),
    "Fedu": ("Father's education", {
        0: "None", 1: "Primary, through grade 4", 2: "Grades 5–9",
        3: "Secondary", 4: "Higher education",
    }),
    "nursery": ("Attended nursery school", {"yes": "Yes", "no": "No"}),
    "reason": ("Reason for choosing the school", {
        "home": "Close to home", "reputation": "School reputation",
        "course": "Course preference", "other": "Other",
    }),
}
DEFAULT_PROFILE = {
    "age": 17, "failures": 1, "traveltime": 3, "Medu": 2, "Fedu": 2,
    "nursery": "yes", "reason": "course",
}
BEHAVIOR_FIELDS = {
    "studytime": "Study time", "freetime": "Free time", "goout": "Going out",
    "Dalc": "Weekday alcohol", "Walc": "Weekend alcohol",
    "activities": "Activities", "absences": "Absences (log)",
}


@dataclass(frozen=True)
class Estimate:
    grade: float
    risk: str
    probabilities: dict[str, float]


@dataclass(frozen=True)
class Evaluation:
    test_records: int
    macro_f1: float
    high_risk_caught: int
    high_risk_total: int
    grade_mae: float


@dataclass
class AppModels:
    classifier: Pipeline
    regressor: Pipeline
    evaluation: Evaluation
    group_summary: pd.DataFrame
    behavior_profiles: pd.DataFrame
    training_records: int

    def predict(self, profile: dict) -> Estimate:
        """Use the same raw columns and transformations as the training notebooks."""
        if set(profile) != set(MODEL_FEATURES):
            raise ValueError("Provide all seven intake fields.")
        for field, (_, options) in INTAKE_FIELDS.items():
            value = profile[field]
            if type(value) not in (int, str) or value not in options:
                raise ValueError(f"Choose a valid value for {INTAKE_FIELDS[field][0]}.")
        row = pd.DataFrame([profile], columns=MODEL_FEATURES)
        scores = self.classifier.predict_proba(row)[0]
        classes = self.classifier.classes_
        risk = str(classes[scores.argmax()])
        probabilities = dict(zip(classes, map(float, scores), strict=True))
        grade = float(np.clip(self.regressor.predict(row)[0], 0, 20))
        return Estimate(grade, risk, {label: probabilities[label] for label in RISK_LABELS})


def summarize_behavior(students: pd.DataFrame):
    """Reproduce Notebook 06 and return group summaries only."""
    behavior = students.loc[:, list(BEHAVIOR_FIELDS)].copy()
    behavior["activities"] = behavior["activities"].map({"no": 0, "yes": 1})
    behavior["absences"] = np.log1p(behavior["absences"])
    scaled = StandardScaler().fit_transform(behavior)
    clusterer = KMeans(n_clusters=2, n_init=20, random_state=RANDOM_STATE)
    labels = pd.Series(clusterer.fit_predict(scaled), index=students.index)
    group_map = {cluster_id: f"Group {i}" for i, cluster_id in enumerate(labels.value_counts().index, 1)}
    groups = labels.map(group_map).rename("Group")

    outcomes = pd.DataFrame({"Group": groups, "Grade": students[TARGET_FIELD]})
    outcomes["Below pass"] = outcomes["Grade"].lt(10)
    summary = outcomes.groupby("Group").agg(
        Students=("Grade", "size"), Mean_grade=("Grade", "mean"),
        Below_pass=("Below pass", "sum"),
    ).reindex(group_map.values())
    summary["Below_pass_share"] = summary["Below_pass"] / summary["Students"]
    profiles = pd.DataFrame(scaled, columns=BEHAVIOR_FIELDS.values(), index=students.index)
    return summary, profiles.groupby(groups).mean().reindex(group_map.values())


def load_app_models(csv_path: str | Path) -> AppModels:
    students = load_students(csv_path)
    inputs = students.loc[:, MODEL_FEATURES]
    grades = students[TARGET_FIELD]
    risk = risk_from_grade(grades)
    train_rows, test_rows = split_rows(inputs.index, risk)
    train, test = inputs.loc[train_rows], inputs.loc[test_rows]

    # The already selected settings from Notebooks 04–05. The holdout only measures errors.
    classifier = Pipeline([
        ("preprocess", make_preprocessor(with_engineered_features=True)),
        ("select", SelectPercentile(f_classif, percentile=60)),
        ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])
    regressor = Pipeline([
        ("preprocess", make_preprocessor(with_engineered_features=True)),
        ("model", Ridge(alpha=10.0)),
    ])
    with threadpool_limits(limits=1):
        classifier.fit(train, risk.loc[train_rows])
        regressor.fit(train, grades.loc[train_rows])
        predicted_risk = classifier.predict(test)
        predicted_grades = np.clip(regressor.predict(test), 0, 20)
        summary, profiles = summarize_behavior(students)

    actual_risk = risk.loc[test_rows]
    high_risk = actual_risk.eq(RISK_LABELS[0])
    evaluation = Evaluation(
        test_records=len(test_rows),
        macro_f1=float(f1_score(actual_risk, predicted_risk, labels=RISK_LABELS, average="macro")),
        high_risk_caught=int((high_risk & (predicted_risk == RISK_LABELS[0])).sum()),
        high_risk_total=int(high_risk.sum()),
        grade_mae=float(mean_absolute_error(grades.loc[test_rows], predicted_grades)),
    )
    return AppModels(classifier, regressor, evaluation, summary, profiles, len(train_rows))
