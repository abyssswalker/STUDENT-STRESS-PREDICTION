"""Train a Random Forest to predict numeric student stress levels."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TARGET = "stress_level"


def train(data_path: Path, model_path: Path) -> dict:
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    data = pd.read_csv(data_path)
    if TARGET not in data.columns:
        raise ValueError(f"Dataset must contain a '{TARGET}' target column.")
    if data.empty:
        raise ValueError("Dataset has no rows.")

    y = pd.to_numeric(data[TARGET], errors="raise")
    if y.isna().any() or not (y % 1 == 0).all():
        raise ValueError(f"{TARGET} must contain non-missing integer labels.")
    if y.nunique() < 2:
        raise ValueError("At least two stress levels are required to train.")

    X = data.drop(columns=[TARGET])
    if X.shape[1] == 0:
        raise ValueError("Dataset must contain at least one feature column.")

    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()
    transformers = []
    if numeric_features:
        transformers.append(
            ("numeric", SimpleImputer(strategy="median"), numeric_features)
        )
    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            )
        )

    preprocessing = ColumnTransformer(transformers=transformers)
    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y.astype(int), test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "mean_absolute_error": float(mean_absolute_error(y_test, predictions)),
        "test_rows": int(len(y_test)),
        "train_rows": int(len(y_train)),
    }

    # Keep the reported test metrics independent, then fit the deployable model
    # on all available labeled rows.
    pipeline.fit(X, y.astype(int))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": pipeline,
            "target": TARGET,
            "features": X.columns.tolist(),
            "classes": [int(value) for value in pipeline.classes_],
            "metrics": metrics,
        },
        model_path,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a model that predicts numeric stress classes."
    )
    project_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--data",
        type=Path,
        default=project_dir / "StressLevelDataset.csv",
        help="Path to the stress dataset CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "student_stress_model.joblib",
        help="Path to save the trained model.",
    )
    args = parser.parse_args()
    metrics = train(args.data, args.output)
    print(f"Saved trained model to: {args.output.resolve()}")
    print(f"Numeric stress classes: {joblib.load(args.output)['classes']}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
