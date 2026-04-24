from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "train.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "fake_news_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
ALLOWED_LABELS = {"FAKE", "REAL"}


def load_training_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(data_path)

    required_columns = {"text", "label"}
    if not required_columns.issubset(df.columns):
        missing = required_columns.difference(df.columns)
        raise ValueError(f"Training data is missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.upper().str.strip()
    df = df[df["text"] != ""]

    invalid_labels = sorted(set(df["label"]).difference(ALLOWED_LABELS))
    if invalid_labels:
        raise ValueError(f"Unsupported labels found: {invalid_labels}")

    if df["label"].nunique() < 2:
        raise ValueError("Training data must contain at least two distinct labels.")

    return df


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_text,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=8000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def train_and_save_model(data_path: Path = DATA_PATH) -> dict:
    df = load_training_data(data_path)
    pipeline = build_pipeline()

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    pipeline.fit(X_train, y_train)

    train_accuracy = accuracy_score(y_train, pipeline.predict(X_train))
    test_accuracy = accuracy_score(y_test, pipeline.predict(X_test))

    metadata = {
        "labels": sorted(ALLOWED_LABELS),
        "training_rows": int(len(df)),
        "train_accuracy": round(float(train_accuracy), 4),
        "test_accuracy": round(float(test_accuracy), 4),
        "model_type": "tfidf_logistic_regression",
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_model_bundle(model_path: Path = MODEL_PATH) -> dict:
    if not model_path.exists():
        train_and_save_model()
    return joblib.load(model_path)


def load_model() -> Pipeline:
    bundle = load_model_bundle()
    return bundle["pipeline"]


def load_metadata() -> dict:
    bundle = load_model_bundle()
    return bundle.get("metadata", {})
