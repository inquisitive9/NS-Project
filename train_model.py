"""
PhishGuard - lightweight, deployable phishing-email classifier.

Trains a TF-IDF + Logistic Regression pipeline on the four FINAL_*.csv
datasets and saves a single artifact (models/phishguard.joblib) that the
Streamlit app loads for real-time inference.

This is the *deployment* model: it is intentionally CPU-only and dependency
-light (no SBERT / transformers) so it runs in seconds and hosts for free.
The full research pipeline (SBERT + PCA + 5-model ensemble) lives in
notebooks/EMAIL_CLASSIFIER_FINAL_PROJECT.ipynb.

Usage:
    python train_model.py
"""

import glob
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "phishguard.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    """Load and merge all FINAL_*.csv files into one clean frame."""
    frames = []
    for path in sorted(glob.glob(str(DATA_DIR / "*.csv"))):
        df = pd.read_csv(
            path, engine="python", on_bad_lines="skip", usecols=["body", "label"]
        )
        df["source"] = Path(path).stem
        frames.append(df)
        print(f"  loaded {Path(path).name:28s} {len(df):>7,} rows")

    df = pd.concat(frames, ignore_index=True)

    # Clean: drop nulls, coerce label to int, drop empty/near-empty bodies
    df = df.dropna(subset=["body", "label"])
    df["body"] = df["body"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[df["body"].str.split().str.len() >= 3]
    df = df.drop_duplicates(subset=["body"], keep="first").reset_index(drop=True)
    return df


def build_pipeline() -> Pipeline:
    """TF-IDF (word 1-2 grams + char 3-5 grams) + Logistic Regression.

    Word n-grams keep the model interpretable (the app surfaces the exact word
    tokens that drove each prediction), while char n-grams capture suspicious
    URL / obfuscation patterns that word tokens miss. The word vectorizer is the
    FIRST transformer in the union so its coefficients occupy the leading slice
    of ``clf.coef_`` — the app relies on that ordering for explanations.
    """
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=40_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=5,
                    max_features=40_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("feats", features),
            (
                "clf",
                LogisticRegression(
                    C=8.0,
                    max_iter=2000,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)

    print("Loading data...")
    df = load_data()
    print(f"\nTotal usable emails: {len(df):,}")
    print(df["label"].value_counts().rename({0: "legit", 1: "phishing"}))

    X_all = np.asarray(df["body"], dtype=object)
    y_all = np.asarray(df["label"], dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )
    print(f"\nTrain: {len(X_train):,}   Test: {len(X_test):,}")

    print("Training TF-IDF + Logistic Regression...")
    t0 = time.time()
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    print(f"  done in {time.time() - t0:.1f}s")

    # Evaluate
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    print("\n=== Test-set performance ===")
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print(f"  {k:10s}: {metrics[k]:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=["legit", "phishing"]))

    joblib.dump(pipe, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved model  -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
