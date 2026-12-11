"""Train the InternShield scam detector on EMSCAD.

Run:  python -m app.ml.train
Downloads nothing: data/raw/emscad.csv must exist (see README).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from .features import IndicatorFeatures, StructuralFeatures, extract_flags
from .risk import POLICY_VERSION, risk_band

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "raw" / "emscad.csv"
DEFAULT_OUT = ROOT / "artifacts"


def build_text(df: pd.DataFrame) -> pd.Series:
    cols = ["title", "company_profile", "description", "requirements", "benefits"]
    parts = []
    for c in cols:
        s = df[c].fillna("").astype(str).str.strip()
        parts.append(c.replace("_", " ").upper() + ": " + s)
    return pd.concat(parts, axis=1).agg("\n\n".join, axis=1)


def make_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=60000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=60000,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            ("flags", IndicatorFeatures()),
            ("struct", StructuralFeatures()),
        ],
        transformer_weights={"word": 1.0, "char": 1.0, "flags": 1.0, "struct": 0.5},
    )
    return Pipeline(
        [
            ("features", features),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=2000,
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )


def pick_threshold(y_true, scores) -> tuple[float, dict]:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    best = int(np.argmax(f1[:-1]))
    t = float(thresholds[best])
    return t, {"precision": float(precision[best]), "recall": float(recall[best]), "f1": float(f1[best])}


def rule_only_flags(text: str) -> bool:
    hits = extract_flags(text)
    critical = sum(h["severity"] == "critical" for h in hits)
    strong = sum(h["severity"] == "strong" for h in hits)
    return critical > 0 or strong >= 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--eval-only", action="store_true", help="re-score the committed model")
    args = ap.parse_args()

    if not args.data.exists():
        raise SystemExit(
            f"Missing {args.data}. Download EMSCAD into data/raw/emscad.csv first."
        )

    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data)
    df = df[df["fraudulent"].isin([0, 1])].reset_index(drop=True)
    df["text"] = build_text(df)

    X = df["text"].to_numpy()
    y = df["fraudulent"].to_numpy()

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=2 / 3, stratify=y_tmp, random_state=42
    )

    if args.eval_only:
        artifact = joblib.load(args.out / "model.joblib")
        pipeline = artifact["pipeline"]
        threshold = float(artifact["threshold"])
        trained_at = artifact["trained_at"]
        model_version = artifact["model_version"]
        val_scores = pipeline.predict_proba(X_val)[:, 1]
        val_pred = (val_scores >= threshold).astype(int)
        val_at = {
            "precision": precision_score(y_val, val_pred, zero_division=0),
            "recall": recall_score(y_val, val_pred),
            "f1": f1_score(y_val, val_pred),
        }
        mode = "eval-only"
    else:
        pipeline = make_pipeline()
        pipeline.fit(X_tr, y_tr)
        val_scores = pipeline.predict_proba(X_val)[:, 1]
        threshold, val_at = pick_threshold(y_val, val_scores)
        trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        model_version = "emscad-lr-v1"
        mode = "trained"

    test_scores = pipeline.predict_proba(X_te)[:, 1]
    test_pred = (test_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, test_pred).ravel()

    # Bands as the product actually applies them.
    bands = []
    for text, score in zip(X_te, test_scores):
        band, _ = risk_band(float(score), extract_flags(text), threshold)
        bands.append(band)
    bands = np.asarray(bands)
    fraud = y_te == 1
    legit = y_te == 0

    rule_pred = np.asarray([rule_only_flags(t) for t in X_te])

    metrics = {
        "model_version": model_version,
        "trained_at": trained_at,
        "evaluation_mode": mode,
        "dataset": {
            "name": "EMSCAD (Employment Scam Aegean Dataset)",
            "rows": int(len(df)),
            "fraudulent": int(y.sum()),
            "legitimate": int((y == 0).sum()),
            "fraud_rate": round(float(y.mean()), 4),
            "period": "2012-2014",
            "split": {"train": len(y_tr), "validation": len(y_val), "holdout": len(y_te)},
        },
        "threshold": round(threshold, 4),
        "validation_at_threshold": {k: round(float(v), 4) for k, v in val_at.items()},
        "holdout": {
            "roc_auc": round(float(roc_auc_score(y_te, test_scores)), 4),
            "pr_auc": round(float(average_precision_score(y_te, test_scores)), 4),
            "precision": round(float(precision_score(y_te, test_pred)), 4),
            "recall": round(float(recall_score(y_te, test_pred)), 4),
            "f1": round(float(f1_score(y_te, test_pred)), 4),
            "brier": round(float(brier_score_loss(y_te, test_scores)), 4),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "bands_on_holdout": {
            "fraud_high": round(float((bands[fraud] == "high").mean()), 4),
            "fraud_medium_or_high": round(float((bands[fraud] != "low").mean()), 4),
            "legit_high": round(float((bands[legit] == "high").mean()), 4),
            "legit_medium_or_high": round(float((bands[legit] != "low").mean()), 4),
        },
        "rules_only_on_holdout": {
            "precision": round(float(precision_score(y_te, rule_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te, rule_pred)), 4),
            "false_positive_rate": round(float(rule_pred[legit].mean()), 4),
        },
    }

    if not args.eval_only:
        joblib.dump(
            {
                "pipeline": pipeline,
                "threshold": threshold,
                "model_version": model_version,
                "trained_at": trained_at,
                "policy_version": POLICY_VERSION,
            },
            args.out / "model.joblib",
            compress=3,
        )
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
