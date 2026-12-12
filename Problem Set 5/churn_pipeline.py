"""Churn model pipeline (ECON 5200 PS5)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.base import clone, BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss, log_loss)

CUSTOMER_VALUE = 500

NUM_FEATURES = ["tenure", "usage", "complaints", "monthly_fee"]
CAT_FEATURES = ["segment"]

def build_pipeline(model: BaseEstimator | None = None) -> Pipeline:
    """Return a pipeline with preprocessing fitted inside CV folds."""

    if model is None:
        model = LogisticRegression(C=100, max_iter=1000)

    prep = ColumnTransformer([
        ("num", make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler()), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES)])

    return Pipeline([("prep", prep), ("model", model)])

def calibration_error(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    """Return the weighted absolute calibration error."""

    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)

    error = 0.0

    for b in range(n_bins):
        mask = bins == b

        if mask.any():
            error += mask.mean() * abs(y[mask].mean() - prob[mask].mean())

    return float(error)

def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series | np.ndarray) -> dict[str, float]:
    """Return held-out classification and calibration metrics."""

    y = np.asarray(y)
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
        "average_precision": average_precision_score(y, prob),
        "brier_score": brier_score_loss(y, prob),
        "log_loss": log_loss(y, prob),
        "calibration_error": calibration_error(y, prob)}

def targeting_value(model: Pipeline, X: pd.DataFrame, y: pd.Series | np.ndarray, cost: float, depth: float, save_rate: float) -> float:
    """Return planned net revenue under the assumed save rate."""

    assert 0 < depth <= 1, "Invalid targeting depth"
    assert 0 <= save_rate <= 1, "Invalid save rate"
    assert cost >= 0, "Cost must be nonnegative"
    assert len(X) == len(y), "X and y must have equal lengths"

    prob = model.predict_proba(X)[:, 1]
    y = np.asarray(y)

    order = np.argsort(-prob, kind="stable")
    k = round(depth * len(y))

    gain = CUSTOMER_VALUE * save_rate * y[order[:k]].sum()

    return float(gain - cost * k)


def check_prep_fitted_on(model: Pipeline, X_train: pd.DataFrame) -> None:
    """Assert that fitted preprocessing matches training-only preprocessing."""

    fresh_prep = clone(model[:-1]).fit(X_train)

    expected = fresh_prep.transform(X_train)
    actual = model[:-1].transform(X_train)

    assert expected.shape == actual.shape, ("Preprocessing learned from rows outside X_train")

    assert np.allclose(expected, actual), ("Preprocessing learned from rows outside X_train")

if __name__ == "__main__":
    r = np.random.default_rng(42)
    n = 1000

    X = pd.DataFrame({
        "tenure": r.integers(1, 61, n),
        "usage": r.poisson(10, n),
        "complaints": r.poisson(0.8, n),
        "monthly_fee": r.uniform(20, 100, n),
        "segment": r.choice(["regular", "high_risk", "responsive"], size=n)})

    p = 1 / (1 + np.exp(-(-2 + 0.6 * X["complaints"] + 0.025 * X["monthly_fee"] - 0.08 * X["usage"])))

    y = pd.Series(r.binomial(1, p))

    X.loc[r.random(n) < 0.12, "monthly_fee"] = np.nan

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

    # Make leakage detectable
    Xte = Xte.copy()
    Xte["monthly_fee"] += 100

    X_all = pd.concat([Xtr, Xte])
    y_all = pd.concat([ytr, yte])

    # Clean pipeline
    clean = build_pipeline().fit(Xtr, ytr)
    check_prep_fitted_on(clean, Xtr)
    print("Clean pipeline: PASS")

    # Leakage 1: all preprocessing sees the test rows
    leak_all = build_pipeline().fit(X_all, y_all)

    # Leakage 2: only the scaler sees the test rows
    leak_scale = build_pipeline().fit(Xtr, ytr)

    num_pipe = leak_scale.named_steps["prep"].named_transformers_["num"]
    imputer = num_pipe.named_steps["simpleimputer"]
    scaler = num_pipe.named_steps["standardscaler"]

    scaler.fit(imputer.transform(X_all[NUM_FEATURES]))

    for name, model in [("Full preprocessing leak", leak_all), ("Scaler-only leak", leak_scale)]:
        detected = False

        try:
            check_prep_fitted_on(model, Xtr)
        except AssertionError:
            detected = True
            print(f"{name}: DETECTED")

        assert detected, f"{name} was not detected"

    print("\nHeld-out metrics:")
    print(evaluate(clean, Xte, yte))

    print("\nPlanned targeting value:")
    print(targeting_value(clean, Xte, yte, cost=20, depth=0.1, save_rate=0.25))
