"""Classifier zoo per thesis Section 5.B.

Each entry returns a fresh estimator so the same factory works across CV folds
and Optuna trials.  Hyper-parameters are at sensible-but-untuned defaults; the
Optuna step in Section 5.C will retune the boosting trio.

Modern deep tabular models (TabNet, FT-Transformer, TabPFN-v2) are added in
Phase-2.B once torch and the relevant packages are installed.
"""
from __future__ import annotations

from typing import Callable

import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SEED = 42

ClassifierFactory = Callable[[], object]

CLASSIFIERS: dict[str, ClassifierFactory] = {
    "DT":  lambda: DecisionTreeClassifier(random_state=SEED),
    "RF":  lambda: RandomForestClassifier(
        n_estimators=300, random_state=SEED, n_jobs=-1
    ),
    "SVM": lambda: SVC(C=1.0, kernel="rbf", probability=True, random_state=SEED),
    "MLP": lambda: MLPClassifier(
        hidden_layer_sizes=(64,), max_iter=500, random_state=SEED
    ),
    "XGB": lambda: XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        eval_metric="logloss", random_state=SEED, n_jobs=-1,
    ),
    "LGBM": lambda: lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=63,
        random_state=SEED, n_jobs=-1, verbose=-1,
    ),
    "CAT": lambda: CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05,
        random_seed=SEED, verbose=0, allow_writing_files=False,
    ),
}

# Subset that matters for the H1/H2 boosting story.
BOOSTING = ("XGB", "LGBM", "CAT")


def make_model(name: str):
    if name not in CLASSIFIERS:
        raise KeyError(f"unknown classifier {name!r}; known: {list(CLASSIFIERS)}")
    return CLASSIFIERS[name]()
