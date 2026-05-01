"""Leakage-free stratified K-fold evaluation (thesis Section 5.E + 6.1).

The cardinal sin to avoid (Section 6.1):

    BAD:  X_res, y_res = SMOTE().fit_resample(X, y)
          train_test_split(X_res, y_res)            # synthetic minority leaks

The pattern this module enforces:

    GOOD: skf = StratifiedKFold(...)
          for tr, va in skf.split(X, y):
              pipe = imblearn.Pipeline([
                  ("scale", StandardScaler()),
                  ("samp",  resampler_factory()),     # fits on TRAIN only
                  ("clf",   classifier_factory()),
              ])
              pipe.fit(X.iloc[tr], y.iloc[tr])
              prob = pipe.predict_proba(X.iloc[va])[:, 1]

``imblearn.pipeline.Pipeline`` skips resamplers at predict-time and applies
them only inside ``fit``, which is exactly what we want.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .evaluation import fold_metrics
from .models import make_model
from .resampling import make_resampler

DEFAULT_SEED = 42
DEFAULT_K = 10


@dataclass
class FoldResult:
    fold: int
    resampler: str
    model: str
    metrics: dict[str, float]
    train_seconds: float


def _build_pipeline(resampler_name: str, model_name: str) -> ImbPipeline:
    steps = [("scale", StandardScaler())]
    sampler = make_resampler(resampler_name)
    if sampler is not None:
        steps.append(("samp", sampler))
    steps.append(("clf", make_model(model_name)))
    return ImbPipeline(steps)


def cv_run_cell(
    X: pd.DataFrame,
    y: pd.Series,
    resampler_name: str,
    model_name: str,
    k: int = DEFAULT_K,
    seed: int = DEFAULT_SEED,
    log_fn: Callable[[str], None] | None = None,
) -> list[FoldResult]:
    """Evaluate one (resampler, model) cell across ``k`` stratified folds.

    Returns a list of FoldResult — one per fold — so downstream Wilcoxon /
    McNemar tests can operate on per-fold paired arrays.
    """
    log = log_fn or (lambda msg: None)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    results: list[FoldResult] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]

        pipe = _build_pipeline(resampler_name, model_name)
        t0 = time.perf_counter()
        try:
            pipe.fit(X_tr, y_tr)
        except ValueError as e:
            # Some resamplers (SVMSMOTE, ADASYN) fail when k_neighbors > minority
            # in this fold or when the SVM step finds no support vectors. Log
            # and emit a sentinel result with NaNs so the fold is visible
            # downstream rather than silently dropped.
            log(f"    fold={fold_idx} {resampler_name}+{model_name} "
                f"FAILED at fit: {type(e).__name__}: {e}")
            train_s = time.perf_counter() - t0
            metrics = {k: float("nan") for k in [
                "acc", "bal_acc", "prec", "rec", "f1", "mcc",
                "kappa", "g_mean", "auroc", "aupr",
            ]}
            results.append(FoldResult(
                fold=fold_idx, resampler=resampler_name, model=model_name,
                metrics=metrics, train_seconds=train_s,
            ))
            continue
        train_s = time.perf_counter() - t0

        prob = pipe.predict_proba(X_va)[:, 1]
        pred = (prob >= 0.5).astype(int)
        m = fold_metrics(y_va, pred, prob)
        results.append(FoldResult(
            fold=fold_idx, resampler=resampler_name, model=model_name,
            metrics=m, train_seconds=train_s,
        ))
        log(
            f"    fold={fold_idx}  {resampler_name:>11s} + {model_name:>4s}  "
            f"auPR={m['aupr']:.4f}  auROC={m['auroc']:.4f}  "
            f"MCC={m['mcc']:.4f}  fit={train_s:.1f}s"
        )

    return results


def results_to_dataframe(results: list[FoldResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "fold": r.fold,
            "resampler": r.resampler,
            "model": r.model,
            "train_seconds": r.train_seconds,
            **r.metrics,
        })
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- std per (resampler, model) cell across folds, ignoring NaNs."""
    metric_cols = [
        c for c in df.columns
        if c not in {"fold", "resampler", "model", "train_seconds"}
    ]
    grp = df.groupby(["resampler", "model"], sort=False)
    agg = grp[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{stat}" for m, stat in agg.columns]
    agg["n_folds_ok"] = grp["aupr"].apply(lambda s: s.notna().sum())
    agg["mean_train_seconds"] = grp["train_seconds"].mean()
    return agg.reset_index()
