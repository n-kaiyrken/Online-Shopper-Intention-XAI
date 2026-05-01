"""UCI Online Shoppers Purchasing Intention loader and preprocessor.

The loader stays *split-agnostic* on purpose: returns the full preprocessed
feature matrix and target. Train/validation splits are the responsibility of
the CV utility (see ``purchase_xai.cv``) so that resampling, scaling and any
feature selection can be done strictly inside each fold (Section 6.1 of the
roadmap — leakage-free protocol).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

CAT_COLS = ["Month", "VisitorType", "Weekend"]


def load_dataset(encoding: str = "labelenc") -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` for UCI dataset id=468.

    Parameters
    ----------
    encoding: ``"labelenc"`` (default, Variant B) or ``"onehot"`` (Variant A).
        Variant B is the operational baseline for Phase 2 — see journal
        Entry 2 for the rationale.
    """
    try:
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=468)
        X = ds.data.features.copy()
        y = ds.data.targets.iloc[:, 0].astype(int).copy()
    except Exception:
        # Offline fallback: read cached CSVs from data/raw/ if UCI is unreachable.
        raw_dir = Path(__file__).resolve().parents[2] / "data" / "raw"
        X = pd.read_csv(raw_dir / "online_shoppers_features.csv")
        y = pd.read_csv(raw_dir / "online_shoppers_target.csv")["Revenue"].astype(int)

    if encoding == "labelenc":
        enc = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
        X[CAT_COLS] = enc.fit_transform(X[CAT_COLS])
        X = X.astype(float)
    elif encoding == "onehot":
        enc = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False
        )
        encoded = enc.fit_transform(X[CAT_COLS])
        encoded_df = pd.DataFrame(
            encoded, index=X.index,
            columns=enc.get_feature_names_out(CAT_COLS),
        )
        X = pd.concat([X.drop(columns=CAT_COLS), encoded_df], axis=1)
        X = X.astype(float)
    else:
        raise ValueError(f"unknown encoding: {encoding!r}")

    y.index = X.index
    return X, y
