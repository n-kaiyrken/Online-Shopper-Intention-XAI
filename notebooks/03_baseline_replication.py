"""Phase-1 baseline replication of Tanvir et al. (Heliyon 2023, Table 8).

Runs TWO variants in one go (per thesis Section 8 risk plan):
  Variant A: one-hot encoding of Month/VisitorType/Weekend (original recipe).
  Variant B: ordinal label encoding of the same columns (sensitivity check).

Recipe (Section 4.1) — applied identically to both variants except encoder:
  1. Fetch UCI dataset id=468 via ucimlrepo.
  2. Encode Month, VisitorType, Weekend; Revenue -> 0/1.
  3. 70/30 stratified train/test split, random_state=42.
  4. MinMaxScaler on numeric columns (so chi2 sees non-negatives).
  5. Chi-squared SelectKBest, k=20, fit on TRAIN ONLY.
  6. StandardScaler on chi2-selected features.
  7. SMOTE (k_neighbors=5) and RandomUnderSampler — TRAIN ONLY.
  8. Train SVM, RF, MLP, DT, XGB; report Acc/Prec/Rec/F1/MCC/auROC/auPR.

Outputs:
  results/tables/baseline_replication_onehot.csv
  results/tables/baseline_replication_labelenc.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from ucimlrepo import fetch_ucirepo
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from purchase_xai.utils.repro import set_global_seed  # noqa: E402

SEED = 42
RESULTS_DIR = PROJECT_ROOT / "results" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CAT_COLS = ["Month", "VisitorType", "Weekend"]


def evaluate(y_true, y_pred, y_prob) -> dict:
    return {
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "rec": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "auroc": roc_auc_score(y_true, y_prob),
        "aupr": average_precision_score(y_true, y_prob),
    }


def make_preprocessor(encoding: str, num_cols: list[str]) -> ColumnTransformer:
    """Variant A (encoding='onehot') vs Variant B (encoding='labelenc').

    Both keep MinMaxScaler on numeric columns so chi2 works.
    """
    if encoding == "onehot":
        cat_step = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif encoding == "labelenc":
        cat_step = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
    else:
        raise ValueError(f"unknown encoding: {encoding!r}")

    return ColumnTransformer(
        [
            ("num", MinMaxScaler(), num_cols),
            ("cat", cat_step, CAT_COLS),
        ]
    )


def run_one_variant(
    encoding: str, X: pd.DataFrame, y: pd.Series
) -> pd.DataFrame:
    print(f"\n========== VARIANT: {encoding} ==========")
    set_global_seed(SEED)
    num_cols = [c for c in X.columns if c not in CAT_COLS]

    pre = make_preprocessor(encoding, num_cols)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )

    X_tr_p = pre.fit_transform(X_tr)
    X_te_p = pre.transform(X_te)

    if encoding == "labelenc":
        # OrdinalEncoder may emit -1 for unknown categories; chi2 needs >= 0.
        # Clamp to 0 only for chi2 fitting (model still sees raw codes).
        X_tr_chi = np.clip(X_tr_p, 0, None)
    else:
        X_tr_chi = X_tr_p

    selector = SelectKBest(chi2, k=min(20, X_tr_p.shape[1])).fit(X_tr_chi, y_tr)
    X_tr_s = selector.transform(X_tr_p)
    X_te_s = selector.transform(X_te_p)
    print(
        f"  features after encoding: {X_tr_p.shape[1]}, "
        f"after chi2 SelectKBest: {X_tr_s.shape[1]}"
    )

    scaler = StandardScaler().fit(X_tr_s)
    X_tr_z = scaler.transform(X_tr_s)
    X_te_z = scaler.transform(X_te_s)

    resamplers = {
        "none": None,
        "smote": SMOTE(k_neighbors=5, random_state=SEED),
        "rus": RandomUnderSampler(random_state=SEED),
    }
    models = {
        "DT": DecisionTreeClassifier(random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "SVM": SVC(C=1.0, kernel="rbf", probability=True, random_state=SEED),
        "MLP": MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=SEED),
        "XGB": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
        ),
    }

    rows = []
    for r_name, sampler in resamplers.items():
        if sampler is None:
            X_train_use, y_train_use = X_tr_z, y_tr
        else:
            X_train_use, y_train_use = sampler.fit_resample(X_tr_z, y_tr)
        print(
            f"  resampler={r_name}: train shape -> {X_train_use.shape}, "
            f"class balance {pd.Series(y_train_use).value_counts().to_dict()}"
        )
        for m_name, model in models.items():
            m = model.__class__(**model.get_params())
            m.fit(X_train_use, y_train_use)
            prob = m.predict_proba(X_te_z)[:, 1]
            pred = (prob >= 0.5).astype(int)
            metrics = evaluate(y_te, pred, prob)
            rows.append({"sampler": r_name, "model": m_name, **metrics})
            print(
                f"    {m_name:>3s}  acc={metrics['acc']:.4f}  f1={metrics['f1']:.4f}  "
                f"mcc={metrics['mcc']:.4f}  auroc={metrics['auroc']:.4f}  "
                f"aupr={metrics['aupr']:.4f}"
            )

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / f"baseline_replication_{encoding}.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved -> {out_csv}")
    return df


def main() -> None:
    print("Fetching UCI dataset id=468 ...")
    ds = fetch_ucirepo(id=468)
    X = ds.data.features.copy()
    y = ds.data.targets.iloc[:, 0].astype(int)
    print(f"  loaded shape={X.shape}; class balance: {y.value_counts().to_dict()}")

    df_onehot = run_one_variant("onehot", X, y)
    df_label = run_one_variant("labelenc", X, y)

    # Combined comparison: XGB+SMOTE row in both variants vs Tanvir target.
    print("\n========== XGB+SMOTE comparison ==========")
    target = dict(acc=0.9065, f1=0.66, mcc=0.59, auroc=0.937, aupr=0.754)
    summary_rows = []
    for variant_name, df in [("A_onehot", df_onehot), ("B_labelenc", df_label)]:
        row = df[(df["sampler"] == "smote") & (df["model"] == "XGB")].iloc[0]
        for met, tgt in target.items():
            summary_rows.append({
                "variant": variant_name,
                "metric": met,
                "tanvir_target": tgt,
                "ours": round(float(row[met]), 4),
                "delta": round(float(row[met]) - tgt, 4),
                "abs_delta": round(abs(float(row[met]) - tgt), 4),
                "within_0.015": abs(float(row[met]) - tgt) <= 0.015,
            })
    summary = pd.DataFrame(summary_rows)
    out = RESULTS_DIR / "phase1_xgb_smote_summary.csv"
    summary.to_csv(out, index=False)
    print(f"\nSaved comparison -> {out}")
    pivot = summary.pivot(index="variant", columns="metric", values="ours")[
        ["acc", "f1", "mcc", "auroc", "aupr"]
    ]
    print("\nXGB+SMOTE absolute values per variant:")
    print(pivot.round(4))


if __name__ == "__main__":
    main()
