"""H2 — Phase 2.B.

Hypothesis (roadmap §1.3): CatBoost or LightGBM (with the same resampler)
will outperform XGBoost on auROC/auPR with statistical significance per
McNemar.  Optuna hyper-parameter search comes in a later phase (2.C); this
script runs the boosting trio at sensible-but-untuned defaults across the
full 8-resampler grid in 10-fold CV — so we know whether tuning is even
necessary to beat XGBoost.

Single-pass design: for each (resampler, fold) we fit XGB, LGBM, CAT on the
same training rows and score on the same held-out rows. This (a) yields
perfectly paired per-fold metric arrays for Wilcoxon, and (b) gives
concatenated held-out predictions for McNemar — without ever refitting.

Outputs:
  results/tables/h2_per_fold.csv
  results/tables/h2_summary.csv
  results/tables/h2_mcnemar_vs_xgb.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.contingency_tables import mcnemar

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from purchase_xai.cv import aggregate, results_to_dataframe, FoldResult  # noqa: E402
from purchase_xai.data import load_dataset  # noqa: E402
from purchase_xai.evaluation import fold_metrics  # noqa: E402
from purchase_xai.models import BOOSTING, make_model  # noqa: E402
from purchase_xai.resampling import RESAMPLERS, make_resampler  # noqa: E402
from purchase_xai.utils.repro import set_global_seed  # noqa: E402

CLASSIFIERS = list(BOOSTING)         # ("XGB", "LGBM", "CAT")
RESAMPLERS_TO_RUN = list(RESAMPLERS)  # all 8
RESULTS_DIR = PROJECT_ROOT / "results" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
K = 10
SEED = 42


def main() -> None:
    set_global_seed(SEED)
    print("Loading UCI dataset (Variant B: label encoding) ...")
    X, y = load_dataset(encoding="labelenc")
    print(f"  X.shape={X.shape}, y balance: {y.value_counts().to_dict()}\n")
    print(f"Classifiers: {CLASSIFIERS}")
    print(f"Resamplers : {RESAMPLERS_TO_RUN}\n")

    fold_results: list[FoldResult] = []
    # predictions[(resampler, model)] = list of arrays per fold (concatenable)
    predictions: dict[tuple[str, str], list[np.ndarray]] = {}
    truths: dict[str, list[np.ndarray]] = {}  # truths per resampler (independent of model)

    for r_name in RESAMPLERS_TO_RUN:
        print(f"\n========== resampler={r_name} ==========")
        skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
        truths[r_name] = []
        for clf_name in CLASSIFIERS:
            predictions[(r_name, clf_name)] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
            X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
            X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]
            truths[r_name].append(y_va.values)

            for clf_name in CLASSIFIERS:
                steps = [("scale", StandardScaler())]
                samp = make_resampler(r_name)
                if samp is not None:
                    steps.append(("samp", samp))
                steps.append(("clf", make_model(clf_name)))
                pipe = ImbPipeline(steps)

                t0 = time.perf_counter()
                try:
                    pipe.fit(X_tr, y_tr)
                except ValueError as e:
                    train_s = time.perf_counter() - t0
                    print(f"    fold={fold_idx} {clf_name}+{r_name} FAILED: {e}")
                    fold_results.append(FoldResult(
                        fold=fold_idx, resampler=r_name, model=clf_name,
                        metrics={k: float("nan") for k in [
                            "acc", "bal_acc", "prec", "rec", "f1", "mcc",
                            "kappa", "g_mean", "auroc", "aupr",
                        ]},
                        train_seconds=train_s,
                    ))
                    predictions[(r_name, clf_name)].append(
                        np.full(len(y_va), -1, dtype=int)
                    )
                    continue
                train_s = time.perf_counter() - t0

                prob = pipe.predict_proba(X_va)[:, 1]
                pred = (prob >= 0.5).astype(int)
                m = fold_metrics(y_va, pred, prob)
                fold_results.append(FoldResult(
                    fold=fold_idx, resampler=r_name, model=clf_name,
                    metrics=m, train_seconds=train_s,
                ))
                predictions[(r_name, clf_name)].append(pred)
                print(f"    fold={fold_idx}  {clf_name:>4s}  "
                      f"auPR={m['aupr']:.4f}  auROC={m['auroc']:.4f}  "
                      f"MCC={m['mcc']:.4f}  fit={train_s:.1f}s")

    # --- summarise -----------------------------------------------------------
    df = results_to_dataframe(fold_results)
    df.to_csv(RESULTS_DIR / "h2_per_fold.csv", index=False)
    print(f"\nSaved per-fold -> {RESULTS_DIR / 'h2_per_fold.csv'}")

    summary = aggregate(df)
    summary.to_csv(RESULTS_DIR / "h2_summary.csv", index=False)
    print(f"Saved summary -> {RESULTS_DIR / 'h2_summary.csv'}\n")

    print("--- Mean auPR pivot (model x resampler) ---")
    pivot = summary.pivot(index="model", columns="resampler", values="aupr_mean")[
        RESAMPLERS_TO_RUN
    ]
    print(pivot.round(4))
    print()

    print("--- Best (model, resampler) per metric ---")
    for met in ["aupr_mean", "auroc_mean", "mcc_mean", "f1_mean"]:
        idx = summary[met].idxmax()
        row = summary.loc[idx]
        print(f"  {met:>12s}: {row['model']:>4s} + {row['resampler']:>11s} "
              f"= {row[met]:.4f}")
    print()

    # --- McNemar (no refits — reuse the predictions we just collected) -------
    mcnemar_rows = []
    for r in RESAMPLERS_TO_RUN:
        y_true_all = np.concatenate(truths[r])
        pred_xgb_all = np.concatenate(predictions[(r, "XGB")])
        for opp in ("LGBM", "CAT"):
            pred_op_all = np.concatenate(predictions[(r, opp)])
            valid = (pred_xgb_all >= 0) & (pred_op_all >= 0)
            yt = y_true_all[valid]; px = pred_xgb_all[valid]; po = pred_op_all[valid]
            both_correct = int(((px == yt) & (po == yt)).sum())
            both_wrong = int(((px != yt) & (po != yt)).sum())
            xgb_only = int(((px == yt) & (po != yt)).sum())
            op_only = int(((px != yt) & (po == yt)).sum())
            table = np.array([[both_correct, op_only], [xgb_only, both_wrong]])
            try:
                res = mcnemar(table, exact=True)
                stat = float(res.statistic)
                p = float(res.pvalue)
            except Exception:
                stat, p = float("nan"), float("nan")
            mcnemar_rows.append({
                "resampler": r,
                "opponent": opp,
                "vs_baseline": "XGB",
                "both_correct": both_correct,
                "both_wrong": both_wrong,
                "xgb_only_right": xgb_only,
                "opp_only_right": op_only,
                "mcnemar_stat": stat,
                "p_value": round(p, 4) if pd.notna(p) else float("nan"),
                "sig_alpha_0.05": bool(p < 0.05) if pd.notna(p) else False,
                "opp_better": op_only > xgb_only,
            })

    mdf = pd.DataFrame(mcnemar_rows)
    mdf.to_csv(RESULTS_DIR / "h2_mcnemar_vs_xgb.csv", index=False)
    print(f"Saved McNemar -> {RESULTS_DIR / 'h2_mcnemar_vs_xgb.csv'}")

    print("\n--- McNemar verdict (opponent vs XGB, sig + opp beats) ---")
    sig = mdf[mdf["sig_alpha_0.05"] & mdf["opp_better"]]
    if sig.empty:
        print("  No (resampler x opponent) cell beats XGB at p<0.05.")
    else:
        cols = ["resampler", "opponent", "xgb_only_right", "opp_only_right",
                "mcnemar_stat", "p_value"]
        print(sig[cols].to_string(index=False))


if __name__ == "__main__":
    main()
