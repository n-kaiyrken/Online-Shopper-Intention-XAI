"""H1 — Phase 2.A.

Hypothesis (roadmap §1.3): at least one of {Borderline-SMOTE-2, SVMSMOTE,
SMOTE-ENN, CTGAN-ENN} statistically significantly improves auPR and MCC over
plain SMOTE on the same XGBoost backbone (Wilcoxon signed-rank, paired by
fold, alpha=0.05).

Protocol: leakage-free 10-fold StratifiedKFold (§5.E + §6.1) on the Variant-B
preprocessed dataset (label encoding). XGBoost is held fixed at the same
defaults as the Phase-1 baseline. CTGAN-ENN is deferred until ctgan is
installed (a TODO note is emitted).

Outputs:
  results/tables/h1_per_fold.csv        — one row per (fold, resampler)
  results/tables/h1_summary.csv         — mean/std per resampler
  results/tables/h1_wilcoxon_vs_smote.csv — Wilcoxon p-values per metric
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from purchase_xai.cv import (  # noqa: E402
    aggregate,
    cv_run_cell,
    results_to_dataframe,
)
from purchase_xai.data import load_dataset  # noqa: E402
from purchase_xai.resampling import RESAMPLERS  # noqa: E402
from purchase_xai.utils.repro import set_global_seed  # noqa: E402

CLASSIFIER = "XGB"
RESAMPLERS_TO_RUN = list(RESAMPLERS.keys())
RESULTS_DIR = PROJECT_ROOT / "results" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    set_global_seed(42)
    print("Loading UCI dataset (Variant B: label encoding) ...")
    X, y = load_dataset(encoding="labelenc")
    print(f"  X.shape={X.shape}, y balance: {y.value_counts().to_dict()}")
    print(f"  feature columns: {list(X.columns)}")
    print(f"\nResamplers to evaluate: {RESAMPLERS_TO_RUN}")
    print(f"Classifier: {CLASSIFIER}\n")

    all_fold_results = []
    for r_name in RESAMPLERS_TO_RUN:
        print(f"--- resampler={r_name} ---")
        fold_results = cv_run_cell(
            X, y,
            resampler_name=r_name,
            model_name=CLASSIFIER,
            k=10,
            seed=42,
            log_fn=print,
        )
        all_fold_results.extend(fold_results)

    df = results_to_dataframe(all_fold_results)
    per_fold_csv = RESULTS_DIR / "h1_per_fold.csv"
    df.to_csv(per_fold_csv, index=False)
    print(f"\nSaved per-fold -> {per_fold_csv}")

    summary = aggregate(df)
    summary_csv = RESULTS_DIR / "h1_summary.csv"
    summary.to_csv(summary_csv, index=False)
    print(f"Saved summary -> {summary_csv}\n")

    # Wilcoxon paired test: each non-SMOTE resampler vs SMOTE on the same folds.
    # H1 cares about auPR and MCC; we also report auROC and F1 for context.
    pivot_aupr = df.pivot(index="fold", columns="resampler", values="aupr")
    pivot_mcc  = df.pivot(index="fold", columns="resampler", values="mcc")
    pivot_auroc = df.pivot(index="fold", columns="resampler", values="auroc")
    pivot_f1   = df.pivot(index="fold", columns="resampler", values="f1")

    wilcoxon_rows = []
    for r in RESAMPLERS_TO_RUN:
        if r == "smote":
            continue
        for met_name, pivot in [
            ("aupr", pivot_aupr),
            ("mcc",  pivot_mcc),
            ("auroc", pivot_auroc),
            ("f1",   pivot_f1),
        ]:
            paired = pd.DataFrame({"smote": pivot["smote"], "other": pivot[r]}).dropna()
            if len(paired) < 5:
                stat, p = float("nan"), float("nan")
            else:
                stat, p = wilcoxon(paired["other"], paired["smote"])
            mean_other = paired["other"].mean()
            mean_smote = paired["smote"].mean()
            wilcoxon_rows.append({
                "resampler": r,
                "metric": met_name,
                "mean_other": round(float(mean_other), 4),
                "mean_smote": round(float(mean_smote), 4),
                "delta_vs_smote": round(float(mean_other - mean_smote), 4),
                "wilcoxon_stat": round(float(stat), 3) if pd.notna(stat) else float("nan"),
                "p_value": round(float(p), 4) if pd.notna(p) else float("nan"),
                "n_pairs": len(paired),
                "sig_alpha_0.05": (p < 0.05) if pd.notna(p) else False,
                "improves_smote": (mean_other > mean_smote) if pd.notna(mean_other) else False,
            })
    wdf = pd.DataFrame(wilcoxon_rows)
    wcsv = RESULTS_DIR / "h1_wilcoxon_vs_smote.csv"
    wdf.to_csv(wcsv, index=False)
    print(f"Saved Wilcoxon -> {wcsv}\n")

    print("--- Mean auPR per resampler (across 10 folds) ---")
    print(pivot_aupr.mean().round(4).sort_values(ascending=False))
    print()
    print("--- H1 verdict (sig + improves over SMOTE on auPR or MCC) ---")
    sig = wdf[
        (wdf["metric"].isin(["aupr", "mcc"]))
        & (wdf["sig_alpha_0.05"])
        & (wdf["improves_smote"])
    ]
    if sig.empty:
        print("  No resampler statistically significantly beats SMOTE on auPR or MCC.")
        print("  H1 NOT supported on this run.")
    else:
        print(sig[["resampler", "metric", "mean_other", "mean_smote",
                   "delta_vs_smote", "p_value"]].to_string(index=False))
        print("  H1 SUPPORTED.")


if __name__ == "__main__":
    main()
