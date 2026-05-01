"""H3 — Phase 2.D.

Hypothesis (roadmap §1.3): Global feature importance from TreeSHAP on the
winning model (a) differs substantially from the chi^2 ranking and
(b) is stable across CV folds (Spearman rho > 0.85), providing a
reproducible, model-faithful interpretation that Tanvir et al. could not.

Best model from H2 = CatBoost + ADASYN (mean auPR = 0.7422).

Outputs:
  results/figures/shap_beeswarm_global.png
  results/figures/shap_dependence_<top_feature>.png  (top-3)
  results/figures/feature_importance_compare.png
  results/tables/shap_feature_importance_per_fold.csv
  results/tables/shap_stability_spearman.csv
  results/tables/feature_importance_comparison.csv
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import spearmanr
from sklearn.feature_selection import chi2
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from purchase_xai.data import load_dataset  # noqa: E402
from purchase_xai.models import make_model  # noqa: E402
from purchase_xai.resampling import make_resampler  # noqa: E402
from purchase_xai.utils.repro import set_global_seed  # noqa: E402

BEST_MODEL = "CAT"
BEST_RESAMPLER = "adasyn"
K = 10
SEED = 42

FIGS_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore", category=FutureWarning)


def main() -> None:
    set_global_seed(SEED)
    print("Loading UCI dataset (Variant B: label encoding) ...")
    X, y = load_dataset(encoding="labelenc")
    feat_names = list(X.columns)
    print(f"  X.shape={X.shape}, features: {feat_names}")

    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
    per_fold_imp: list[pd.Series] = []
    all_shap_vals: list[np.ndarray] = []
    all_X_val: list[pd.DataFrame] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]

        # Build the same leakage-free pipeline used in H2.
        pipe = ImbPipeline([
            ("scale", StandardScaler()),
            ("samp", make_resampler(BEST_RESAMPLER)),
            ("clf", make_model(BEST_MODEL)),
        ])
        pipe.fit(X_tr, y_tr)

        # SHAP needs the post-StandardScaler matrix (because that's what the
        # CatBoost classifier was trained on). The resampler is identity at
        # predict time.
        scaler = pipe.named_steps["scale"]
        clf = pipe.named_steps["clf"]
        X_va_scaled = pd.DataFrame(
            scaler.transform(X_va), columns=feat_names, index=X_va.index
        )

        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_va_scaled)
        # CatBoost binary => returns a single (n, p) array with sign-encoded
        # contributions toward the positive class.
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

        mean_abs_imp = np.abs(shap_vals).mean(axis=0)
        s = pd.Series(mean_abs_imp, index=feat_names, name=f"fold{fold_idx}")
        per_fold_imp.append(s)
        all_shap_vals.append(shap_vals)
        all_X_val.append(X_va_scaled)
        print(
            f"  fold={fold_idx}  auPR-fitted CAT+ADASYN done; "
            f"top3 |SHAP|: "
            f"{', '.join(s.sort_values(ascending=False).head(3).index)}"
        )

    # --- per-fold importance table ------------------------------------------
    imp_df = pd.concat(per_fold_imp, axis=1)
    imp_df["mean_abs_shap"] = imp_df.mean(axis=1)
    imp_df = imp_df.sort_values("mean_abs_shap", ascending=False)
    imp_df.to_csv(TABLES_DIR / "shap_feature_importance_per_fold.csv")
    print(f"\nSaved per-fold |SHAP| -> "
          f"{TABLES_DIR / 'shap_feature_importance_per_fold.csv'}")

    # --- stability: pairwise Spearman rho between fold rankings -------------
    rho_rows = []
    for i in range(K):
        for j in range(i + 1, K):
            rho, _ = spearmanr(
                per_fold_imp[i].rank(ascending=False),
                per_fold_imp[j].rank(ascending=False),
            )
            rho_rows.append({"fold_i": i, "fold_j": j, "spearman_rho": float(rho)})
    rho_df = pd.DataFrame(rho_rows)
    rho_df.to_csv(TABLES_DIR / "shap_stability_spearman.csv", index=False)
    mean_rho = rho_df["spearman_rho"].mean()
    min_rho = rho_df["spearman_rho"].min()
    print(f"Saved Spearman -> {TABLES_DIR / 'shap_stability_spearman.csv'}")
    print(f"  Stability across folds: mean rho = {mean_rho:.3f}, "
          f"min rho = {min_rho:.3f}, target H3 (b): rho > 0.85.")
    h3b_supported = mean_rho > 0.85
    print(f"  H3(b) {'SUPPORTED' if h3b_supported else 'NOT SUPPORTED'}")

    # --- combined SHAP for global plots -------------------------------------
    all_shap_concat = np.concatenate(all_shap_vals, axis=0)
    all_X_concat = pd.concat(all_X_val, axis=0).reset_index(drop=True)

    plt.figure()
    shap.summary_plot(
        all_shap_concat, all_X_concat, feature_names=feat_names,
        max_display=15, show=False,
    )
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "shap_beeswarm_global.png", dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved beeswarm -> {FIGS_DIR / 'shap_beeswarm_global.png'}")

    top3 = imp_df.head(3).index.tolist()
    for feat in top3:
        plt.figure()
        shap.dependence_plot(
            feat, all_shap_concat, all_X_concat,
            feature_names=feat_names, show=False,
        )
        plt.tight_layout()
        safe = feat.replace("/", "_").replace(" ", "_")
        plt.savefig(FIGS_DIR / f"shap_dependence_{safe}.png",
                    dpi=160, bbox_inches="tight")
        plt.close()
        print(f"  dependence plot saved for {feat}")

    # --- compare chi^2 vs gain vs permutation vs |SHAP| (Section 5.D Tab 4) -
    # Use a single train/val split (70/30) for chi^2 / gain / permutation that
    # are not naturally per-fold; SHAP is the mean over folds. This mirrors
    # the comparison Table the roadmap calls for in Section 5.D.
    print("\nComputing chi^2 / gain / permutation importances on the global "
          "70/30 split for the comparison table ...")
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )

    # chi^2: needs non-negative values, so MinMax-scale.
    mm = MinMaxScaler().fit(X_tr)
    X_tr_mm = mm.transform(X_tr)
    chi2_scores, _ = chi2(X_tr_mm, y_tr)

    pipe_full = ImbPipeline([
        ("scale", StandardScaler()),
        ("samp", make_resampler(BEST_RESAMPLER)),
        ("clf", make_model(BEST_MODEL)),
    ]).fit(X_tr, y_tr)
    clf_full = pipe_full.named_steps["clf"]
    gain_imp = clf_full.feature_importances_  # CatBoost returns gain by default

    perm = permutation_importance(
        pipe_full, X_te, y_te, n_repeats=10, random_state=SEED, scoring="average_precision"
    )

    cmp_df = pd.DataFrame({
        "feature": feat_names,
        "chi2": chi2_scores,
        "gain": gain_imp,
        "permutation": perm.importances_mean,
        "mean_abs_shap": imp_df["mean_abs_shap"].reindex(feat_names).values,
    })
    for col in ["chi2", "gain", "permutation", "mean_abs_shap"]:
        cmp_df[f"rank_{col}"] = cmp_df[col].rank(ascending=False).astype(int)
    cmp_df = cmp_df.sort_values("rank_mean_abs_shap")
    cmp_df.to_csv(TABLES_DIR / "feature_importance_comparison.csv", index=False)
    print(f"Saved comparison -> "
          f"{TABLES_DIR / 'feature_importance_comparison.csv'}")

    # H3(a): does SHAP ranking differ substantially from chi^2?
    rho_shap_chi2, _ = spearmanr(cmp_df["mean_abs_shap"], cmp_df["chi2"])
    print(f"  Spearman(|SHAP|, chi^2) = {rho_shap_chi2:.3f}  "
          f"(H3(a) wants this to be 'substantially different')")

    # ----- comparison bar plot (rank panels) -------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=True)
    for ax, col in zip(axes, ["chi2", "gain", "permutation", "mean_abs_shap"]):
        ranked = cmp_df[["feature", col]].sort_values(col, ascending=False).head(10)
        ax.barh(ranked["feature"][::-1], ranked[col][::-1])
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Top-10 feature importance — chi² vs gain vs permutation vs |SHAP|")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "feature_importance_compare.png",
                dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison plot -> "
          f"{FIGS_DIR / 'feature_importance_compare.png'}")

    print("\n--- H3 verdict ---")
    h3a_supported = rho_shap_chi2 < 0.85  # 'substantially different' heuristic
    print(f"  (a) SHAP vs chi^2 substantially different (rho<0.85): "
          f"{'YES' if h3a_supported else 'NO'} (rho={rho_shap_chi2:.3f})")
    print(f"  (b) SHAP stability across folds (mean rho>0.85): "
          f"{'YES' if h3b_supported else 'NO'} (mean={mean_rho:.3f})")


if __name__ == "__main__":
    main()
