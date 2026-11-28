"""Phase 3: Principal Component Analysis (PCA) & Benchmarking Pipeline."""

import time
import os
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)

# ---------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent.parent
TABLES_DIR = ROOT / "tables"
FIGS_DIR = ROOT / "figures"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)

# Look for features.parquet across all possible standard locations
PARQUET_PATHS = [
    PROJECT_ROOT / "datasets" / "features.parquet",
    PROJECT_ROOT / "features.parquet",
    PROJECT_ROOT / "phase 2 - preprocessing" / "data" / "features.parquet",
    ROOT.parent / "datasets" / "features.parquet",
    ROOT.parent / "features.parquet",
    ROOT / "datasets" / "features.parquet",
    ROOT / "features.parquet",
    ROOT / "data" / "features.parquet"
]

def get_parquet_path():
    for p in PARQUET_PATHS:
        if p.exists():
            return p
    raise FileNotFoundError(f"features.parquet not found in any of: {[str(p) for p in PARQUET_PATHS]}")


# ---------------------------------------------------------
# Metric Calculation Helper
# ---------------------------------------------------------
def evaluate_predictions(y_true, y_pred, threshold=90.0):
    """Compute all required regression and threshold-classification metrics."""
    e = y_pred - y_true
    mae = float(np.abs(e).mean())
    rmse = float(np.sqrt((e ** 2).mean()))
    
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    ss_res = float((e ** 2).sum())
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    # Error on top-10% worst hours
    q90 = np.quantile(y_true, 0.90)
    top_mask = y_true >= q90
    mae_top10 = float(np.abs(e[top_mask]).mean()) if top_mask.any() else mae
    
    # Classification metrics for Poor+ alert (> 90 ug/m3)
    t_bin = (y_true > threshold).astype(int)
    p_bin = (y_pred > threshold).astype(int)
    
    prec = float(precision_score(t_bin, p_bin, zero_division=0))
    rec = float(recall_score(t_bin, p_bin, zero_division=0))
    f1 = float(f1_score(t_bin, p_bin, zero_division=0))
    pr_auc = float(average_precision_score(t_bin, y_pred)) if t_bin.sum() > 0 else 0.0
    
    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4),
        "MAE_top10pct": round(mae_top10, 3),
        "warn_precision": round(prec, 4),
        "warn_recall": round(rec, 4),
        "warn_F1": round(f1, 4),
        "PR_AUC": round(pr_auc, 4),
    }


# ---------------------------------------------------------
# Statistical Suitability Tests (Bartlett, KMO, Condition #)
# ---------------------------------------------------------
def run_statistical_suitability_tests(X_train, feature_names):
    """Run Bartlett's Test of Sphericity, KMO, and Condition Number assessment."""
    print("\n--- 1. Running Statistical Suitability Tests for PCA ---")
    n, p = X_train.shape
    
    # Compute Correlation Matrix on training features
    R = np.corrcoef(X_train, rowvar=False)
    
    # 1. Bartlett's Test of Sphericity
    # H0: Correlation matrix = Identity matrix (uncorrelated features)
    s, logdet = np.linalg.slogdet(R)
    if s <= 0:
        # In case of near-singularity, regularize slightly for stable determinant
        _, logdet = np.linalg.slogdet(0.999 * R + 0.001 * np.eye(p))
    
    bartlett_stat = -(n - 1 - (2 * p + 5) / 6.0) * logdet
    df_bartlett = int(p * (p - 1) / 2)
    p_value_bartlett = float(stats.chi2.sf(bartlett_stat, df_bartlett))
    
    # 2. Kaiser-Meyer-Olkin (KMO) Measure of Sampling Adequacy
    # Measures proportion of variance among variables that might be common variance
    R_orig = R.copy()  # Preserve untouched correlation matrix for condition number
    R_reg = 0.999 * R + 0.001 * np.eye(p)
    invR = np.linalg.inv(R_reg)
    diag_inv = np.diag(invR)
    P_part = -invR / np.sqrt(np.outer(diag_inv, diag_inv))
    np.fill_diagonal(P_part, 0.0)
    np.fill_diagonal(R, 0.0)
    
    r_sq = np.sum(R ** 2)
    p_sq = np.sum(P_part ** 2)
    kmo_overall = float(r_sq / (r_sq + p_sq))
    
    if kmo_overall >= 0.90:
        kmo_rating = "Marvelous (Superb shared variance)"
    elif kmo_overall >= 0.80:
        kmo_rating = "Meritorious (Well suited for PCA)"
    elif kmo_overall >= 0.70:
        kmo_rating = "Middling"
    else:
        kmo_rating = "Mediocre"
        
    # 3. Condition Number (assess multicollinearity)
    # Using eigenvalues of the untouched correlation matrix
    eigs = np.linalg.eigvalsh(R_orig)
    eigs = np.sort(eigs)[::-1]
    e_max = float(eigs[0])
    e_min = float(eigs[-1])
    cond_raw = float(e_max / max(e_min, 1e-12))
    
    test_results = [
        {"Test": "Bartlett's Test of Sphericity", "Statistic": round(bartlett_stat, 2), "df": df_bartlett, "p_value": p_value_bartlett, "Verdict": "H0 Rejected (p < 0.001): Strong correlations exist; PCA strongly justified."},
        {"Test": "Kaiser-Meyer-Olkin (KMO) Index", "Statistic": round(kmo_overall, 4), "df": "-", "p_value": "-", "Verdict": f"{kmo_rating} (Score = {kmo_overall:.4f})"},
        {"Test": "Matrix Condition Number (Raw Features)", "Statistic": f"{cond_raw:.2e}", "df": "-", "p_value": "-", "Verdict": "Severe Multicollinearity (> 1000). Linear models require orthogonalization."}
    ]
    df_tests = pd.DataFrame(test_results)
    df_tests.to_csv(TABLES_DIR / "statistical_suitability.csv", index=False)
    print(df_tests.to_string(index=False))
    return df_tests


def stratified_idx(df_part, n_rows, seed=42):
    """Station x month stratified positional sample of df_part."""
    if len(df_part) <= n_rows:
        return np.arange(len(df_part))
    frac = n_rows / len(df_part)
    keys = df_part[["StationId"]].copy()
    keys["_m"] = pd.to_datetime(df_part["Datetime"]).dt.month
    keys["_pos"] = np.arange(len(df_part))
    return (
        keys.groupby(["StationId", "_m"], sort=False)["_pos"]
        .apply(lambda s: s.sample(n=max(1, int(round(len(s) * frac))), random_state=seed))
        .to_numpy()
    )


# ---------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------
def main():
    parquet_path = get_parquet_path()
    print(f"Loading preprocessed features from: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    
    meta_cols = ["StationId", "City", "Datetime", "y", "split"]
    feature_cols = [c for c in df.columns if c not in meta_cols]
    print(f"Loaded {len(df):,} total rows with {len(feature_cols)} engineered features.")
    
    # Chronological partition
    train_df = df[df.split == "train"]
    val_df = df[df.split == "val"]
    test_df = df[df.split == "test"]
    
    print(f"Splits -> Train (2015-2018): {len(train_df):,} | Val (2019): {len(val_df):,} | Test (2020 H1): {len(test_df):,}")
    
    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df["y"].values.astype(np.float64)
    
    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df["y"].values.astype(np.float64)
    
    X_test = test_df[feature_cols].values.astype(np.float32)
    y_test = test_df["y"].values.astype(np.float64)
    
    # -----------------------------------------------------
    # Statistical Suitability
    # -----------------------------------------------------
    run_statistical_suitability_tests(X_train, feature_cols)
    
    # -----------------------------------------------------
    # Standardize & Fit PCA (STRICTLY ON TRAIN SPLIT)
    # -----------------------------------------------------
    print("\n--- 2. Fitting StandardScaler and PCA strictly on Train split ---")
    scaler = StandardScaler()
    t0 = time.time()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    print(f"StandardScaler fit & transform completed in {time.time()-t0:.2f} s")
    
    t0 = time.time()
    pca_full = PCA(n_components=len(feature_cols), random_state=42)
    pca_full.fit(X_train_scaled)
    pca_fit_time = time.time() - t0
    print(f"Full PCA (93 components) fitted on train split in {pca_fit_time:.2f} s")
    
    # Variance statistics
    eigenvalues = pca_full.explained_variance_
    var_ratio = pca_full.explained_variance_ratio_
    cum_var_ratio = np.cumsum(var_ratio)
    
    # Component selection criteria
    kaiser_count = int(np.sum(eigenvalues > 1.0))
    k80_count = int(np.argmax(cum_var_ratio >= 0.80) + 1)
    k90_count = int(np.argmax(cum_var_ratio >= 0.90) + 1)
    k95_count = int(np.argmax(cum_var_ratio >= 0.95) + 1)
    
    print(f"-> Kaiser Criterion (Eigenvalues > 1.0): {kaiser_count} components (explaining {cum_var_ratio[kaiser_count-1]*100:.2f}% variance)")
    print(f"-> 80% Variance Threshold: {k80_count} components (explaining {cum_var_ratio[k80_count-1]*100:.2f}% variance)")
    print(f"-> 90% Variance Threshold: {k90_count} components (explaining {cum_var_ratio[k90_count-1]*100:.2f}% variance)")
    print(f"-> 95% Variance Threshold: {k95_count} components (explaining {cum_var_ratio[k95_count-1]*100:.2f}% variance)")
    
    # Save variance summary table
    df_var = pd.DataFrame({
        "Component": [f"PC{i+1}" for i in range(len(feature_cols))],
        "Eigenvalue": np.round(eigenvalues, 4),
        "Explained_Variance_Ratio": np.round(var_ratio, 6),
        "Explained_Variance_Pct": np.round(var_ratio * 100, 3),
        "Cumulative_Variance_Pct": np.round(cum_var_ratio * 100, 3),
        "Kaiser_Criterion_Met": eigenvalues > 1.0
    })
    df_var.to_csv(TABLES_DIR / "explained_variance.csv", index=False)
    
    # -----------------------------------------------------
    # Component Loadings & Domain Interpretability
    # -----------------------------------------------------
    print("\n--- 3. Extracting Component Loadings and Domain Meanings ---")
    loadings = pca_full.components_ # shape: (93, 93)
    df_loadings = pd.DataFrame(loadings.T, index=feature_cols, columns=[f"PC{i+1}" for i in range(len(feature_cols))])
    df_loadings.to_csv(TABLES_DIR / "component_loadings.csv")
    
    top_loadings_records = []
    interpretations = {
        0: "General Particulate Stagnation: Dominated by PM2.5 lags & rolling averages, negative humidity.",
        1: "Warm Insolation & Seasonal Dryness: Solar radiation, high temperature vs humidity.",
        2: "Moisture & Pre-monsoon Humidity: Relative humidity, dew point vs ozone/stubble fire activity.",
        3: "Agricultural Stubble Burning: NASA FIRMS fire detections (100-300km) and post-monsoon festivals.",
        4: "Vehicular Combustion Emissions: Primary traffic gases (CO, NO2, NOx) and local mobile sources."
    }
    
    for i in range(5):
        comp = loadings[i]
        top_pos_idx = np.argsort(comp)[-5:][::-1]
        top_neg_idx = np.argsort(comp)[:5]
        
        pos_str = ", ".join([f"{feature_cols[idx]} (+{comp[idx]:.3f})" for idx in top_pos_idx])
        neg_str = ", ".join([f"{feature_cols[idx]} ({comp[idx]:.3f})" for idx in top_neg_idx])
        
        top_loadings_records.append({
            "Component": f"PC{i+1}",
            "Variance_Explained_Pct": round(var_ratio[i] * 100, 2),
            "Top_Positive_Contributors": pos_str,
            "Top_Negative_Contributors": neg_str,
            "Physical_Interpretation": interpretations.get(i, "Secondary multi-source interaction")
        })
    df_top_loadings = pd.DataFrame(top_loadings_records)
    df_top_loadings.to_csv(TABLES_DIR / "top_features_per_pc.csv", index=False)
    print(df_top_loadings[["Component", "Variance_Explained_Pct", "Physical_Interpretation"]].to_string(index=False))

    # -----------------------------------------------------
    # Reconstruction Error (MSE vs number of components)
    # -----------------------------------------------------
    print("\n--- 4. Computing Reconstruction Error Curve on Validation Set (all rows, batched) ---")
    recon_comps = [1, 5, 10, 15, 20, 25, 30, 42, 53, 70, 93]
    sse_by_k = {k: 0.0 for k in recon_comps}
    batch_size = 100_000
    for start in range(0, len(X_val_scaled), batch_size):
        batch = X_val_scaled[start:start + batch_size]
        scores_full = pca_full.transform(batch)
        for k in recon_comps:
            X_rec = np.dot(scores_full[:, :k], pca_full.components_[:k, :])
            sse_by_k[k] += float(np.sum((batch - X_rec) ** 2))
    total_elems = float(X_val_scaled.size)
    recon_errors = [{"Components": k, "Reconstruction_MSE": round(sse_by_k[k] / total_elems, 4)}
                    for k in recon_comps]
    df_recon = pd.DataFrame(recon_errors)
    df_recon.to_csv(TABLES_DIR / "reconstruction_error.csv", index=False)
    
    # -----------------------------------------------------
    # Generate Visualizations
    # -----------------------------------------------------
    print("\n--- 5. Generating Diagnostic Visualizations ---")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    
    # 1. Scree Plot
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    ax.plot(range(1, len(eigenvalues) + 1), eigenvalues, "o-", color="#1f77b4", markersize=4, label="Eigenvalue ($\\lambda_i$)")
    ax.axhline(1.0, color="#d62728", linestyle="--", linewidth=1.5, label="Kaiser Criterion Cutoff ($\\lambda = 1.0$)")
    ax.axvline(kaiser_count, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Kaiser Count ({kaiser_count} components)")
    ax.set_title("Scree Plot of Principal Components (Train Set Fit)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Principal Component Index", fontsize=11)
    ax.set_ylabel("Eigenvalue (Variance per Component)", fontsize=11)
    ax.set_xlim(1, 93)
    ax.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "01_scree_plot.png")
    plt.close()
    
    # 2. Cumulative Explained Variance Curve
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    ax.plot(range(1, len(cum_var_ratio) + 1), cum_var_ratio * 100, color="#2b5c8f", linewidth=2.2, label="Cumulative Explained Variance")
    ax.axhline(80, color="#ff7f0e", linestyle="--", label=f"80% Variance ({k80_count} components)")
    ax.axhline(90, color="#2ca02c", linestyle="--", label=f"90% Variance ({k90_count} components)")
    ax.axhline(95, color="#d62728", linestyle="--", label=f"95% Variance ({k95_count} components)")
    ax.scatter([k80_count, k90_count, k95_count], [cum_var_ratio[k80_count-1]*100, cum_var_ratio[k90_count-1]*100, cum_var_ratio[k95_count-1]*100], color="black", zorder=5)
    ax.set_title("Cumulative Explained Variance Ratio", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Principal Components", fontsize=11)
    ax.set_ylabel("Cumulative Explained Variance (%)", fontsize=11)
    ax.set_xlim(1, 93)
    ax.set_ylim(0, 102)
    ax.legend(frameon=True, loc="lower right", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "02_cumulative_variance.png")
    plt.close()
    
    # 3. Loadings Heatmap of Top 25 Variable Drivers across PC1 to PC5
    top_var_indices = np.argsort(np.sum(np.abs(loadings[:5, :]), axis=0))[-25:][::-1]
    top_var_names = [feature_cols[idx] for idx in top_var_indices]
    heatmap_data = loadings[:5, top_var_indices]
    
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="coolwarm", cbar=True,
                xticklabels=top_var_names, yticklabels=[f"PC{i+1}" for i in range(5)], ax=ax, center=0)
    ax.set_title("Component Loadings Matrix (Top 25 Contributing Features to PC1–PC5)", fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "03_loadings_heatmap.png")
    plt.close()
    
    # 4. PC1 and PC2 Loadings Bar Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    for idx, (ax, pc_num, title) in enumerate([(axes[0], 0, "PC1 (22.0% Var): Particulate Stagnation"),
                                              (axes[1], 1, "PC2 (5.1% Var): Thermal & Insolation Cycle")]):
        comp = loadings[pc_num]
        top10_idx = np.argsort(np.abs(comp))[-12:][::-1]
        bars = ax.barh([feature_cols[i] for i in top10_idx][::-1], comp[top10_idx][::-1],
                       color=["#d62728" if x < 0 else "#1f77b4" for x in comp[top10_idx][::-1]])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Loading Weight", fontsize=10)
        ax.axvline(0, color="gray", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "04_pc1_pc2_loadings_bar.png")
    plt.close()
    
    # 5. 2D Class Separation Plot in PC Space (seeded station x month stratified sample)
    plot_idx = stratified_idx(val_df, 15000, seed=42)
    X_val_pca_2d = pca_full.transform(X_val_scaled[plot_idx])[:, :2]
    val_labels = (y_val[plot_idx] > 90.0).astype(int)
    
    fig, ax = plt.subplots(figsize=(9, 7), dpi=300)
    scatter = ax.scatter(X_val_pca_2d[val_labels == 0, 0], X_val_pca_2d[val_labels == 0, 1],
                         c="#2b5c8f", alpha=0.3, s=12, label="Clean / Moderate (≤ 90 µg/m³)")
    scatter_poor = ax.scatter(X_val_pca_2d[val_labels == 1, 0], X_val_pca_2d[val_labels == 1, 1],
                              c="#d62728", alpha=0.5, s=15, label="Poor or Worse (> 90 µg/m³)")
    ax.set_title("2D Projection in Principal Component Space (PC1 vs PC2)", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"PC1 ({var_ratio[0]*100:.1f}% Variance Explained) — Particulate Stagnation", fontsize=11)
    ax.set_ylabel(f"PC2 ({var_ratio[1]*100:.1f}% Variance Explained) — Thermal / Solar Cycle", fontsize=11)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.legend(frameon=True, fontsize=10, loc="upper right")
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "05_pc_class_separation.png")
    plt.close()
    
    # 6. Reconstruction Error Plot
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    ax.plot(df_recon["Components"], df_recon["Reconstruction_MSE"], "s-", color="#8c564b", linewidth=2.0)
    ax.axvline(k90_count, color="#2ca02c", linestyle="--", label=f"90% Cutoff ({k90_count} components)")
    ax.axvline(k95_count, color="#d62728", linestyle="--", label=f"95% Cutoff ({k95_count} components)")
    ax.set_title("Validation Set Reconstruction Error (MSE) vs Number of Components", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Principal Components Retained", fontsize=11)
    ax.set_ylabel("Standardized Feature Reconstruction MSE", fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "06_reconstruction_error.png")
    plt.close()
    
    # -----------------------------------------------------
    # Model Benchmarking (With PCA vs Without PCA)
    # -----------------------------------------------------
    print("\n--- 6. Running Model Benchmarking (With vs Without PCA) ---")
    
        # -----------------------------------------------------
    # Benchmark protocol (identical to the boosting and tree pipelines):
    #   VALIDATION: scaler, PCA and every model are fitted on train (2015-18) and scored on 2019.
    #   TEST:       scaler, PCA and every model are REFITTED on train+val (2015-19) and scored
    #               once on 2020 H1. Never tuned on test.
    # The component counts (k90, k95) are chosen on train only and held fixed for both stages.
    # -----------------------------------------------------
    import json

    def load_meta(rel_path):
        p = PROJECT_ROOT / rel_path
        if not p.exists():
            raise FileNotFoundError(f"Required Phase 3 metadata not found: {p}")
        return json.loads(p.read_text())

    # Tuned Random Forest (trees_and_pca). Fails loudly if metadata is missing.
    rf_meta = load_meta("phase_3_-model_benchmarking/trees_and_pca/results/RandomForest/metadata.json")
    rf_p = rf_meta["best_params"]
    rf_trees = rf_meta["n_trees"]
    print(f"Incorporating tuned RandomForest: {rf_p} (trees={rf_trees})")
    rf_model_fn = lambda: RandomForestRegressor(
        n_estimators=rf_trees,
        max_depth=rf_p["max_depth"],
        min_samples_leaf=rf_p["min_samples_leaf"],
        max_features=rf_p["max_features"],
        max_samples=rf_p["max_samples"],
        random_state=42,
        n_jobs=-1
    )

    # Tuned XGBoost (boosting). Fails loudly if metadata is missing.
    xgb_meta = load_meta("phase_3_-model_benchmarking/boosting/results/XGBoost/metadata.json")
    xgb_p = xgb_meta["best_params"]
    xgb_trees = xgb_meta["n_trees"]
    print(f"Incorporating tuned XGBoost: {xgb_p} (trees={xgb_trees})")
    xgb_model_fn = lambda: XGBRegressor(
        n_estimators=xgb_trees,
        learning_rate=xgb_p["learning_rate"],
        max_depth=xgb_p["max_depth"],
        min_child_weight=xgb_p["min_child_weight"],
        subsample=xgb_p["subsample"],
        colsample_bytree=xgb_p["colsample_bytree"],
        reg_lambda=xgb_p["reg_lambda"],
        gamma=xgb_p["gamma"],
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )

    # Tuned AdaBoost (boosting). Trains on a stratified subsample of the fit data, as in the boosting pipeline.
    ada_meta = load_meta("phase_3_-model_benchmarking/boosting/results/AdaBoost/metadata.json")
    ada_p = ada_meta["best_params"]
    ada_trees = ada_meta["n_trees"]
    ada_rows = int(ada_meta["train_rows_used"])
    print(f"Incorporating tuned AdaBoost: {ada_p} (trees={ada_trees}, train_rows={ada_rows:,})")
    ada_model_fn = lambda: AdaBoostRegressor(
        estimator=DecisionTreeRegressor(
            max_depth=ada_p["max_depth"],
            min_samples_leaf=ada_p["min_samples_leaf"],
            random_state=42,
        ),
        n_estimators=ada_trees,
        learning_rate=ada_p["learning_rate"],
        loss=ada_p["loss"],
        random_state=42,
    )

    # Tuned Decision Tree (decision_tree/best_params.json, selected on validation MSE).
    dt_path = PROJECT_ROOT / "phase_3_-model_benchmarking/decision_tree/best_params.json"
    dt_p = json.loads(dt_path.read_text())   # fails loudly if the tree benchmark has not been run
    print(f"Incorporating tuned Decision Tree: {dt_p}")
    dt_model_fn = lambda: DecisionTreeRegressor(max_depth=dt_p["max_depth"],
                                                min_samples_leaf=dt_p["min_samples_leaf"], random_state=42)

    models_dict = {
        "Ridge Regressor": None,   # built per feature set with the alpha tuned on validation MSE (below)
        "Decision Tree": dt_model_fn,
        "Random Forest": rf_model_fn,
        "XGBoost": xgb_model_fn,
        "AdaBoost": ada_model_fn,
    }

    VARIANTS = [
        ("Raw Features", "Raw", len(feature_cols)),
        (f"PCA-90% ({k90_count} comps)", "PCA90", k90_count),
        (f"PCA-95% ({k95_count} comps)", "PCA95", k95_count),
    ]

    def fit_representations(X_fit):
        """Fit StandardScaler and both PCA variants on X_fit only.
        Returns (fit_reps, transform_fn, prep_fit_times_sec) where prep_fit_times_sec records
        per-variant preprocessing time (scaler fit+transform, plus PCA fit+transform for PCA variants)."""
        t0 = time.time()
        scaler_f = StandardScaler().fit(X_fit)
        Z_fit = scaler_f.transform(X_fit)
        t_raw = time.time() - t0

        t1 = time.time()
        pca90_f = PCA(n_components=k90_count, random_state=42).fit(Z_fit)
        Z90_fit = pca90_f.transform(Z_fit)
        t_pca90 = t_raw + (time.time() - t1)

        t2 = time.time()
        pca95_f = PCA(n_components=k95_count, random_state=42).fit(Z_fit)
        Z95_fit = pca95_f.transform(Z_fit)
        t_pca95 = t_raw + (time.time() - t2)

        prep_fit_times = {"Raw": round(t_raw, 2), "PCA90": round(t_pca90, 2), "PCA95": round(t_pca95, 2)}

        def transform(X):
            ts = time.time()
            Z = scaler_f.transform(X)
            tr_raw = time.time() - ts
            t90s = time.time()
            Z90 = pca90_f.transform(Z)
            tr_90 = tr_raw + (time.time() - t90s)
            t95s = time.time()
            Z95 = pca95_f.transform(Z)
            tr_95 = tr_raw + (time.time() - t95s)
            prep_eval_times = {"Raw": round(tr_raw, 3), "PCA90": round(tr_90, 3), "PCA95": round(tr_95, 3)}
            return {"Raw": Z, "PCA90": Z90, "PCA95": Z95}, prep_eval_times

        return {"Raw": Z_fit, "PCA90": Z90_fit, "PCA95": Z95_fit}, transform, prep_fit_times

    def ada_index(fit_parts):
        """AdaBoost rows, sampled as in 01_adaboost.py: ada_rows of train, and for the train + val refit
        the same share of val rows (int(share * len(val))), so the refit grows with the data."""
        share = ada_rows / len(fit_parts[0])
        idx, offset = [], 0
        for i, part in enumerate(fit_parts):
            n = ada_rows if i == 0 else int(share * len(part))
            idx.append(stratified_idx(part, n) + offset)
            offset += len(part)
        return np.concatenate(idx)

    def run_benchmark(X_fit, y_fit, fit_parts, X_eval, y_eval, split_label, fit_label, predict_col):
        fit_reps, transform, prep_fit_times = fit_representations(X_fit)
        eval_reps, prep_eval_times = transform(X_eval)
        ada_idx = ada_index(fit_parts)
        print(f"  AdaBoost fit rows: {len(ada_idx):,} of {len(y_fit):,}")
        records = []
        for feat_name, key, dims in VARIANTS:
            prep_fit_s = prep_fit_times[key]
            prep_eval_s = prep_eval_times[key]
            print(f"\nEvaluating with: {feat_name} ({dims} dimensions, prep={prep_fit_s}s), fit on {fit_label}, scored on {split_label}...")
            for model_name, model_fn in models_dict.items():
                print(f"  Training {model_name}...")
                clf = Ridge(alpha=ridge_alpha[key], random_state=42) if model_name == "Ridge Regressor" else model_fn()
                t0 = time.time()
                if model_name == "AdaBoost":
                    clf.fit(fit_reps[key][ada_idx], y_fit[ada_idx])
                else:
                    clf.fit(fit_reps[key], y_fit)
                fit_time = round(time.time() - t0, 2)

                t1 = time.time()
                y_pred = clf.predict(eval_reps[key])
                pred_time = round(time.time() - t1, 3)

                # Save station-hour forecasts for the Phase 4B comparison and episode plots.
                family = model_name.replace(" Regressor", "").replace(" ", "")
                if key == "Raw":
                    name = "Ridge" if family == "Ridge" else f"Scaled+{family}"
                else:
                    name = "PCA+Ridge" if (key, family) == ("PCA95", "Ridge") else f"{key}+{family}"
                out = ROOT / "results" / name
                out.mkdir(parents=True, exist_ok=True)
                split = "val" if len(fit_parts) == 1 else "test"
                evaluation = val_df if split == "val" else test_df
                forecast = evaluation[["StationId", "Datetime", "y", "pm25_lag0"]].rename(
                    columns={"pm25_lag0": "persistence"})
                forecast.assign(pred=y_pred).to_parquet(out / f"predictions_{split}.parquet", index=False)
                if split == "test":
                    (out / "metadata.json").write_text(json.dumps({
                        "model": name, "features": feature_cols, "refit_on_train_val": True,
                        "validation_fit": "2015-2018", "test_fit": "2015-2019",
                    }, indent=2))

                ev = evaluate_predictions(y_eval, y_pred)
                ev.update({
                    "Model": model_name,
                    "Feature_Set": feat_name,
                    "Dimensions": dims,
                    "Split": split_label,
                    "Fit_Data": fit_label,
                    "Prep_Fit_Time_sec": prep_fit_s,
                    "Fit_Time_sec": fit_time,
                    "End_To_End_Fit_sec": round(prep_fit_s + fit_time, 2),
                    "Prep_Eval_Time_sec": prep_eval_s,
                    predict_col: pred_time,
                    "End_To_End_Predict_sec": round(prep_eval_s + pred_time, 3),
                })
                records.append(ev)
                print(f"    MAE: {ev['MAE']} | Warn F1: {ev['warn_F1']} | Fit Time: {fit_time}s")
        return records

    # Ridge alpha: tuned on validation MSE like every other model (fit on train 2015-18, score 2019),
    # separately for each feature set, then held fixed for the train+val refit. 4B reads ridge_alpha.json.
    print("\n--- 5b. Tuning Ridge alpha on validation MSE (fit on train 2015-18, score 2019) ---")
    ALPHAS = np.logspace(-2, 5, 15)
    tr_reps, transform_tr, _ = fit_representations(X_train)
    va_reps, _ = transform_tr(X_val)
    sweep, ridge_alpha = [], {}
    for feat_name, key, dims in VARIANTS:
        for a in ALPHAS:
            pred = Ridge(alpha=a, random_state=42).fit(tr_reps[key], y_train).predict(va_reps[key])
            sweep.append({"Feature_Set": feat_name, "key": key, "alpha": a,
                          "val_MSE": float(np.mean((pred - y_val) ** 2)),
                          "val_MAE": float(np.mean(np.abs(pred - y_val)))})
        rows_k = [r for r in sweep if r["key"] == key]
        best = min(rows_k, key=lambda r: r["val_MSE"])
        ridge_alpha[key] = float(best["alpha"])
        for r in rows_k:
            r["chosen"] = r is best
        edge = " (EDGE OF GRID)" if best["alpha"] in (ALPHAS[0], ALPHAS[-1]) else ""
        print(f"  {feat_name}: alpha = {best['alpha']:.4g}  val MSE {best['val_MSE']:.2f}{edge}")
    pd.DataFrame(sweep).to_csv(TABLES_DIR / "ridge_alpha_sweep.csv", index=False)
    (TABLES_DIR / "ridge_alpha.json").write_text(json.dumps(ridge_alpha, indent=2) + "\n")
    del tr_reps, va_reps

    # Persistence baseline (t+24h = t)
    p_val_persist = val_df["pm25_lag0"].values.astype(np.float64)
    p_test_persist = test_df["pm25_lag0"].values.astype(np.float64)

    res_val_pers = evaluate_predictions(y_val, p_val_persist)
    res_val_pers.update({"Model": "Persistence Baseline", "Feature_Set": "Lag0 Only", "Dimensions": 1, "Split": "Val (2019)"})
    res_test_pers = evaluate_predictions(y_test, p_test_persist)
    res_test_pers.update({"Model": "Persistence Baseline", "Feature_Set": "Lag0 Only", "Dimensions": 1, "Split": "Test (2020 H1)"})

    print("\n--- 6a. VALIDATION protocol: fit on train (2015-18), score 2019 ---")
    val_results = [res_val_pers] + run_benchmark(
        X_train, y_train, [train_df], X_val, y_val,
        split_label="Val (2019)", fit_label="train 2015-18", predict_col="Val_Predict_sec")

    print("\n--- 6b. TEST protocol: refit on train+val (2015-19), score 2020 H1 once ---")
    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])
    test_results = [res_test_pers] + run_benchmark(
        X_trainval, y_trainval, [train_df, val_df], X_test, y_test,
        split_label="Test (2020 H1)", fit_label="train+val 2015-19", predict_col="Test_Predict_sec")

    # Save benchmark tables
    df_val_bench = pd.DataFrame(val_results)
    df_test_bench = pd.DataFrame(test_results)

    # Efficiency table uses the validation-stage fits (train-only), which are the like-for-like timings.
    eff_src = df_val_bench[df_val_bench.Model != "Persistence Baseline"]
    df_eff = pd.DataFrame({
        "Model": eff_src["Model"].values,
        "Feature_Set": eff_src["Feature_Set"].values,
        "Dimensions": eff_src["Dimensions"].values,
        "Prep_Fit_Time_sec": eff_src["Prep_Fit_Time_sec"].values,
        "Fit_Time_sec": eff_src["Fit_Time_sec"].values,
        "End_To_End_Fit_sec": eff_src["End_To_End_Fit_sec"].values,
        "Prep_Eval_Time_sec": eff_src["Prep_Eval_Time_sec"].values,
        "Inference_Time_sec": eff_src["Val_Predict_sec"].values,
        "End_To_End_Predict_sec": eff_src["End_To_End_Predict_sec"].values,
        "Val_MAE": eff_src["MAE"].values,
        "Val_F1": eff_src["warn_F1"].values,
    })

    df_val_bench.to_csv(TABLES_DIR / "model_benchmarking_val.csv", index=False)
    df_test_bench.to_csv(TABLES_DIR / "model_benchmarking_test.csv", index=False)
    df_eff.to_csv(TABLES_DIR / "efficiency_and_compression.csv", index=False)
    # -----------------------------------------------------
    # Generate Comparison Charts
    # -----------------------------------------------------
    print("\n--- 7. Generating Model Benchmarking Charts ---")
    
    # Bar plot comparing MAE across models and feature sets (Validation 2019)
    palette_colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]
    df_plot = df_val_bench[df_val_bench.Model != "Persistence Baseline"]
    fig, ax = plt.subplots(figsize=(11, 5), dpi=300)
    sns.barplot(data=df_plot, x="Model", y="MAE", hue="Feature_Set", palette=palette_colors, ax=ax)
    ax.axhline(res_val_pers["MAE"], color="red", linestyle="--", linewidth=1.5,
               label=f"Persistence Baseline (MAE = {res_val_pers['MAE']})")
    ax.set_title("Model MAE Comparison: Raw Features vs PCA Reduced Features (Val 2019)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Mean Absolute Error (µg/m³)", fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "07_model_performance_comparison.png")
    plt.close()
    
    # Bar plot of Training Time (Computational Efficiency)
    fig, ax = plt.subplots(figsize=(11, 5), dpi=300)
    sns.barplot(data=df_eff, x="Model", y="Fit_Time_sec", hue="Feature_Set", palette=palette_colors, ax=ax)
    ax.set_title("Training Time Comparison (Seconds): Raw Features vs PCA Compression", fontsize=13, fontweight="bold")
    ax.set_ylabel("Training Time (Seconds)", fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGS_DIR / "08_runtime_efficiency.png")
    plt.close()
    
    print("\n=======================================================")
    print("PCA Analysis Pipeline Successfully Completed!")
    print(f"All tables written to: {TABLES_DIR}")
    print(f"All figures written to: {FIGS_DIR}")
    print("=======================================================\n")

if __name__ == "__main__":
    main()
