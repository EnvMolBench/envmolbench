"""Recompute all manuscript roughness statistics from scaffold-training data.

This script is deliberately standalone so the revision analysis can be audited
without executing the original notebooks.  It reproduces the deterministic
80/10/10 Bemis--Murcko scaffold split, ECFP4 NNDR/SALI definitions, endpoint-
level bootstrap confidence intervals, covariate-adjusted analyses, and the ECE
stratification used in the revised manuscript.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT
DATA_DIR = ROOT / "data_raw" / "datasets"
OLD_DIR = ROOT / "analysis" / "sali_nndr"
CALIBRATION_CSV = (
    ROOT
    / "analysis"
    / "conformal_from_predictions"
    / "conformal_calibration_results_classification.csv"
)
OUT_DIR = PROJECT_ROOT / "revision_outputs"
BOOTSTRAP_REPS = 10_000
SEED = 42

RDLogger.DisableLog("rdApp.*")


def scaffold_split(df: pd.DataFrame) -> tuple[list[int], list[int], list[int]]:
    """Exact scaffold-single split implemented by model_training/non_pretrained/ml_pipeline/data_splitter.py."""
    scaffolds: dict[str, list[int]] = {}
    for idx, smi in enumerate(df["smiles"].tolist()):
        try:
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                continue
            scaffold = MurckoScaffoldSmiles(mol=mol, includeChirality=False) or ""
        except Exception:
            continue
        scaffolds.setdefault(scaffold, []).append(idx)
    scaffold_sets = [
        sorted(indices)
        for _, indices in sorted(
            scaffolds.items(), key=lambda item: (len(item[1]), item[1][0]), reverse=True
        )
    ]
    train_cutoff = int(0.8 * len(df))
    valid_cutoff = int(0.9 * len(df))
    train: list[int] = []
    valid: list[int] = []
    test: list[int] = []
    for group in scaffold_sets:
        if len(train) + len(group) > train_cutoff:
            if len(train) + len(valid) + len(group) > valid_cutoff:
                test.extend(group)
            else:
                valid.extend(group)
        else:
            train.extend(group)
    return sorted(train), sorted(valid), sorted(test)


def valid_molecules(smiles: list[str], labels: np.ndarray):
    mols, ys = [], []
    for smi, y in zip(smiles, labels):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None and np.isfinite(float(y)):
            mols.append(mol)
            ys.append(float(y))
    generator = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [generator.GetFingerprint(mol) for mol in mols]
    return mols, np.asarray(ys, dtype=float), fps


def modi_disagreement(fps, labels: np.ndarray) -> float:
    """One minus class-balanced nearest-neighbour agreement (NNDR)."""
    if len(fps) < 2 or len(np.unique(labels)) < 2:
        return float("nan")
    agreements = []
    for i, fp in enumerate(fps):
        similarities = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, fps), dtype=float)
        similarities[i] = -1.0
        nearest = int(np.argmax(similarities))
        agreements.append(float(labels[i] == labels[nearest]))
    agreements = np.asarray(agreements)
    class_agreements = [agreements[labels == cls].mean() for cls in np.unique(labels)]
    return float(1.0 - np.mean(class_agreements))


def compute_nndr(smiles: list[str], labels: np.ndarray, max_samples=2000, n_repeats=10):
    _, ys, fps = valid_molecules(smiles, labels)
    n = len(fps)
    if n <= max_samples:
        return modi_disagreement(fps, ys), 0.0, n
    rng = np.random.RandomState(SEED)
    classes = np.unique(ys)
    by_class = {cls: np.flatnonzero(ys == cls) for cls in classes}
    values = []
    for _ in range(n_repeats):
        selected = []
        remaining = max_samples
        for j, cls in enumerate(classes):
            if j == len(classes) - 1:
                take = remaining
            else:
                take = int(round(max_samples * len(by_class[cls]) / n))
                take = max(1, min(take, remaining - (len(classes) - j - 1)))
            selected.extend(rng.choice(by_class[cls], size=take, replace=False).tolist())
            remaining -= take
        rng.shuffle(selected)
        values.append(modi_disagreement([fps[i] for i in selected], ys[selected]))
    return float(np.mean(values)), float(np.std(values, ddof=0)), n


def mean_sali(fps, labels: np.ndarray) -> float:
    if len(fps) < 2:
        return float("nan")
    ymin, ymax = float(labels.min()), float(labels.max())
    if ymax <= ymin:
        return 0.0
    y = (labels - ymin) / (ymax - ymin)
    total, count = 0.0, 0
    for i in range(len(fps) - 1):
        similarities = np.asarray(
            DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]), dtype=float
        )
        keep = similarities < (1.0 - 1e-6)
        if not np.any(keep):
            continue
        total += float(np.sum(np.abs(y[i] - y[i + 1 :][keep]) / (1.0 - similarities[keep])))
        count += int(np.sum(keep))
    return total / count if count else float("nan")


def compute_sali(smiles: list[str], labels: np.ndarray, max_samples=2000, n_repeats=10):
    _, ys, fps = valid_molecules(smiles, labels)
    n = len(fps)
    if n <= max_samples:
        return mean_sali(fps, ys), 0.0, n
    rng = np.random.RandomState(SEED)
    values = []
    for _ in range(n_repeats):
        selected = rng.choice(n, size=max_samples, replace=False)
        values.append(mean_sali([fps[i] for i in selected], ys[selected]))
    return float(np.mean(values)), float(np.std(values, ddof=0)), n


def scaffold_diversity(smiles: list[str]) -> float:
    scaffolds, valid = set(), 0
    for smi in smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        valid += 1
        scaffold = MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if scaffold:
            scaffolds.add(scaffold)
    return len(scaffolds) / valid if valid else float("nan")


def minority_fraction(labels: np.ndarray) -> float:
    _, counts = np.unique(labels, return_counts=True)
    return float(counts.min() / counts.sum()) if len(counts) else float("nan")


def bootstrap_spearman(x, y, reps=BOOTSTRAP_REPS, seed=SEED):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(reps):
        idx = rng.integers(0, len(x), len(x))
        if np.unique(x[idx]).size < 2 or np.unique(y[idx]).size < 2:
            continue
        values.append(stats.spearmanr(x[idx], y[idx]).statistic)
    return [float(v) for v in np.percentile(values, [2.5, 97.5])], len(values)


def partial_spearman(df: pd.DataFrame, x: str, y: str, covariates: list[str]):
    columns = [x, y, *covariates]
    ranked = df[columns].rank(method="average").to_numpy(dtype=float)
    n = len(ranked)
    design = np.column_stack([np.ones(n), ranked[:, 2:]])
    rx = ranked[:, 0] - design @ np.linalg.lstsq(design, ranked[:, 0], rcond=None)[0]
    ry = ranked[:, 1] - design @ np.linalg.lstsq(design, ranked[:, 1], rcond=None)[0]
    r = float(stats.pearsonr(rx, ry).statistic)
    dof = n - len(covariates) - 2
    t = r * math.sqrt(dof / max(1e-15, 1.0 - r * r))
    p = float(2 * stats.t.sf(abs(t), dof))
    return {"r": r, "p": p, "dof": dof}


def standardized_ols(df: pd.DataFrame, y: str, predictors: list[str]):
    data = df[[y, *predictors]].astype(float)
    z = (data - data.mean()) / data.std(ddof=1)
    yy = z[y].to_numpy()
    xx = z[predictors].to_numpy()
    design = np.column_stack([np.ones(len(z)), xx])
    beta = np.linalg.lstsq(design, yy, rcond=None)[0]
    residual = yy - design @ beta
    n, k = len(z), len(predictors)
    mse = float(residual @ residual / (n - k - 1))
    covariance = mse * np.linalg.inv(design.T @ design)
    se = np.sqrt(np.diag(covariance))
    t_values = beta / se
    p_values = 2 * stats.t.sf(np.abs(t_values), n - k - 1)
    ss_total = float(np.sum((yy - yy.mean()) ** 2))
    r2 = 1.0 - float(residual @ residual) / ss_total
    return {
        "roughness_beta": float(beta[1]),
        "roughness_se": float(se[1]),
        "roughness_p": float(p_values[1]),
        "r2": r2,
        "adjusted_r2": 1.0 - (1.0 - r2) * (n - 1) / (n - k - 1),
        "n": n,
    }


def normalize_name(value: str) -> str:
    value = str(value).strip()
    for suffix in (" (scaffold)", " (random)"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    return value.casefold()


def ece_analysis(cls: pd.DataFrame):
    calibration = pd.read_csv(CALIBRATION_CSV)
    scaffold = calibration[
        calibration["group_name"].astype(str).str.endswith("(scaffold)")
    ].copy()
    scaffold["key"] = scaffold["group_name"].map(normalize_name)
    map_df = cls.copy()
    map_df["key"] = map_df["dataset"].map(normalize_name)
    merged = scaffold.merge(map_df[["key", "dataset", "nndr"]], on="key", how="inner")
    median = float(map_df["nndr"].median())
    merged["roughness_group_train"] = np.where(merged["nndr"] >= median, "high", "low")
    high = merged.loc[merged["roughness_group_train"] == "high", "ece"].to_numpy(float)
    low = merged.loc[merged["roughness_group_train"] == "low", "ece"].to_numpy(float)
    u = stats.mannwhitneyu(high, low, alternative="two-sided")
    rng = np.random.default_rng(SEED)
    differences = np.empty(BOOTSTRAP_REPS)
    for i in range(BOOTSTRAP_REPS):
        differences[i] = rng.choice(high, len(high), replace=True).mean() - rng.choice(
            low, len(low), replace=True
        ).mean()
    summary = {
        "median_training_nndr": median,
        "n_high": int(len(high)),
        "n_low": int(len(low)),
        "high_mean_ece": float(np.mean(high)),
        "high_sd_ece": float(np.std(high, ddof=1)),
        "low_mean_ece": float(np.mean(low)),
        "low_sd_ece": float(np.std(low, ddof=1)),
        "high_minus_low_ece": float(np.mean(high) - np.mean(low)),
        "difference_bootstrap_90_ci": [float(v) for v in np.percentile(differences, [5, 95])],
        "difference_bootstrap_95_ci": [float(v) for v in np.percentile(differences, [2.5, 97.5])],
        "mann_whitney_u": float(u.statistic),
        "mann_whitney_p": float(u.pvalue),
    }
    merged.to_csv(OUT_DIR / "ece_by_training_roughness.csv", index=False)
    return summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    old_cls = pd.read_csv(OLD_DIR / "cls_nndr_results.csv")
    old_reg = pd.read_csv(OLD_DIR / "reg_sali_results.csv")
    cls_rows, reg_rows = [], []

    for _, old in old_cls.iterrows():
        dataset = str(old["dataset"])
        df = pd.read_csv(DATA_DIR / f"{dataset}.csv")
        df = df.dropna(subset=["smiles", "label"]).reset_index(drop=True)
        train_idx, valid_idx, test_idx = scaffold_split(df)
        train = df.iloc[train_idx]
        nndr, nndr_std, n_valid = compute_nndr(
            train["smiles"].astype(str).tolist(), train["label"].to_numpy(float)
        )
        cls_rows.append(
            {
                "dataset": dataset,
                "total_n": len(df),
                "train_n": len(train_idx),
                "valid_n": len(valid_idx),
                "test_n": len(test_idx),
                "n_valid_molecules": n_valid,
                "nndr": nndr,
                "nndr_sampling_std": nndr_std,
                "scaffold_diversity": scaffold_diversity(train["smiles"].astype(str).tolist()),
                "class_imbalance": minority_fraction(train["label"].to_numpy(float)),
                "best_auc": float(old["best_auc"]),
            }
        )
        print(f"classification {dataset}: NNDR={nndr:.6f}", flush=True)

    for _, old in old_reg.iterrows():
        dataset = str(old["dataset"])
        df = pd.read_csv(DATA_DIR / f"{dataset}.csv")
        df = df.dropna(subset=["smiles", "label"]).reset_index(drop=True)
        train_idx, valid_idx, test_idx = scaffold_split(df)
        train = df.iloc[train_idx]
        sali, sali_std, n_valid = compute_sali(
            train["smiles"].astype(str).tolist(), train["label"].to_numpy(float)
        )
        reg_rows.append(
            {
                "dataset": dataset,
                "total_n": len(df),
                "train_n": len(train_idx),
                "valid_n": len(valid_idx),
                "test_n": len(test_idx),
                "n_valid_molecules": n_valid,
                "mean_sali": sali,
                "sali_sampling_std": sali_std,
                "scaffold_diversity": scaffold_diversity(train["smiles"].astype(str).tolist()),
                "best_r2": float(old["best_r2"]),
            }
        )
        print(f"regression {dataset}: SALI={sali:.6f}", flush=True)

    cls = pd.DataFrame(cls_rows)
    reg = pd.DataFrame(reg_rows)
    cls["log_n"] = np.log10(cls["train_n"])
    reg["log_n"] = np.log10(reg["train_n"])
    cls.to_csv(OUT_DIR / "classification_training_roughness.csv", index=False)
    reg.to_csv(OUT_DIR / "regression_training_roughness.csv", index=False)

    cls_corr = stats.spearmanr(cls["nndr"], cls["best_auc"])
    reg_corr = stats.spearmanr(reg["mean_sali"], reg["best_r2"])
    cls_ci, cls_valid_boot = bootstrap_spearman(cls["nndr"], cls["best_auc"])
    reg_ci, reg_valid_boot = bootstrap_spearman(reg["mean_sali"], reg["best_r2"])
    cls_partial = partial_spearman(
        cls, "nndr", "best_auc", ["log_n", "scaffold_diversity", "class_imbalance"]
    )
    reg_partial = partial_spearman(
        reg, "mean_sali", "best_r2", ["log_n", "scaffold_diversity"]
    )
    cls_ols = standardized_ols(
        cls, "best_auc", ["nndr", "log_n", "scaffold_diversity", "class_imbalance"]
    )
    reg_ols = standardized_ols(
        reg, "best_r2", ["mean_sali", "log_n", "scaffold_diversity"]
    )

    cls_without_pfas = cls[cls["dataset"].str.casefold() != "pfas dataset".casefold()]
    reg_without_aero = reg[reg["dataset"].str.casefold() != "aero bio(r)".casefold()]
    cls_overlap = stats.spearmanr(cls_without_pfas["nndr"], cls_without_pfas["best_auc"])
    reg_overlap = stats.spearmanr(reg_without_aero["mean_sali"], reg_without_aero["best_r2"])

    summary = {
        "method": {
            "split": "deterministic Bemis-Murcko scaffold 80/10/10; roughness uses training partition only",
            "fingerprint": "ECFP4, radius 2, 2048 bits",
            "bootstrap": f"endpoint-pair bootstrap, {BOOTSTRAP_REPS} resamples, seed {SEED}, percentile 95% CI",
        },
        "classification": {
            "n": int(len(cls)),
            "spearman_rho": float(cls_corr.statistic),
            "spearman_p": float(cls_corr.pvalue),
            "bootstrap_95_ci": cls_ci,
            "valid_bootstrap_replicates": cls_valid_boot,
            "partial_spearman": cls_partial,
            "standardized_ols": cls_ols,
            "without_pfas_rho": float(cls_overlap.statistic),
            "without_pfas_p": float(cls_overlap.pvalue),
            "median_nndr": float(cls["nndr"].median()),
            "upper_quartile_nndr": float(cls["nndr"].quantile(0.75)),
        },
        "regression": {
            "n": int(len(reg)),
            "spearman_rho": float(reg_corr.statistic),
            "spearman_p": float(reg_corr.pvalue),
            "bootstrap_95_ci": reg_ci,
            "valid_bootstrap_replicates": reg_valid_boot,
            "partial_spearman": reg_partial,
            "standardized_ols": reg_ols,
            "without_aero_bio_r_rho": float(reg_overlap.statistic),
            "without_aero_bio_r_p": float(reg_overlap.pvalue),
            "median_sali": float(reg["mean_sali"].median()),
            "upper_quartile_sali": float(reg["mean_sali"].quantile(0.75)),
        },
    }
    summary["ece"] = ece_analysis(cls)
    (OUT_DIR / "revision_analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
