"""Training-partition sensitivity analyses needed for revised SI figures."""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from scipy import stats

import roughness_core as core
from endpoint_aliases import raw_dataset_path
from run_training_roughness import exact_compute_nndr


OUT = Path(__file__).resolve().parents[1] / "revision_outputs"
OVERLAP = core.ROOT / "analysis" / "overlap_pharma"
RDLogger.DisableLog("rdApp.*")


def canonical(smiles):
    mol = Chem.MolFromSmiles(str(smiles).strip())
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else None


def mean_sali_from_normalized(fps, y):
    total, count = 0.0, 0
    for i in range(len(fps) - 1):
        similarities = np.asarray(
            DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]), dtype=float
        )
        keep = similarities < 1.0 - 1e-6
        total += float(np.sum(np.abs(y[i] - y[i + 1 :][keep]) / (1 - similarities[keep])))
        count += int(np.sum(keep))
    return total / count if count else np.nan


def excluded_classification():
    rows = []
    for name in ("Estrogen Receptor α", "neurotoxicity", "respiratory toxicity"):
        df = pd.read_csv(raw_dataset_path(name)).dropna(subset=["smiles", "label"]).reset_index(drop=True)
        train_idx, valid_idx, test_idx = core.scaffold_split(df)
        train = df.iloc[train_idx]
        value, sd, n_valid = exact_compute_nndr(train.smiles.tolist(), train.label.to_numpy())
        rows.append(
            {
                "dataset": name,
                "total_n": len(df),
                "train_n": len(train_idx),
                "valid_n": len(valid_idx),
                "test_n": len(test_idx),
                "training_nndr": value,
                "sampling_sd": sd,
                "n_valid_molecules": n_valid,
                "test_unique_classes": df.iloc[test_idx].label.nunique(),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "excluded_classification_training_nndr.csv", index=False)


def rank_normalization():
    performance = pd.read_csv(core.OLD_DIR / "reg_sali_results.csv")
    rows = []
    for record in performance.itertuples(index=False):
        df = pd.read_csv(raw_dataset_path(record.dataset)).dropna(subset=["smiles", "label"]).reset_index(drop=True)
        train_idx, _, _ = core.scaffold_split(df)
        train = df.iloc[train_idx]
        _, y, fps = core.valid_molecules(train.smiles.tolist(), train.label.to_numpy())
        y_rank = (stats.rankdata(y, method="average") - 1) / max(len(y) - 1, 1)
        value = mean_sali_from_normalized(fps, y_rank)
        rows.append(
            {
                "dataset": record.dataset,
                "rank_normalized_training_sali": value,
                "best_r2": record.best_r2,
                "train_n": len(train_idx),
            }
        )
    result = pd.DataFrame(rows)
    minmax = pd.read_csv(OUT / "regression_training_roughness.csv")[
        ["dataset", "mean_sali"]
    ]
    result = result.merge(minmax, on="dataset")
    result.to_csv(OUT / "regression_training_normalization_sensitivity.csv", index=False)
    summary = pd.DataFrame(
        [
            {
                "normalization": "min-max",
                "rho": stats.spearmanr(result.mean_sali, result.best_r2).statistic,
                "p": stats.spearmanr(result.mean_sali, result.best_r2).pvalue,
            },
            {
                "normalization": "rank",
                "rho": stats.spearmanr(result.rank_normalized_training_sali, result.best_r2).statistic,
                "p": stats.spearmanr(result.rank_normalized_training_sali, result.best_r2).pvalue,
            },
        ]
    )
    summary.to_csv(OUT / "regression_training_normalization_summary.csv", index=False)


def novel_subset():
    exact = set(pd.read_csv(OVERLAP / "exact_match_smiles.csv").smiles.dropna().astype(str))
    near = set(pd.read_csv(OVERLAP / "near_duplicate_smiles.csv").smiles.dropna().astype(str))
    overlap = exact | near
    outputs = []
    specs = [
        ("classification", pd.read_csv(core.OLD_DIR / "cls_nndr_results.csv")),
        ("regression", pd.read_csv(core.OLD_DIR / "reg_sali_results.csv")),
    ]
    for task, performance in specs:
        rows = []
        for record in performance.itertuples(index=False):
            df = pd.read_csv(raw_dataset_path(record.dataset)).dropna(subset=["smiles", "label"]).reset_index(drop=True)
            train_idx, _, _ = core.scaffold_split(df)
            train = df.iloc[train_idx].copy()
            train["canonical"] = train.smiles.map(canonical)
            novel = train[~train.canonical.isin(overlap)].copy()
            if task == "classification":
                value, sd, n_valid = exact_compute_nndr(novel.smiles.tolist(), novel.label.to_numpy())
                performance_value = record.best_auc
            else:
                value, sd, n_valid = core.compute_sali(novel.smiles.tolist(), novel.label.to_numpy())
                performance_value = record.best_r2
            rows.append(
                {
                    "dataset": record.dataset,
                    "task_type": task,
                    "training_n": len(train),
                    "novel_training_n": len(novel),
                    "novel_fraction": len(novel) / len(train),
                    "novel_training_roughness": value,
                    "sampling_sd": sd,
                    "performance": performance_value,
                }
            )
        result = pd.DataFrame(rows)
        result.to_csv(OUT / f"{task}_novel_training_roughness.csv", index=False)
        valid = result.dropna(subset=["novel_training_roughness", "performance"])
        corr = stats.spearmanr(valid.novel_training_roughness, valid.performance)
        outputs.append(
            {
                "task_type": task,
                "n_endpoints": len(valid),
                "rho": corr.statistic,
                "p": corr.pvalue,
                "mean_novel_training_fraction": valid.novel_fraction.mean(),
            }
        )
    pd.DataFrame(outputs).to_csv(OUT / "novel_training_roughness_summary.csv", index=False)


def subsampling_stability():
    rows = []
    for dataset, task in (("fup", "regression"), ("ames mutagenicity", "classification")):
        df = pd.read_csv(raw_dataset_path(dataset)).dropna(subset=["smiles", "label"]).reset_index(drop=True)
        train_idx, _, _ = core.scaffold_split(df)
        train = df.iloc[train_idx]
        _, y, fps = core.valid_molecules(train.smiles.tolist(), train.label.to_numpy())
        if task == "regression":
            y = (y - y.min()) / (y.max() - y.min())
        rng = np.random.RandomState(42)
        for sample_n in (100, 200, 500, 1000, 2000, 5000):
            if sample_n > len(y):
                continue
            values = []
            for _ in range(10):
                if task == "classification":
                    selected = []
                    for cls in sorted(np.unique(y)):
                        indices = np.where(y == cls)[0]
                        take = max(1, min(int(sample_n * len(indices) / len(y)), len(indices)))
                        selected.extend(rng.choice(indices, take, replace=False))
                    rng.shuffle(selected)
                    values.append(core.modi_disagreement([fps[i] for i in selected], y[selected]))
                else:
                    selected = rng.choice(len(y), sample_n, replace=False)
                    values.append(mean_sali_from_normalized([fps[i] for i in selected], y[selected]))
            rows.append(
                {
                    "dataset": dataset,
                    "task_type": task,
                    "sample_size_n": sample_n,
                    "metric_type": "NNDR" if task == "classification" else "SALI",
                    "mean_value": np.mean(values),
                    "std_value": np.std(values, ddof=0),
                    "cv_pct": np.std(values, ddof=0) / np.mean(values) * 100,
                    "repeats": 10,
                    "seed": 42,
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "training_subsampling_stability.csv", index=False)


def main():
    excluded_classification()
    rank_normalization()
    novel_subset()
    subsampling_stability()
    print("Additional training-partition sensitivity analyses completed.")


if __name__ == "__main__":
    main()
