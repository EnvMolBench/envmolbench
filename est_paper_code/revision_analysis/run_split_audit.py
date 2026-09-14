"""Audit realized scaffold split sizes and class composition for all endpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from roughness_core import scaffold_split


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_raw" / "datasets"
OUT = ROOT / "revision_outputs"


def scaffold_count(smiles) -> int:
    values = set()
    for value in smiles:
        mol = Chem.MolFromSmiles(str(value))
        if mol is not None:
            values.add(MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "")
    return len(values)


def main() -> None:
    cls = pd.read_csv(OUT / "classification_training_roughness.csv")[["dataset"]]
    excluded = pd.read_csv(OUT / "excluded_classification_training_nndr.csv")[["dataset"]]
    reg = pd.read_csv(OUT / "regression_training_roughness.csv")[["dataset"]]
    tasks = [(name, "classification") for name in pd.concat([cls, excluded]).dataset]
    tasks += [(name, "regression") for name in reg.dataset]
    rows = []
    for dataset, task_type in tasks:
        source_name = {
            "3hepatotoxicity": "hepatotoxicity",
            "hepatoxicity": "Hepatotoxicants",
        }.get(dataset, dataset)
        frame = pd.read_csv(DATA / f"{source_name}.csv").dropna(subset=["smiles", "label"])
        frame = frame.reset_index(drop=True)
        train, valid, test = scaffold_split(frame)
        row = {
            "dataset": dataset,
            "task_type": task_type,
            "total_n": len(frame),
            "train_n": len(train),
            "valid_n": len(valid),
            "test_n": len(test),
            "train_fraction": len(train) / len(frame),
            "valid_fraction": len(valid) / len(frame),
            "test_fraction": len(test) / len(frame),
            "train_scaffolds": scaffold_count(frame.iloc[train].smiles),
            "valid_scaffolds": scaffold_count(frame.iloc[valid].smiles),
            "test_scaffolds": scaffold_count(frame.iloc[test].smiles),
        }
        if task_type == "classification":
            for split_name, indices in (("train", train), ("valid", valid), ("test", test)):
                labels = frame.iloc[indices].label.to_numpy()
                unique, counts = np.unique(labels, return_counts=True)
                row[f"{split_name}_n_classes"] = len(unique)
                row[f"{split_name}_minority_fraction"] = (
                    float(counts.min() / counts.sum()) if len(counts) else np.nan
                )
            row["scaffold_auc_eligible"] = row["test_n_classes"] >= 2
        rows.append(row)
    audit = pd.DataFrame(rows).sort_values(["task_type", "dataset"])
    audit.to_csv(OUT / "scaffold_split_balance_audit.csv", index=False)
    summary = pd.DataFrame(
        [{
            "n_endpoints": len(audit),
            "train_fraction_min": audit.train_fraction.min(),
            "train_fraction_max": audit.train_fraction.max(),
            "valid_fraction_min": audit.valid_fraction.min(),
            "valid_fraction_max": audit.valid_fraction.max(),
            "test_fraction_min": audit.test_fraction.min(),
            "test_fraction_max": audit.test_fraction.max(),
            "classification_class_pure_test_n": int((audit.test_n_classes < 2).sum()),
        }]
    )
    summary.to_csv(OUT / "scaffold_split_balance_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
