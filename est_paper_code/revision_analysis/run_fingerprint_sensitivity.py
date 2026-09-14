"""Recompute fingerprint-sensitivity analyses on scaffold-training partitions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, MACCSkeys
from scipy import stats

import roughness_core as core
from endpoint_aliases import raw_dataset_path


OUT = Path(__file__).resolve().parents[1] / "revision_outputs"
FP_TYPES = ("ecfp4", "maccs", "rdkit_topo", "atompair")
RDLogger.DisableLog("rdApp.*")


def fingerprint(mol, fp_type):
    if fp_type == "ecfp4":
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    if fp_type == "maccs":
        return MACCSkeys.GenMACCSKeys(mol)
    if fp_type == "rdkit_topo":
        return Chem.RDKFingerprint(mol, fpSize=2048)
    if fp_type == "atompair":
        return AllChem.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=2048)
    raise ValueError(fp_type)


def parse(smiles, labels, fp_type, classification):
    fps, ys = [], []
    for smi, label in zip(smiles, labels):
        try:
            mol = Chem.MolFromSmiles(str(smi).strip())
            if mol:
                fps.append(fingerprint(mol, fp_type))
                ys.append(int(float(label)) if classification else float(label))
        except Exception:
            continue
    return fps, np.asarray(ys)


def nndr(smiles, labels, fp_type, max_samples=2000, repeats=10):
    fps, ys = parse(smiles, labels, fp_type, True)
    classes = sorted(set(ys.tolist()))

    def value(sub_fps, sub_y):
        agree = np.zeros(len(sub_fps), dtype=bool)
        for i, fp in enumerate(sub_fps):
            similarities = DataStructs.BulkTanimotoSimilarity(fp, sub_fps)
            similarities[i] = -1
            nearest = int(np.argmax(similarities))
            agree[i] = sub_y[i] == sub_y[nearest]
        return 1.0 - float(
            np.mean([agree[np.asarray(sub_y) == cls].mean() for cls in classes])
        )

    if len(fps) <= max_samples:
        return value(fps, ys)
    rng = np.random.RandomState(42)
    values = []
    for _ in range(repeats):
        sampled = []
        for cls in classes:
            indices = np.where(ys == cls)[0]
            take = int(max_samples * (len(indices) / len(ys)))
            take = max(1, min(take, len(indices)))
            sampled.extend(rng.choice(indices, take, replace=False))
        rng.shuffle(sampled)
        values.append(value([fps[i] for i in sampled], ys[sampled]))
    return float(np.mean(values))


def sali(smiles, labels, fp_type):
    """Exact all-pair mean; equivalent to the source notebook for n < 50,000."""
    fps, y = parse(smiles, labels, fp_type, False)
    y = (y - y.min()) / (y.max() - y.min())
    total, count = 0.0, 0
    for i in range(len(fps) - 1):
        similarities = np.asarray(
            DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]), dtype=float
        )
        keep = similarities < 1.0 - 1e-6
        total += float(np.sum(np.abs(y[i] - y[i + 1 :][keep]) / (1.0 - similarities[keep])))
        count += int(np.sum(keep))
    return total / count


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cls_perf = pd.read_csv(core.OLD_DIR / "cls_nndr_results.csv")
    reg_perf = pd.read_csv(core.OLD_DIR / "reg_sali_results.csv")
    rows = []
    for task, performance in (("classification", cls_perf), ("regression", reg_perf)):
        performance_column = "best_auc" if task == "classification" else "best_r2"
        for _, record in performance.iterrows():
            name = str(record["dataset"])
            df = pd.read_csv(raw_dataset_path(name)).dropna(subset=["smiles", "label"]).reset_index(drop=True)
            train_idx, _, _ = core.scaffold_split(df)
            train = df.iloc[train_idx]
            for fp_type in FP_TYPES:
                if task == "classification":
                    roughness = nndr(train["smiles"], train["label"], fp_type)
                else:
                    roughness = sali(train["smiles"], train["label"], fp_type)
                rows.append(
                    {
                        "dataset": name,
                        "task_type": task,
                        "fingerprint": fp_type,
                        "roughness": roughness,
                        "performance": float(record[performance_column]),
                        "train_n": len(train),
                    }
                )
                print(f"{task} {name} {fp_type}: {roughness:.6f}", flush=True)

    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "fingerprint_sensitivity_training_detail.csv", index=False)
    summary_rows = []
    for fp_type in FP_TYPES:
        item = {"fingerprint": fp_type}
        for task in ("classification", "regression"):
            subset = detail[(detail["fingerprint"] == fp_type) & (detail["task_type"] == task)]
            result = stats.spearmanr(subset["roughness"], subset["performance"])
            prefix = "cls" if task == "classification" else "reg"
            item[f"rho_{prefix}"] = float(result.statistic)
            item[f"p_{prefix}"] = float(result.pvalue)
            item[f"n_{prefix}"] = int(len(subset))
        summary_rows.append(item)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "fingerprint_sensitivity_training_summary.csv", index=False)
    ranges = {
        "classification_rho_range": [float(summary.rho_cls.min()), float(summary.rho_cls.max())],
        "regression_rho_range": [float(summary.rho_reg.min()), float(summary.rho_reg.max())],
    }
    (OUT / "fingerprint_sensitivity_training_summary.json").write_text(
        json.dumps({"results": summary_rows, "ranges": ranges}, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(ranges, indent=2))


if __name__ == "__main__":
    main()
