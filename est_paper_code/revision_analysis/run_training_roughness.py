"""Run the revision analysis with the notebook's exact NNDR subsampling."""

import numpy as np
from rdkit import Chem, DataStructs

import roughness_core as analysis
from endpoint_aliases import raw_dataset_path


def exact_compute_nndr(smiles, labels, max_samples=2000, n_repeats=10):
    rng = np.random.RandomState(analysis.SEED)
    fps, valid_labels = [], []
    generator = analysis.AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    for smi, label in zip(smiles, labels):
        try:
            mol = Chem.MolFromSmiles(str(smi).strip())
            if mol:
                fps.append(generator.GetFingerprint(mol))
                valid_labels.append(int(float(label)))
        except Exception:
            continue
    n = len(fps)
    classes = sorted(set(valid_labels))

    def subset_value(sub_fps, sub_labels):
        agreements = np.zeros(len(sub_fps), dtype=bool)
        for i, fp in enumerate(sub_fps):
            similarities = DataStructs.BulkTanimotoSimilarity(fp, sub_fps)
            similarities[i] = -1
            nearest = int(np.argmax(similarities))
            agreements[i] = sub_labels[i] == sub_labels[nearest]
        parts = []
        for cls in classes:
            indices = [j for j, value in enumerate(sub_labels) if value == cls]
            if indices:
                parts.append(float(agreements[indices].mean()))
        return 1.0 - float(np.mean(parts))

    if n <= max_samples:
        return subset_value(fps, valid_labels), 0.0, n

    label_array = np.asarray(valid_labels)
    values = []
    for _ in range(n_repeats):
        sampled = []
        for cls in classes:
            indices = np.where(label_array == cls)[0]
            n_sample = int(max_samples * (len(indices) / n))
            n_sample = max(1, min(n_sample, len(indices)))
            sampled.extend(rng.choice(indices, n_sample, replace=False))
        rng.shuffle(sampled)
        values.append(subset_value([fps[i] for i in sampled], [valid_labels[i] for i in sampled]))
    return float(np.mean(values)), float(np.std(values, ddof=0)), n


if __name__ == "__main__":
    original_read_csv = analysis.pd.read_csv

    def read_csv_with_alias(path, *args, **kwargs):
        candidate = analysis.Path(path)
        if candidate.parent == analysis.DATA_DIR and not candidate.exists():
            candidate = raw_dataset_path(candidate.stem)
        return original_read_csv(candidate, *args, **kwargs)

    analysis.pd.read_csv = read_csv_with_alias
    analysis.compute_nndr = exact_compute_nndr
    analysis.main()
