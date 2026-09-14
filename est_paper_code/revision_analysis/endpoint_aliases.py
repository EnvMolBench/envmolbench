"""Compatibility entry point for historical endpoint aliases."""

from pathlib import Path

import roughness_core as analysis


def raw_dataset_path(dataset: str) -> Path:
    aliases = {
        "3hepatotoxicity": "hepatotoxicity",
        "hepatoxicity": "Hepatotoxicants",
    }
    return analysis.DATA_DIR / f"{aliases.get(dataset, dataset)}.csv"


analysis.raw_dataset_path = raw_dataset_path


if __name__ == "__main__":
    original_read_csv = analysis.pd.read_csv

    def read_csv_with_alias(path, *args, **kwargs):
        candidate = Path(path)
        if candidate.parent == analysis.DATA_DIR and not candidate.exists():
            candidate = raw_dataset_path(candidate.stem)
        return original_read_csv(candidate, *args, **kwargs)

    analysis.pd.read_csv = read_csv_with_alias
    analysis.main()
