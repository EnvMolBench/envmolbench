"""Add validation/test class-purity counts to the scaffold split audit summary."""

from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parents[1] / "revision_outputs"
audit = pd.read_csv(OUT / "scaffold_split_balance_audit.csv")
classification = audit[audit.task_type.eq("classification")]
summary = pd.DataFrame(
    [{
        "n_endpoints": len(audit),
        "train_fraction_min": audit.train_fraction.min(),
        "train_fraction_max": audit.train_fraction.max(),
        "valid_fraction_min": audit.valid_fraction.min(),
        "valid_fraction_max": audit.valid_fraction.max(),
        "test_fraction_min": audit.test_fraction.min(),
        "test_fraction_max": audit.test_fraction.max(),
        "classification_class_pure_validation_n": int(
            classification.valid_n_classes.lt(2).sum()
        ),
        "classification_class_pure_test_n": int(classification.test_n_classes.lt(2).sum()),
        "classification_class_pure_validation_or_test_n": int(
            (classification.valid_n_classes.lt(2) | classification.test_n_classes.lt(2)).sum()
        ),
    }]
)
summary.to_csv(OUT / "scaffold_split_balance_summary.csv", index=False)
print(summary.to_string(index=False))
