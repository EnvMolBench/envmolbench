"""Recompute method-family sensitivity over training-roughness percentiles."""

from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[1] / "revision_outputs"
top3 = pd.read_csv(OUT / "method_ranking_top3_by_endpoint.csv")
rows = []
for task_type, task in top3.groupby("task_type"):
    endpoint_values = task.groupby("dataset", as_index=False).roughness.first()
    for percentile in (40, 45, 50, 55, 60):
        threshold = float(np.percentile(endpoint_values.roughness, percentile))
        groups = endpoint_values.assign(
            group=np.where(endpoint_values.roughness <= threshold, "low", "high")
        )
        merged = task.drop(columns="group").merge(groups[["dataset", "group"]], on="dataset")
        for group, frame in merged.groupby("group"):
            n_endpoints = frame.dataset.nunique()
            for family, family_frame in frame.groupby("family"):
                datasets_with_family = family_frame.dataset.nunique()
                rows.append(
                    {
                        "task_type": task_type,
                        "threshold_percentile": percentile,
                        "threshold_value": threshold,
                        "group": group,
                        "model_family": family,
                        "datasets_with_top3_family": datasets_with_family,
                        "endpoint_frequency_pct": 100 * datasets_with_family / n_endpoints,
                        "top3_slots": len(family_frame),
                        "top3_slot_frequency_pct": 100 * len(family_frame) / (3 * n_endpoints),
                        "n_datasets": n_endpoints,
                    }
                )
pd.DataFrame(rows).to_csv(OUT / "threshold_sensitivity_training.csv", index=False)
print("Created threshold_sensitivity_training.csv")
