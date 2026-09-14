"""Recompute roughness-stratified method rankings from training-only roughness."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT
OUT = ROOT / "revision_outputs"


def endpoint_key(name: str) -> str:
    value = str(name).strip().casefold()
    return {
        "3hepatotoxicity": "hepatotoxicity",
        "hepatoxicity": "hepatotoxicants",
    }.get(value, value)


def score_of(item: dict) -> float | None:
    metrics = item.get("metrics", {})
    if item.get("task_type") == "Classification":
        keys = ("AUC_ROC", "ROC-AUC", "AUC-ROC", "TEST_AUC_ROC", "AUC", "TEST_AUC")
    else:
        keys = ("R2", "TEST_R2")
    for key in keys:
        if key in metrics:
            return float(metrics[key])
    return None


def display_method(model: str, feature: str) -> str:
    model = {"Random Forest (RF)": "RF"}.get(model, model)
    feature = {"B-MF(ECFP)": "ECFP"}.get(feature, feature)
    return f"{model}+{feature}"


def method_family(model: str, feature: str) -> str:
    if model in {"Uni-Mol", "ChemBERTa", "Chemprop"}:
        return "pretrained"
    if feature in {"B-MF(ECFP)", "C-MF", "MACCS"}:
        return "fingerprint"
    if feature == "MD" and model in {"Random Forest (RF)", "XGBoost", "CatBoost"}:
        return "tree_plus_mordred"
    if feature == "MD" and model in {"Ridge", "Lasso", "Logistic Regression"}:
        return "linear_plus_mordred"
    if model in {"GCN", "MPNN", "ResNet18"}:
        return "nonpretrained_deep"
    return "other"


def main() -> None:
    raw = json.loads(
        (CODE / "data_raw" / "data" / "combined_benchmarks.json").read_text(encoding="utf-8")
    )
    rows = []
    for item in raw:
        score = score_of(item)
        if score is None or str(item.get("split_type", "")).casefold() != "scaffold":
            continue
        rows.append(
            {
                "key": endpoint_key(item["dataset"]),
                "dataset": item["dataset"],
                "task_type": item["task_type"],
                "model": item["model"],
                "feature": item["featurization_type"],
                "score": score,
            }
        )
    scores = pd.DataFrame(rows)

    top_rows = []
    combo_rows = []
    family_rows = []
    for task_type, filename, metric in (
        ("Classification", "classification_training_roughness.csv", "nndr"),
        ("Regression", "regression_training_roughness.csv", "mean_sali"),
    ):
        roughness = pd.read_csv(OUT / filename)
        roughness["key"] = roughness.dataset.map(endpoint_key)
        median = float(roughness[metric].median())
        roughness["group"] = roughness[metric].le(median).map({True: "low", False: "high"})

        subset = scores[scores.task_type.eq(task_type)].merge(
            roughness[["key", metric, "group"]], on="key", how="inner"
        )
        expected = len(roughness)
        observed = subset.key.nunique()
        if observed != expected:
            raise RuntimeError(f"{task_type}: matched {observed}/{expected} endpoints")

        for endpoint, frame in subset.groupby("key"):
            selected = frame.nlargest(3, "score")
            for rank, row in enumerate(selected.itertuples(index=False), start=1):
                top_rows.append(
                    {
                        "task_type": task_type.casefold(),
                        "dataset": row.dataset,
                        "roughness": getattr(row, metric),
                        "group": row.group,
                        "rank": rank,
                        "model": row.model,
                        "feature": row.feature,
                        "method": display_method(row.model, row.feature),
                        "family": method_family(row.model, row.feature),
                        "score": row.score,
                    }
                )

        task_top = pd.DataFrame(top_rows)
        task_top = task_top[task_top.task_type.eq(task_type.casefold())]
        for group, frame in task_top.groupby("group"):
            n_endpoints = frame.dataset.nunique()
            counts = Counter(frame.method)
            for method_name, count in counts.most_common():
                combo_rows.append(
                    {
                        "task_type": task_type.casefold(),
                        "threshold_metric": metric,
                        "threshold_median": median,
                        "group": group,
                        "n_endpoints": n_endpoints,
                        "method": method_name,
                        "top3_count": count,
                        "top3_frequency_pct": 100.0 * count / n_endpoints,
                    }
                )
            for family, family_frame in frame.groupby("family"):
                datasets_with_family = family_frame.dataset.nunique()
                family_rows.append(
                    {
                        "task_type": task_type.casefold(),
                        "threshold_metric": metric,
                        "threshold_median": median,
                        "group": group,
                        "n_endpoints": n_endpoints,
                        "family": family,
                        "datasets_with_top3_family": datasets_with_family,
                        "endpoint_frequency_pct": 100.0 * datasets_with_family / n_endpoints,
                        "top3_slots": len(family_frame),
                        "top3_slot_frequency_pct": 100.0 * len(family_frame) / (3 * n_endpoints),
                    }
                )

    pd.DataFrame(top_rows).to_csv(OUT / "method_ranking_top3_by_endpoint.csv", index=False)
    pd.DataFrame(combo_rows).to_csv(OUT / "method_ranking_by_training_roughness.csv", index=False)
    pd.DataFrame(family_rows).to_csv(
        OUT / "method_family_by_training_roughness.csv", index=False
    )
    print("Recomputed training-roughness method rankings.")


if __name__ == "__main__":
    main()
