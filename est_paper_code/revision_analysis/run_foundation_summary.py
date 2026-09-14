"""Re-aggregate foundation-model comparisons using corrected metric fields."""

import json
from pathlib import Path

import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT
OUT = ROOT / "revision_outputs"
FM_MODELS = {"Uni-Mol", "ChemBERTa", "Chemprop"}


def key(name):
    aliases = {
        "3hepatotoxicity": "hepatotoxicity",
        "hepatoxicity": "hepatotoxicants",
    }
    value = str(name).strip().casefold()
    return aliases.get(value, value)


def metric(item):
    metrics = item.get("metrics", {})
    if item.get("task_type") == "Classification":
        for name in ("AUC_ROC", "ROC-AUC", "AUC-ROC", "TEST_AUC_ROC", "AUC", "TEST_AUC"):
            if name in metrics:
                return float(metrics[name])
    else:
        for name in ("R2", "TEST_R2"):
            if name in metrics:
                return float(metrics[name])
    return None


def main():
    raw = json.loads(
        (CODE / "data_raw" / "data" / "combined_benchmarks.json").read_text(encoding="utf-8")
    )
    rows = []
    for item in raw:
        value = metric(item)
        if value is None or str(item.get("split_type", "")).casefold() != "scaffold":
            continue
        rows.append(
            {
                "dataset": str(item.get("dataset", "")).strip(),
                "key": key(item.get("dataset", "")),
                "task_type": item.get("task_type"),
                "model": item.get("model"),
                "score": value,
                "is_fm": item.get("model") in FM_MODELS,
            }
        )
    scores = pd.DataFrame(rows)
    rough_cls = pd.read_csv(OUT / "classification_training_roughness.csv").rename(columns={"nndr": "roughness"})
    rough_reg = pd.read_csv(OUT / "regression_training_roughness.csv").rename(columns={"mean_sali": "roughness"})
    rough_cls["task_type"] = "Classification"
    rough_reg["task_type"] = "Regression"
    rough = pd.concat([rough_cls, rough_reg], ignore_index=True)
    rough["key"] = rough["dataset"].map(key)

    fm = scores[scores.is_fm].groupby(["key", "task_type"], as_index=False).score.max()
    fm = fm.rename(columns={"score": "best_fm"})
    baseline = scores[~scores.is_fm].groupby(["key", "task_type"], as_index=False).score.max()
    baseline = baseline.rename(columns={"score": "best_nonfm"})
    comparison = fm.merge(baseline, on=["key", "task_type"], how="inner")
    comparison = comparison.merge(
        rough[["key", "dataset", "task_type", "roughness"]],
        on=["key", "task_type"],
        how="inner",
    )
    comparison["fm_wins"] = comparison.best_fm > comparison.best_nonfm
    comparison["delta"] = comparison.best_fm - comparison.best_nonfm
    comparison.to_csv(OUT / "foundation_vs_nonpretrained_training_roughness.csv", index=False)

    top10 = comparison.nlargest(10, "roughness").copy()
    wilcoxon = stats.wilcoxon(top10.best_fm, top10.best_nonfm)
    task_summary = comparison.groupby("task_type").agg(
        n=("dataset", "size"),
        wins=("fm_wins", "sum"),
        win_rate=("fm_wins", "mean"),
        mean_delta=("delta", "mean"),
    )
    overall = {
        "n": int(len(comparison)),
        "wins": int(comparison.fm_wins.sum()),
        "win_rate": float(comparison.fm_wins.mean()),
        "top10_datasets": top10.dataset.tolist(),
        "top10_best_fm_mean": float(top10.best_fm.mean()),
        "top10_best_nonfm_mean": float(top10.best_nonfm.mean()),
        "top10_mean_delta": float(top10.delta.mean()),
        "top10_wilcoxon_statistic": float(wilcoxon.statistic),
        "top10_wilcoxon_p": float(wilcoxon.pvalue),
        "by_task": task_summary.reset_index().to_dict(orient="records"),
    }
    (OUT / "foundation_summary.json").write_text(
        json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(comparison.to_string(index=False))
    print(json.dumps(overall, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
