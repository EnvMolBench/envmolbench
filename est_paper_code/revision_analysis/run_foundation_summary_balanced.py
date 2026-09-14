"""Use comparable within-task selection: top five classification + top five regression."""

import json
from pathlib import Path

import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision_outputs"
comparison = pd.read_csv(OUT / "foundation_vs_nonpretrained_training_roughness.csv")
top10 = pd.concat(
    [
        comparison[comparison.task_type.eq("Classification")].nlargest(5, "roughness"),
        comparison[comparison.task_type.eq("Regression")].nlargest(5, "roughness"),
    ],
    ignore_index=True,
)
test = stats.wilcoxon(top10.best_fm, top10.best_nonfm)
top10.to_csv(OUT / "foundation_balanced_top10.csv", index=False)

task_summary = comparison.groupby("task_type").agg(
    n=("dataset", "size"),
    wins=("fm_wins", "sum"),
    win_rate=("fm_wins", "mean"),
    mean_delta=("delta", "mean"),
)
summary = {
    "selection": "five highest training-roughness classification endpoints and five highest training-roughness regression endpoints",
    "n": int(len(comparison)),
    "wins": int(comparison.fm_wins.sum()),
    "win_rate": float(comparison.fm_wins.mean()),
    "top10_datasets": top10.dataset.tolist(),
    "top10_best_fm_mean": float(top10.best_fm.mean()),
    "top10_best_nonfm_mean": float(top10.best_nonfm.mean()),
    "top10_mean_delta": float(top10.delta.mean()),
    "top10_wilcoxon_statistic": float(test.statistic),
    "top10_wilcoxon_p": float(test.pvalue),
    "by_task": task_summary.reset_index().to_dict(orient="records"),
}
(OUT / "foundation_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(summary, indent=2, ensure_ascii=False))
