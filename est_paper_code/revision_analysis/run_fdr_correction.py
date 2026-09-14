"""Apply Benjamini-Hochberg correction to the 13 prespecified revision tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[1] / "revision_outputs"


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Return monotone Benjamini-Hochberg adjusted p-values."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0.0, 1.0)
    return result


def main() -> None:
    summary = json.loads((OUT / "revision_analysis_summary.json").read_text(encoding="utf-8"))
    ablation = pd.read_csv(OUT / "cliff_ablation_redesigned_summary.csv")

    def ablation_p(task: str, condition: str) -> float:
        row = ablation[
            ablation.task_type.eq(task) & ablation.condition.eq(condition)
        ].iloc[0]
        return float(row.wilcoxon_p)

    tests = [
        ("classification core Spearman", summary["classification"]["spearman_p"]),
        ("regression core Spearman", summary["regression"]["spearman_p"]),
        ("classification partial Spearman", summary["classification"]["partial_spearman"]["p"]),
        ("regression partial Spearman", summary["regression"]["partial_spearman"]["p"]),
        ("classification standardized OLS roughness", summary["classification"]["standardized_ols"]["roughness_p"]),
        ("regression standardized OLS roughness", summary["regression"]["standardized_ols"]["roughness_p"]),
        ("classification Condition A", ablation_p("classification", "condition_a_improvement")),
        ("classification Condition B", ablation_p("classification", "condition_b_improvement")),
        ("regression Condition A", ablation_p("regression", "condition_a_improvement")),
        ("regression Condition B", ablation_p("regression", "condition_b_improvement")),
        ("classification ECE roughness groups", summary["ece"]["mann_whitney_p"]),
        ("classification overlap exclusion", summary["classification"]["without_pfas_p"]),
        ("regression overlap exclusion", summary["regression"]["without_aero_bio_r_p"]),
    ]
    table = pd.DataFrame(tests, columns=["test", "p_value"])
    table["q_value_bh"] = benjamini_hochberg(table.p_value.to_numpy())
    table["significant_at_fdr_0.05"] = table.q_value_bh < 0.05
    table.to_csv(OUT / "fdr_13_test_family.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
