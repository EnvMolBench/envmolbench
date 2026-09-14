"""Export complete standardized OLS tables for the revised SI."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1] / "revision_outputs"


def analyze(input_name, outcome, predictors, output_name):
    df = pd.read_csv(ROOT / input_name)
    values = df[[outcome, *predictors]].astype(float)
    z = (values - values.mean()) / values.std(ddof=1)
    y = z[outcome].to_numpy()
    x = z[predictors].to_numpy()
    design = np.column_stack([np.ones(len(z)), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ beta
    n, k = len(z), len(predictors)
    mse = residual @ residual / (n - k - 1)
    covariance = mse * np.linalg.inv(design.T @ design)
    se = np.sqrt(np.diag(covariance))
    t_value = beta / se
    p_value = 2 * stats.t.sf(np.abs(t_value), n - k - 1)
    vifs = [np.nan]
    for j in range(k):
        others = np.delete(x, j, axis=1)
        aux = np.column_stack([np.ones(n), others])
        fitted = aux @ np.linalg.lstsq(aux, x[:, j], rcond=None)[0]
        r2_aux = 1 - np.sum((x[:, j] - fitted) ** 2) / np.sum((x[:, j] - x[:, j].mean()) ** 2)
        vifs.append(1 / (1 - r2_aux))
    table = pd.DataFrame(
        {
            "predictor": ["intercept", *predictors],
            "beta": beta,
            "se": se,
            "t": t_value,
            "p": p_value,
            "vif": vifs,
        }
    )
    r2 = 1 - np.sum(residual**2) / np.sum((y - y.mean()) ** 2)
    adjusted = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    table.to_csv(ROOT / output_name, index=False)
    print(output_name)
    print(table.to_string(index=False))
    print(f"R2={r2:.9f}; adjusted_R2={adjusted:.9f}\n")


analyze(
    "classification_training_roughness.csv",
    "best_auc",
    ["nndr", "log_n", "scaffold_diversity", "class_imbalance"],
    "classification_standardized_ols.csv",
)
analyze(
    "regression_training_roughness.csv",
    "best_r2",
    ["mean_sali", "log_n", "scaffold_diversity"],
    "regression_standardized_ols.csv",
)
