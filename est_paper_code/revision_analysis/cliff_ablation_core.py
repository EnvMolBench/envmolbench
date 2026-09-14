"""Leakage-controlled cliff ablation aligned with the benchmark 80/10/10 split.

Design:
* select the five roughest endpoints within each task from training-only roughness;
* reuse the benchmark's deterministic train/validation/test scaffold indices;
* define training cliffs from training data only;
* define test cliffs only for post-hoc error stratification against training neighbours;
* use one fixed label scaling for all regression conditions;
* report classification and regression separately.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from scipy import stats
from sklearn.metrics import (
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

# XGBoost is isolated in the workspace; numpy/pandas/scipy are already imported.
from xgboost import XGBClassifier, XGBRegressor  # noqa: E402

import roughness_core as core
from endpoint_aliases import raw_dataset_path


OUT = Path(__file__).resolve().parents[1] / "revision_outputs"
SEED = 42
N_ESTIMATORS = 2000
EARLY_STOPPING_ROUNDS = 50
REGRESSION_CLIFF_QUANTILE = 0.90
BOOTSTRAP_REPS = 10_000
RDLogger.DisableLog("rdApp.*")


def fingerprints(smiles):
    generator = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    fps, valid = [], []
    for idx, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi).strip())
        if mol is not None:
            fps.append(generator.GetFingerprint(mol))
            valid.append(idx)
    return fps, valid


def arrays(fps):
    result = np.zeros((len(fps), 2048), dtype=np.float32)
    for idx, fp in enumerate(fps):
        DataStructs.ConvertToNumpyArray(fp, result[idx])
    return result


def nearest_within(fps):
    neighbour = np.empty(len(fps), dtype=int)
    similarity = np.empty(len(fps), dtype=float)
    for idx, fp in enumerate(fps):
        values = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, fps), dtype=float)
        values[idx] = -1.0
        neighbour[idx] = int(np.argmax(values))
        similarity[idx] = float(values[neighbour[idx]])
    return neighbour, similarity


def nearest_cross(query_fps, reference_fps):
    neighbour = np.empty(len(query_fps), dtype=int)
    similarity = np.empty(len(query_fps), dtype=float)
    for idx, fp in enumerate(query_fps):
        values = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, reference_fps), dtype=float)
        neighbour[idx] = int(np.argmax(values))
        similarity[idx] = float(values[neighbour[idx]])
    return neighbour, similarity


def cliff_masks(task, train_fps, y_train, test_fps, y_test):
    train_nn, train_sim = nearest_within(train_fps)
    test_nn, test_sim = nearest_cross(test_fps, train_fps)
    if task == "classification":
        train_score = (y_train.astype(int) != y_train[train_nn].astype(int)).astype(float)
        test_score = (y_test.astype(int) != y_train[test_nn].astype(int)).astype(float)
        train_mask = train_score.astype(bool)
        test_mask = test_score.astype(bool)
        threshold = 1.0
    else:
        ymin, ymax = float(np.min(y_train)), float(np.max(y_train))
        scale = ymax - ymin
        if scale <= 0:
            raise ValueError("constant regression training labels")
        y_train_norm = (y_train - ymin) / scale
        y_test_norm = (y_test - ymin) / scale
        train_score = np.abs(y_train_norm - y_train_norm[train_nn]) / np.maximum(
            1.0 - train_sim, 1e-6
        )
        test_score = np.abs(y_test_norm - y_train_norm[test_nn]) / np.maximum(
            1.0 - test_sim, 1e-6
        )
        threshold = float(np.quantile(train_score, REGRESSION_CLIFF_QUANTILE))
        train_mask = train_score >= threshold
        test_mask = test_score >= threshold
    return train_mask, test_mask, train_score, test_score, train_sim, test_sim, threshold


def classifier():
    return XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
        eval_metric="logloss",
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    )


def regressor():
    return XGBRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
        eval_metric="rmse",
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    )


def safe_auc(y, probability):
    return float(roc_auc_score(y.astype(int), probability)) if np.unique(y).size == 2 else np.nan


def run_endpoint(dataset, task, roughness):
    df = pd.read_csv(raw_dataset_path(dataset)).dropna(subset=["smiles", "label"]).reset_index(drop=True)
    train_idx, valid_idx, test_idx = core.scaffold_split(df)
    partitions = [df.iloc[idx].reset_index(drop=True) for idx in (train_idx, valid_idx, test_idx)]
    prepared = []
    for part in partitions:
        fps, valid = fingerprints(part.smiles.tolist())
        prepared.append((part.iloc[valid].reset_index(drop=True), fps, arrays(fps)))
    (train, train_fps, x_train), (valid, valid_fps, x_valid), (test, test_fps, x_test) = prepared
    y_train = train.label.to_numpy(float)
    y_valid = valid.label.to_numpy(float)
    y_test = test.label.to_numpy(float)

    train_cliff, test_cliff, train_score, test_score, _, test_sim, threshold = cliff_masks(
        task, train_fps, y_train, test_fps, y_test
    )
    keep_train = ~train_cliff

    if task == "classification":
        base_model = classifier()
        base_model.fit(x_train, y_train.astype(int), eval_set=[(x_valid, y_valid.astype(int))], verbose=False)
        probability = base_model.predict_proba(x_test)[:, 1]
        baseline = safe_auc(y_test, probability)
        condition_a = safe_auc(y_test[~test_cliff], probability[~test_cliff])

        condition_b_model = classifier()
        condition_b_model.fit(
            x_train[keep_train],
            y_train[keep_train].astype(int),
            eval_set=[(x_valid, y_valid.astype(int))],
            verbose=False,
        )
        probability_b = condition_b_model.predict_proba(x_test)[:, 1]
        condition_b = safe_auc(y_test, probability_b)
        delta_a = condition_a - baseline
        delta_b = condition_b - baseline
        point_error = np.abs(y_test - probability)
        point_loss = -(
            y_test * np.log(np.clip(probability, 1e-12, 1 - 1e-12))
            + (1 - y_test) * np.log(np.clip(1 - probability, 1e-12, 1 - 1e-12))
        )
        metric = "AUC"
    else:
        y_mean = float(np.mean(y_train))
        y_sd = float(np.std(y_train, ddof=0))
        y_sd = y_sd if y_sd > 0 else 1.0
        y_train_z = (y_train - y_mean) / y_sd
        y_valid_z = (y_valid - y_mean) / y_sd
        y_test_z = (y_test - y_mean) / y_sd

        base_model = regressor()
        base_model.fit(x_train, y_train_z, eval_set=[(x_valid, y_valid_z)], verbose=False)
        prediction = base_model.predict(x_test)
        baseline = float(mean_squared_error(y_test_z, prediction, squared=False))
        condition_a = float(
            mean_squared_error(y_test_z[~test_cliff], prediction[~test_cliff], squared=False)
        )

        condition_b_model = regressor()
        condition_b_model.fit(
            x_train[keep_train],
            y_train_z[keep_train],
            eval_set=[(x_valid, y_valid_z)],
            verbose=False,
        )
        prediction_b = condition_b_model.predict(x_test)
        condition_b = float(mean_squared_error(y_test_z, prediction_b, squared=False))
        delta_a = baseline - condition_a
        delta_b = baseline - condition_b
        point_error = np.abs(y_test_z - prediction)
        point_loss = (y_test_z - prediction) ** 2
        probability = prediction
        probability_b = prediction_b
        metric = "standardized RMSE"

    prediction_rows = pd.DataFrame(
        {
            "dataset": dataset,
            "task_type": task,
            "test_row": np.arange(len(test)),
            "smiles": test.smiles,
            "y_true": y_test,
            "baseline_prediction": probability,
            "condition_b_prediction": probability_b,
            "is_test_cliff": test_cliff,
            "cliff_score": test_score,
            "max_training_tanimoto": test_sim,
            "absolute_error": point_error,
            "point_loss": point_loss,
        }
    )
    row = {
        "dataset": dataset,
        "task_type": task,
        "training_roughness": roughness,
        "metric": metric,
        "train_n": len(train),
        "valid_n": len(valid),
        "test_n": len(test),
        "train_cliff_n": int(train_cliff.sum()),
        "train_cliff_fraction": float(train_cliff.mean()),
        "test_cliff_n": int(test_cliff.sum()),
        "test_cliff_fraction": float(test_cliff.mean()),
        "regression_cliff_threshold": threshold if task == "regression" else np.nan,
        "baseline": baseline,
        "condition_a_noncliff_test": condition_a,
        "condition_b_noncliff_training": condition_b,
        "condition_a_improvement": delta_a,
        "condition_b_improvement": delta_b,
        "baseline_cliff_mean_absolute_error": float(np.mean(point_error[test_cliff]))
        if test_cliff.any()
        else np.nan,
        "baseline_noncliff_mean_absolute_error": float(np.mean(point_error[~test_cliff]))
        if (~test_cliff).any()
        else np.nan,
        "baseline_cliff_mean_point_loss": float(np.mean(point_loss[test_cliff]))
        if test_cliff.any()
        else np.nan,
        "baseline_noncliff_mean_point_loss": float(np.mean(point_loss[~test_cliff]))
        if (~test_cliff).any()
        else np.nan,
        "baseline_best_iteration": int(base_model.best_iteration),
        "condition_b_best_iteration": int(condition_b_model.best_iteration),
    }
    return row, prediction_rows


def bootstrap_mean(values, seed=SEED):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_REPS)
    for idx in range(BOOTSTRAP_REPS):
        means[idx] = rng.choice(values, len(values), replace=True).mean()
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(results):
    rows = []
    for task in ("classification", "regression"):
        subset = results[results.task_type == task]
        for condition in ("condition_a_improvement", "condition_b_improvement"):
            values = subset[condition].dropna().to_numpy(float)
            mean, lo, hi = bootstrap_mean(values)
            wilcoxon = stats.wilcoxon(values) if len(values) >= 2 and np.any(values != 0) else None
            rows.append(
                {
                    "task_type": task,
                    "condition": condition,
                    "n_endpoints": len(values),
                    "mean_improvement": mean,
                    "median_improvement": float(np.median(values)),
                    "bootstrap_95_ci_low": lo,
                    "bootstrap_95_ci_high": hi,
                    "wilcoxon_statistic": float(wilcoxon.statistic) if wilcoxon else np.nan,
                    "wilcoxon_p": float(wilcoxon.pvalue) if wilcoxon else np.nan,
                }
            )
    return pd.DataFrame(rows)


def main():
    cls = pd.read_csv(OUT / "classification_training_roughness.csv").nlargest(5, "nndr")
    reg = pd.read_csv(OUT / "regression_training_roughness.csv").nlargest(5, "mean_sali")
    selected = pd.concat(
        [
            cls[["dataset", "nndr"]].rename(columns={"nndr": "roughness"}).assign(task_type="classification"),
            reg[["dataset", "mean_sali"]]
            .rename(columns={"mean_sali": "roughness"})
            .assign(task_type="regression"),
        ],
        ignore_index=True,
    )
    selected.to_csv(OUT / "cliff_ablation_redesigned_selected_endpoints.csv", index=False)
    endpoint_rows, prediction_frames = [], []
    for record in selected.itertuples(index=False):
        row, predictions = run_endpoint(record.dataset, record.task_type, record.roughness)
        endpoint_rows.append(row)
        prediction_frames.append(predictions)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    results = pd.DataFrame(endpoint_rows)
    results.to_csv(OUT / "cliff_ablation_redesigned_endpoint_results.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        OUT / "cliff_ablation_redesigned_test_predictions.csv", index=False
    )
    summary = summarize(results)
    summary.to_csv(OUT / "cliff_ablation_redesigned_summary.csv", index=False)
    metadata = {
        "split": "benchmark deterministic Bemis-Murcko 80/10/10",
        "selection": "top five training-only roughness endpoints within each task",
        "classification_cliff": "nearest training-neighbour label disagreement",
        "regression_cliff": "nearest-neighbour SALI >= training 90th percentile",
        "condition_a": "unchanged baseline model evaluated after post-hoc removal of test cliffs",
        "condition_b": "retrain after removing training cliffs defined from training data only",
        "xgboost_version": "2.1.4",
        "seed": SEED,
    }
    (OUT / "cliff_ablation_redesigned_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
