"""Final cliff-ablation entry point with identical fingerprints excluded for SALI."""

import numpy as np
from rdkit import DataStructs
from sklearn.metrics import mean_squared_error as sklearn_mse

import cliff_ablation_core as analysis


def compatible_mse(y_true, y_pred, squared=True, **kwargs):
    value = sklearn_mse(y_true, y_pred, **kwargs)
    return value if squared else np.sqrt(value)


def nearest_nonidentical_within(fps):
    neighbour = np.empty(len(fps), dtype=int)
    similarity = np.empty(len(fps), dtype=float)
    for idx, fp in enumerate(fps):
        values = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, fps), dtype=float)
        values[idx] = -1.0
        values[values >= 1.0 - 1e-6] = -1.0
        if np.max(values) < 0:
            neighbour[idx], similarity[idx] = idx, np.nan
        else:
            neighbour[idx] = int(np.argmax(values))
            similarity[idx] = float(values[neighbour[idx]])
    return neighbour, similarity


def nearest_nonidentical_cross(query_fps, reference_fps):
    neighbour = np.empty(len(query_fps), dtype=int)
    similarity = np.empty(len(query_fps), dtype=float)
    for idx, fp in enumerate(query_fps):
        values = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, reference_fps), dtype=float)
        values[values >= 1.0 - 1e-6] = -1.0
        if np.max(values) < 0:
            neighbour[idx], similarity[idx] = 0, np.nan
        else:
            neighbour[idx] = int(np.argmax(values))
            similarity[idx] = float(values[neighbour[idx]])
    return neighbour, similarity


def corrected_cliff_masks(task, train_fps, y_train, test_fps, y_test):
    if task == "classification":
        train_nn, train_sim = analysis.nearest_within(train_fps)
        test_nn, test_sim = analysis.nearest_cross(test_fps, train_fps)
        train_score = (y_train.astype(int) != y_train[train_nn].astype(int)).astype(float)
        test_score = (y_test.astype(int) != y_train[test_nn].astype(int)).astype(float)
        return (
            train_score.astype(bool),
            test_score.astype(bool),
            train_score,
            test_score,
            train_sim,
            test_sim,
            1.0,
        )

    train_nn, train_sim = nearest_nonidentical_within(train_fps)
    test_nn, test_sim = nearest_nonidentical_cross(test_fps, train_fps)
    ymin, ymax = float(np.min(y_train)), float(np.max(y_train))
    scale = ymax - ymin
    y_train_norm = (y_train - ymin) / scale
    y_test_norm = (y_test - ymin) / scale
    train_score = np.full(len(y_train), np.nan, dtype=float)
    test_score = np.full(len(y_test), np.nan, dtype=float)
    valid_train = np.isfinite(train_sim)
    valid_test = np.isfinite(test_sim)
    train_score[valid_train] = np.abs(
        y_train_norm[valid_train] - y_train_norm[train_nn[valid_train]]
    ) / (1.0 - train_sim[valid_train])
    test_score[valid_test] = np.abs(
        y_test_norm[valid_test] - y_train_norm[test_nn[valid_test]]
    ) / (1.0 - test_sim[valid_test])
    threshold = float(np.nanquantile(train_score, analysis.REGRESSION_CLIFF_QUANTILE))
    train_mask = np.isfinite(train_score) & (train_score >= threshold)
    test_mask = np.isfinite(test_score) & (test_score >= threshold)
    return train_mask, test_mask, train_score, test_score, train_sim, test_sim, threshold


analysis.mean_squared_error = compatible_mse
analysis.cliff_masks = corrected_cliff_masks


if __name__ == "__main__":
    analysis.main()
