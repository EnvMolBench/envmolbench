# mypackage/objective.py
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Type, Any
from hyperopt import STATUS_OK, STATUS_FAIL
import gc
from sklearn.metrics import log_loss, root_mean_squared_error

from .utils import prepare_and_clean_hyperparameters, append_to_csv,apply_feature_scaling

from .feature_engineering import (
    _generate_dynamic_features_on_cpu,
    remove_all_zero_columns,
    _filter_and_remap_indices,
    process_descriptors_numpy_modified,
    verify_correlation_threshold
)
from .config import get_feature_generator_map, INTEGER_HYPERPARAMS, DEFAULT_EARLY_STOPPING_ROUNDS,DEFAULT_N_ESTIMATORS_FOR_EARLY_STOPPING
from .model_wrapper import ModelWrapper

logger = logging.getLogger(__name__)
ITERATION = 0

def _single_fold_train_and_eval(
    params: Dict,
    model_class: Type,
    fp_func_name: str,
    X_cpu: np.ndarray,
    y_cpu: np.ndarray,
    split_indices: Tuple[List[int], List[int], List[int]],
    task_type: str,
    use_early_stopping: bool, # 【核心修改点】接收明确的指令
) -> float:
    train_inds, val_inds, _ = split_indices
    model_name = model_class.__name__
    
    cleaned_params, scaler_type = prepare_and_clean_hyperparameters(
        params, model_name, fp_func_name, INTEGER_HYPERPARAMS
    )
    if cleaned_params is None: raise ValueError("参数不合理")
    
    is_boosted_tree = model_name.startswith(('XGB', 'CatBoost'))
    
    # 【核心修改点】根据指令强制处理迭代次数
    if is_boosted_tree:
        if use_early_stopping:
            # 模式一：强制早停 -> 覆盖迭代次数为大值，并添加早停参数
            logger.debug(f"强制早停模式：覆盖 n_estimators/iterations 为 {DEFAULT_N_ESTIMATORS_FOR_EARLY_STOPPING}")
            if model_name.startswith('XGB'):
                cleaned_params['n_estimators'] = DEFAULT_N_ESTIMATORS_FOR_EARLY_STOPPING
                cleaned_params['early_stopping_rounds'] = DEFAULT_EARLY_STOPPING_ROUNDS
            elif model_name.startswith('CatBoost'):
                cleaned_params['iterations'] = DEFAULT_N_ESTIMATORS_FOR_EARLY_STOPPING
                cleaned_params.pop('n_estimators', None) # 避免 CatBoost 参数冲突
        else:
            # 模式二：CV模式 -> 使用搜索空间里给定的迭代次数
            logger.debug(f"CV模式：使用搜索空间中的迭代次数: {cleaned_params.get('n_estimators') or cleaned_params.get('iterations')}")
            if model_name.startswith('CatBoost') and 'n_estimators' in cleaned_params:
                cleaned_params['iterations'] = cleaned_params.pop('n_estimators')
    # --- 2. 数据处理 ---

    # 步骤 2.1: 统一进行数据切分
    X_train_raw, y_train = X_cpu[train_inds], y_cpu[train_inds]
    X_val_raw, y_val = X_cpu[val_inds], y_cpu[val_inds]

    X_train_processed = X_train_raw
    X_val_processed = X_val_raw

    # 步骤 2.2: (条件性) 特征选择 - 先于缩放
    if fp_func_name == 'Molecular_Descriptors':
        logger.info("对分子描述符进行特征选择 (在缩放前)...")
        # 在原始训练数据上执行特征选择
        processed_result = process_descriptors_numpy_modified(
            X_train_raw,
            correlation_threshold=0.8,
            variance_threshold=0.0  # 固定为0
        )
        
        if processed_result is None:
            logger.error("描述符处理后为空，此轮评估失败。")
            return None

        # X_train_processed 是经过选择后的数据
        # keep_column 是要保留的列的索引
        X_train_processed, keep_column = processed_result
        verify_correlation_threshold(X_train_processed, 0.8)
        # 将相同的列选择应用到原始验证集上
        X_val_processed = X_val_raw[:, keep_column]
        
        logger.info(f"特征选择后，训练集形状: {X_train_processed.shape}, 验证集形状: {X_val_processed.shape}")

    # 步骤 2.3: (统一) 特征缩放 - 后于选择
    # Scaler 在经过(或未经过)选择的训练集上 fit，然后 transform 两个子集
    X_train, X_val, _, _ = apply_feature_scaling(
        X_train_processed, X_val_processed, None, scaler_type
    )
    wrapper = ModelWrapper(model_name, task_type=task_type)
    wrapper.set_params(cleaned_params)

    fit_params = {}
    # 【核心修改点】根据指令决定是否设置 eval_set
    if use_early_stopping and is_boosted_tree:
        fit_params['eval_set'] = [(X_val, y_val)]
        if model_name.startswith("CatBoost"):
            # CatBoost 的 early_stopping_rounds 在 fit 中设置
            fit_params['early_stopping_rounds'] = DEFAULT_EARLY_STOPPING_ROUNDS
        fit_params['verbose'] = False

    wrapper.fit(X_train, y_train, fit_params=fit_params)

    if task_type == 'regression':
        y_pred = wrapper.predict(X_val)
        loss = float(root_mean_squared_error(y_val, y_pred))
    else: # 分类
        y_pred_proba = wrapper.predict_proba(X_val)
        if y_pred_proba is None:
            raise ValueError(f"模型 {model_name} 不支持概率预测。")
        scores = y_pred_proba[:, 1]
        loss = log_loss(y_val.astype(np.int32), scores.astype(np.float64))

    return loss

def hyperopt_objective(
    params_raw: Dict,
    # --- 【核心修改点】简化后的参数，直接接收划分结果 ---
    model_class: Type,
    smiles_series_cpu: pd.Series,
    y_all_labels_cpu: np.ndarray,
    preloaded_static_features: Optional[Tuple[np.ndarray, np.ndarray]],
    fp_func_name: str,
    all_splits: List[Tuple[List[int], List[int], List[int]]], # 直接接收划分列表
    output_log_path: Path,
    data_name: str,
    task_type: str,
) -> Dict:
    """
    Hyperopt 的目标函数，【已重构】接收一个划分列表并进行评估。
    """
    global ITERATION
    ITERATION += 1
    model_name = model_class.__name__
    log_prefix = f"Iter {ITERATION} ({data_name}/{fp_func_name}/{model_name}, {len(all_splits)} folds):"
    logger.info(f"--- {log_prefix} 开始 ---")

    result = {'loss': float('inf'), 'status': STATUS_FAIL, 'params': params_raw}
    
    try:
        # 1. 准备特征
        is_dynamic = fp_func_name in ['Morgan', 'Morgan_count']
        if is_dynamic:
            FEATURE_GENERATOR_MAP = get_feature_generator_map()
            radius = params_raw.get('radius', 2)
            length = params_raw.get('length', 1024)
            fp_generator = FEATURE_GENERATOR_MAP[fp_func_name](radius=radius, length=length)
            feature_list, valid_indices = _generate_dynamic_features_on_cpu(smiles_series_cpu.tolist(), fp_generator)
            if not feature_list: raise ValueError("动态特征列表为空")
            
            X_cpu_raw = np.vstack(feature_list).astype(np.float32)
            X_cpu = remove_all_zero_columns(X_cpu_raw)
            y_cpu = y_all_labels_cpu[valid_indices]
            
            # 由于索引已变，需要对传入的 all_splits 进行重映射
            current_splits = [_filter_and_remap_indices(split, valid_indices) for split in all_splits]
        else:
            if preloaded_static_features is None: raise ValueError("静态特征未预加载")
            X_cpu, y_cpu = preloaded_static_features
            current_splits = all_splits

        if not current_splits or not current_splits[0][0]:
            raise ValueError("数据划分后为空或无效。")

        # 2. 循环评估
        losses = []
        # 【核心修改点】根据划分列表的长度决定是否启用早停
        use_early_stopping = True if len(current_splits) == 1 else False
        for fold_idx, split_indices in enumerate(current_splits):
            logger.info(f"{log_prefix} Starting Fold {fold_idx + 1}/{len(current_splits)}")
            loss = _single_fold_train_and_eval(
                params_raw.copy(), model_class, fp_func_name, X_cpu, y_cpu, split_indices, task_type, use_early_stopping
            )
            if not np.isfinite(loss):
                raise ValueError(f"Fold {fold_idx + 1} 返回了无效损失: {loss}")
            losses.append(loss)

        result['loss'] = float(np.mean(losses))
        result['status'] = STATUS_OK
        logger.info(f"{log_prefix} 平均损失 = {result['loss']:.4f}")

    except Exception as e:
        logger.error(f"{log_prefix} 执行 objective 时出错: {e}", exc_info=True)
    finally:
        # 日志记录部分保持不变
        log_header = ['data_name', 'model_name', 'featuring', 'v_loss', 'params', 'ITERATION', 'status']
        append_to_csv(output_log_path, {
            'data_name': data_name, 'model_name': model_name, 'featuring': fp_func_name,
            'v_loss': result.get('loss', float('inf')),
            'params': str(params_raw), 'ITERATION': ITERATION, 'status': result['status']
        }, log_header)
        gc.collect()

    return result