# mypackage/evaluator.py

import numpy as np
import logging
from typing import Dict, Optional, Tuple, List
from .utils import apply_feature_scaling
from .model_wrapper import ModelWrapper
from .config import DEFAULT_EARLY_STOPPING_ROUNDS, DEFAULT_N_ESTIMATORS_FOR_EARLY_STOPPING
from sklearn.metrics import (accuracy_score, roc_auc_score, recall_score, precision_score, f1_score,
                             root_mean_squared_error, mean_absolute_error, r2_score)
from .feature_engineering import (
    process_descriptors_numpy_modified,
    verify_correlation_threshold
)
logger = logging.getLogger(__name__)

# --- 指标计算函数 (无改动) ---
def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> Dict[str, float]:
    if y_true is None or y_pred is None or y_true.shape != y_pred.shape or y_true.ndim != 1 or y_true.shape[0] == 0:
        return {f'{prefix}_rmse': np.nan, f'{prefix}_mae': np.nan, f'{prefix}_r2': np.nan}
    try:
        return {
            f'{prefix}_rmse': float(root_mean_squared_error(y_true, y_pred)),
            f'{prefix}_mae': float(mean_absolute_error(y_true, y_pred)),
            f'{prefix}_r2': float(r2_score(y_true, y_pred))
        }
    except Exception: return {f'{prefix}_rmse': np.nan, f'{prefix}_mae': np.nan, f'{prefix}_r2': np.nan}

def calculate_classification_metrics(y_true: np.ndarray, y_pred_proba: np.ndarray, prefix: str) -> Dict[str, float]:
    metrics = {f'{prefix}_accuracy': np.nan, f'{prefix}_auc_roc': np.nan, f'{prefix}_recall': np.nan, 
               f'{prefix}_precision': np.nan, f'{prefix}_f1_score': np.nan}
    if y_true is None or y_pred_proba is None or y_true.shape[0] != y_pred_proba.shape[0]: return metrics

    try:
        y_true_int = y_true.astype(np.int32)
        y_pred_class = (y_pred_proba >= 0.5).astype(np.int32)
        
        metrics[f'{prefix}_auc_roc'] = float(roc_auc_score(y_true_int, y_pred_proba)) if len(np.unique(y_true_int)) > 1 else 0.5
        metrics[f'{prefix}_accuracy'] = float(accuracy_score(y_true_int, y_pred_class))
        metrics[f'{prefix}_recall'] = float(recall_score(y_true_int, y_pred_class, zero_division=0))
        metrics[f'{prefix}_precision'] = float(precision_score(y_true_int, y_pred_class, zero_division=0))
        metrics[f'{prefix}_f1_score'] = float(f1_score(y_true_int, y_pred_class, zero_division=0))
    except Exception as e:
        logger.error(f"计算 {prefix} 分类指标时出错: {e}")
    return metrics

# --- 【核心修改点】最终模型评估函数 (已更新) ---
def evaluate_final_model(
    model_name: str,
    fp_name: str,
    cleaned_best_params: Dict,
    scaler_type: Optional[str],
    X_all: np.ndarray,
    y_all: np.ndarray,
    final_split_indices: Tuple[List[int], List[int], List[int]],
    task_type: str,
    train_on_combined: bool = False,      # <-- 新增参数
    use_early_stopping_final: bool = True  # <-- 新增参数
) -> Tuple[Optional[Dict], Optional[Dict], Optional[Dict]]:
    """
    【已更新】使用最佳参数在CPU上训练和评估最终模型。
    此函数总是使用固定的 train/valid/test 划分进行最终报告。
    """
    logger.info(f"--- 开始最终评估: {model_name} (合并训练集: {train_on_combined}, 使用早停: {use_early_stopping_final}) ---")
    
    try:
        train_inds, valid_inds, test_inds = final_split_indices
        
        if not train_inds or not test_inds: # 验证集可以为空
            logger.error("最终评估的训练或测试索引集为空，跳过评估。")
            return None, None, None
        
        # 1. 统一进行数据切分，使用 '_raw' 后缀表示未经处理的原始数据
        X_train_raw, y_train_orig = X_all[train_inds], y_all[train_inds]
        X_val_raw, y_val_orig = (X_all[valid_inds], y_all[valid_inds]) if valid_inds else (None, None)
        X_test_raw, y_test_orig = X_all[test_inds], y_all[test_inds]

        # 初始化 '_processed' 变量，默认等于 '_raw'
        X_train_processed = X_train_raw
        X_val_processed = X_val_raw
        X_test_processed = X_test_raw

        # 2. 条件性地进行特征选择 (在缩放之前)
        if fp_name == 'Molecular_Descriptors':
            logger.info(f"对分子描述符进行特征选择，原始训练集形状: {X_train_raw.shape}")
            
            # 在原始训练集上进行处理，确定要保留的列
            processed_result = process_descriptors_numpy_modified(X_train_raw)
            
            if processed_result is None:
                logger.error("描述符处理后为空，无法继续。")
                return None # 或者根据你的上层逻辑返回错误

            # 使用新的变量名接收处理结果，避免混淆
            X_train_processed, keep_column = processed_result
            
            # 验证相关性
            verify_correlation_threshold(X_train_processed, 0.8)
            
            # 将相同的列筛选应用到验证集和测试集
            if X_val_raw is not None:
                X_val_processed = X_val_raw[:, keep_column]
            if X_test_raw is not None:
                X_test_processed = X_test_raw[:, keep_column]
                
            logger.info(f"特征选择后，训练集形状: {X_train_processed.shape},验证集形状: {X_val_processed.shape if X_val_processed is not None else 'N/A'}, 测试集形状: {X_test_processed.shape}")

        # 3. 对所有处理后的数据集进行统一的特征缩放
        X_train_scaled, X_val_scaled, X_test_scaled, _ = apply_feature_scaling(
            X_train_processed, X_val_processed, X_test_processed, scaler_type
        )
        
        if train_on_combined and X_val_scaled is not None:
            logger.info("将在合并的训练集+验证集上训练最终模型。")
            X_train_final = np.vstack([X_train_scaled, X_val_scaled])
            y_train_final = np.concatenate([y_train_orig, y_val_orig])
        else:
            logger.info("将在原始训练集上训练最终模型。")
            X_train_final, y_train_final = X_train_scaled, y_train_orig

        final_params = cleaned_best_params.copy()
        is_boosted_tree = model_name.startswith(('XGB', 'CatBoost'))
        fit_params = {}

        # 【核心修改点】根据指令决定最终模型的训练方式
        if is_boosted_tree:
            if use_early_stopping_final:
                # 模式一：早停训练
                if not train_on_combined and X_val_scaled is not None and y_val_orig is not None:
                    logger.info(f"最终模型将使用早停，迭代次数上限为 {DEFAULT_N_ESTIMATORS_FOR_EARLY_STOPPING}。")
                    if model_name.startswith('XGB'):
                        final_params['n_estimators'] = DEFAULT_N_ESTIMATORS_FOR_EARLY_STOPPING
                        final_params['early_stopping_rounds'] = DEFAULT_EARLY_STOPPING_ROUNDS
                    elif model_name.startswith('CatBoost'):
                        final_params['iterations'] = DEFAULT_N_ESTIMATORS_FOR_EARLY_STOPPING
                        final_params.pop('n_estimators', None)

                    fit_params['eval_set'] = [(X_val_scaled, y_val_orig)]
                    if model_name.startswith("CatBoost"):
                        fit_params['early_stopping_rounds'] = DEFAULT_EARLY_STOPPING_ROUNDS
                    fit_params['verbose'] = False
                else:
                    logger.warning("请求使用早停，但无法执行（因合并训练或无验证集），将使用参数中的固定迭代次数。")
                    # Fallback to using n_estimators from params
                    if model_name.startswith('CatBoost') and 'n_estimators' in final_params:
                        final_params['iterations'] = final_params.pop('n_estimators')
            else:
                # 模式二：固定迭代次数训练 (来自CV)
                logger.info(f"最终模型将不使用早停，训练固定的迭代次数: {final_params.get('n_estimators') or final_params.get('iterations')}")
                if model_name.startswith('CatBoost') and 'n_estimators' in final_params:
                    final_params['iterations'] = final_params.pop('n_estimators')

        model_wrapper = ModelWrapper(model_name, task_type=task_type)
        model_wrapper.set_params(final_params)
        logger.info(f"最终模型参数: {model_wrapper.model.get_params()}")
        
        model_wrapper.fit(X_train_final, y_train_final, fit_params=fit_params)

        metrics_calculator = calculate_regression_metrics if task_type == 'regression' else calculate_classification_metrics
        predict_fn = model_wrapper.predict if task_type == 'regression' else model_wrapper.predict_proba

        # 评估
        y_train_pred = predict_fn(X_train_scaled)
        y_val_pred = predict_fn(X_val_scaled) if X_val_scaled is not None else None
        y_test_pred = predict_fn(X_test_scaled)
        
        if task_type == 'classification':
            if y_train_pred.ndim == 2: y_train_pred = y_train_pred[:, 1]
            if y_val_pred is not None and y_val_pred.ndim == 2: y_val_pred = y_val_pred[:, 1]
            if y_test_pred.ndim == 2: y_test_pred = y_test_pred[:, 1]

        train_metrics = metrics_calculator(y_train_orig, y_train_pred, 'train')
        valid_metrics = metrics_calculator(y_val_orig, y_val_pred, 'valid')
        test_metrics = metrics_calculator(y_test_orig, y_test_pred, 'test')

        logger.info(f"最终评估指标: Train={train_metrics}, Valid={valid_metrics}, Test={test_metrics}")
        return train_metrics, valid_metrics, test_metrics,y_train_pred,y_val_pred,y_test_pred

    except Exception as e:
        logger.error(f"最终评估过程中出错: {e}", exc_info=True)
        return None, None, None