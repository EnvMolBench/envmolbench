# mypackage/utils.py
import logging
import time
import os
import pandas as pd
import pickle
import csv
from pathlib import Path
from typing import Optional, List, Union, Any, Tuple, Dict, Callable
from filelock import FileLock
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from .config import DEFAULT_VALID_SIZE, DEFAULT_TEST_SIZE, INTEGER_HYPERPARAMS, MODELS_REQUIRING_SCALING, FEATURES_REQUIRING_SCALING, LOG_FILENAME, LOG_LEVEL, DEFAULT_RANDOM_SEED
from multiprocessing import Process, Queue
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler,RobustScaler
from typing import Optional, Any, Tuple



logger = logging.getLogger(__name__)
# ✨ 关键改动：将 wrapper 提升为顶层函数 ✨
# 它现在可以被 pickle 序列化了
def _process_wrapper(queue: Queue, target_func: Callable, args: tuple, kwargs: dict):
    """
    一个顶层辅助函数，用于被子进程调用。
    它执行目标函数并将结果放入队列。
    """
    try:
        result = target_func(*args, **kwargs)
        queue.put(result)
    except Exception as e:
        # 将异常也放入队列，以便主进程可以捕获和记录
        queue.put(e)

def run_with_timeout(func: Callable, args: tuple, kwargs: dict, timeout_seconds: int) -> Any:
    """
    在带有超时的子进程中运行函数。这个版本是跨平台且可序列化的。

    Args:
        func: 要执行的目标函数。
        args: 函数的位置参数 (必须是元组)。
        kwargs: 函数的关键字参数 (必须是字典)。
        timeout_seconds: 超时时间（秒）。

    Returns:
        函数的返回值。如果超时，则引发 TimeoutError。如果函数内部出错，则重新引发该异常。
    """
    # 如果没有设置超时，直接运行，避免进程开销
    if timeout_seconds is None:
        return func(*args, **kwargs)

    q = Queue()

    # 子进程的目标现在是我们的顶层辅助函数 _process_wrapper
    process = Process(
        target=_process_wrapper, 
        args=(q, func, args, kwargs) # 把队列和原始函数作为参数传进去
    )
    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        # ✨ 关键修复点 (更优写法) ✨
        # 如果 func 是 partial，就用 func.func，否则用 func 本身。
        # 然后再取 __name__ 属性。
        original_func = getattr(func, 'func', func)
        func_name = getattr(original_func, '__name__', 'unknown_function')

        logger.warning(f"函数 '{func_name}' 执行超时 (>{timeout_seconds}s)，正在终止进程。")
        process.terminate()
        process.join()
        raise TimeoutError(f"执行超时")

    # 从队列中获取结果
    result = q.get()
    
    # 检查结果是否是异常
    if isinstance(result, Exception):
        logger.error(f"子进程中发生异常: {result}")
        raise result # 在主进程中重新抛出异常
        
    return result

# --- 日志设置 ---
def setup_logger(log_file: Union[str, Path] = 'rapids_workflow.log', level: str = 'INFO'):
    """配置日志记录器"""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            # logging.StreamHandler()
        ],
        force=True # 强制重新配置，避免重复添加 handler
    )
    # 设置时区 (可选)
    os.environ['TZ'] = 'Asia/Shanghai'
    try: time.tzset()
    except AttributeError: pass
    logger = logging.getLogger(__name__)
    logger.info("日志记录器设置完成。")
    return logger

# --- 路径管理 ---
def generate_output_paths(input_folder: Union[str, Path], data_name: str, split_type: str,cv: int,iteration: int = 0) -> Dict[str, Path]:
    """生成标准化的输出文件路径字典"""
    input_folder = Path(input_folder)
    results_folder = input_folder.parent 
    output_subfolder = results_folder / data_name
    output_subfolder.mkdir(parents=True, exist_ok=True)

    return {
        "data_path": input_folder / f"{data_name}.csv",
        'results_data_folder': output_subfolder,
        "baseline_csv": output_subfolder / f"baseline_metrics_{iteration}.csv",
        "hyperopt_iter_csv": output_subfolder / f"hyperopt_iterations_{iteration}.csv",
        "best_params_csv": output_subfolder / f"best_hyperparameters_{iteration}.csv",
        "split_cache_pkl": output_subfolder / f"split_indices_{split_type}_{cv}_{data_name}.pkl",
        # 静态特征缓存路径由 get_static_feature_cache_path 生成
    }


# --- 超参数处理 ---
def prepare_and_clean_hyperparameters(
    raw_params: Dict,
    model_name: str,
    fp_func_name: str,
    integer_params_list: List[str]
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """清理和准备从 Hyperopt 获取的超参数字典。"""
    cleaned_params = raw_params.copy()
    scaler_type = None

    if model_name in MODELS_REQUIRING_SCALING and fp_func_name in FEATURES_REQUIRING_SCALING:
        scaler_type = cleaned_params.pop('scaler', None)
    elif 'scaler' in cleaned_params:
        del cleaned_params['scaler']

        # --- 新增：解析结构化的 LogisticRegression 参数 ---
    if model_name == 'LogisticRegression' and 'solver_config' in cleaned_params:
        solver_config = cleaned_params.pop('solver_config')
        
        # 提取 solver
        cleaned_params['solver'] = solver_config['solver']
        
        # 提取 penalty 和 l1_ratio
        penalty_config = solver_config.get('penalty_config', {})
        cleaned_params.update(penalty_config)

    for param_name in integer_params_list:
        if param_name in cleaned_params and cleaned_params[param_name] is not None:
            try:
                cleaned_params[param_name] = int(float(cleaned_params[param_name]))
            except (ValueError, TypeError):
                logger.warning(f"无法将参数 '{param_name}' 的值转换为整数，将移除。")
                del cleaned_params[param_name]
    
    # 清理 SVR/SVC 的不兼容参数
    if model_name in ['SVR', 'SVC']:
        kernel = cleaned_params.get('kernel', 'rbf')
        if kernel != 'poly' and 'degree' in cleaned_params:
            del cleaned_params['degree']
        if kernel not in ['rbf', 'poly', 'sigmoid'] and 'gamma' in cleaned_params:
            del cleaned_params['gamma']
        if kernel not in ['poly', 'sigmoid'] and 'coef0' in cleaned_params:
            del cleaned_params['coef0']
            
    logger.debug(f"清理后参数: {cleaned_params}, 缩放器: {scaler_type}")
    return cleaned_params, scaler_type

# --- CSV 文件写入 ---
def append_to_csv(filepath: Path, data_dict: Dict, header: List[str]):
    """安全地追加一行数据到 CSV 文件，带文件锁。"""
    lock_path = filepath.with_suffix(filepath.suffix + ".lock")
    try:
        with FileLock(str(lock_path), timeout=10):
            file_exists = filepath.exists() and filepath.stat().st_size > 0
            with open(filepath, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=header, extrasaction='ignore')
                if not file_exists:
                    writer.writeheader()
                writer.writerow(data_dict)
    except Exception as e:
        logger.error(f"写入 CSV 文件 {filepath} 失败: {e}", exc_info=True)

# --- 其他工具 ---
def get_sorted_data_names(input_folder: Path, data_type_str: str,is_reverse=False) -> Dict[str, int]:
    """获取并按行数排序数据集名称。"""
    name_to_rows = {}
    for file_path in input_folder.glob(f"*{data_type_str}*"):
        try:
            df = pd.read_csv(file_path, usecols=['smiles'])
            name_to_rows[file_path.stem] = len(df)
        except Exception:
            continue
    return dict(sorted(name_to_rows.items(), key=lambda item: item[1],reverse=is_reverse))


def calculate_zero_sparsity(X):
    density = np.count_nonzero(X) / X.size
    sparsity = 1 - density
    return sparsity



def apply_feature_scaling(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    X_test: Optional[np.ndarray] = None,
    scaler_type: Optional[str] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[Any]]:
    """
    在 CPU 上应用特征缩放。

    Args:
        X_train: 训练特征数据。
        X_val: 验证特征数据。
        X_test: 测试特征数据。
        scaler_type: 缩放器类型 ('standard', 'minmax', 'maxabs', 'passthrough', or None)。

    Returns:
        包含缩放后数据和已拟合缩放器的元组。
    """
    if scaler_type is None or scaler_type.lower() in ['passthrough', 'none']:
        logger.debug("未指定 scaler 或类型为 passthrough，跳过缩放。")
        return X_train, X_val, X_test, None

    logger.info(f"应用特征缩放器: {scaler_type}")
    
    # 根据类型选择缩放器
    scalers = {
        'standard': StandardScaler,
        'minmax': MinMaxScaler,
        'maxabs': MaxAbsScaler,
       'robust': RobustScaler,
    }
    
    scaler_class = scalers.get(scaler_type.lower())
    if not scaler_class:
        logger.warning(f"未知的 scaler 类型 '{scaler_type}'，跳过缩放。")
        return X_train, X_val, X_test, None

    scaler_fitted = scaler_class()

    try:
        # 在训练集上拟合和转换
        X_train_scaled = scaler_fitted.fit_transform(X_train)
        
        # 在验证集和测试集上仅转换
        X_val_scaled = scaler_fitted.transform(X_val) if X_val is not None else None
        X_test_scaled = scaler_fitted.transform(X_test) if X_test is not None else None

    except Exception as e:
        logger.error(f"应用缩放器 {scaler_type} 时出错: {e}. 将返回原始数据。", exc_info=True)
        return X_train, X_val, X_test, None # 出错时返回原始数据

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler_fitted


