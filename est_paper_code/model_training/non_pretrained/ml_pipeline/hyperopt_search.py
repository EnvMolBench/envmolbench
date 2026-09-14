# src/hyperopt_search.py
import logging
import numpy as np
from pathlib import Path
from hyperopt import fmin, tpe, Trials, space_eval, STATUS_FAIL
from hyperopt.early_stop import no_progress_loss
from typing import Callable, Dict, Any, Optional, Tuple
from .utils import run_with_timeout
from .config import TRIAL_TIMEOUT_SECONDS
logger = logging.getLogger(__name__)

def run_hyperopt_search(
    objective_fn: Callable, # 应该是 partial 绑定好静态参数的函数
    search_space: Dict,
    max_evals: int,
    early_stop_patience: Optional[int] = None,
    random_seed: int = 42,
    timeout_seconds: Optional[int] = None,
    trial_timeout_seconds: int = TRIAL_TIMEOUT_SECONDS
) -> Tuple[Optional[Dict], Trials]:
    """封装 Hyperopt 的 fmin 调用，增加健壮性。

    Args:
        objective_fn: 准备好的目标函数 (通常是 partial)。
        search_space: Hyperopt 搜索空间。
        max_evals: 最大评估次数。
        early_stop_patience: Hyperopt 早停耐心值 (基于 no_progress_loss)。
        random_seed: 随机种子。
        timeout_seconds: 总超时时间（秒）。

    Returns:
        一个元组 (best_raw_params, trials)，如果失败 best_raw_params 为 None。
    """
    trials = Trials()
    early_stop_callback = no_progress_loss(iteration_stop_count=early_stop_patience) if early_stop_patience else None

    logger.info(
        f"开始 Hyperopt 搜索: max_evals={max_evals}, "
        f"early_stop={early_stop_patience}, "
        f"trial_timeout={trial_timeout_seconds}s"
    )

    # def objective_with_timeout_wrapper(params):
    #     """
    #     包装器，它调用带有超时的目标函数，并处理超时或内部异常。
    #     """
    #     try:
    #         # 直接调用带有超时的执行器
    #         result = run_with_timeout(
    #             func=objective_fn,
    #             args=(params,),
    #             kwargs={},
    #             timeout_seconds=trial_timeout_seconds
    #         )
    #         return result
    #     except TimeoutError:
    #         # 如果捕获到超时错误，返回一个标准的 Hyperopt 失败字典
    #         logger.warning(f"试验因超时而被跳过。")
    #         return {'status': STATUS_FAIL, 'loss': float('inf'), 'message': 'Timeout'}
    #     except Exception as e:
    #         # 如果捕获到目标函数内部的其他异常
    #         logger.error(f"试验因内部错误而失败: {e}")
    #         return {'status': STATUS_FAIL, 'loss': float('inf'), 'message': str(e)}

    def objective_with_timeout_wrapper(params):
        try:
            # 【临时修改】跳过 run_with_timeout，直接同步调用
            result = objective_fn(params)
            return result
        except Exception as e:
            logger.error(f"试验因内部错误而失败: {e}")
            return {'status': STATUS_FAIL, 'loss': float('inf'), 'message': str(e)}


    best_result_dict = None # 初始化
    try:
        best_result_dict = fmin(
            fn=objective_with_timeout_wrapper,
            space=search_space,
            algo=tpe.suggest,
            max_evals=max_evals,
            trials=trials,
            early_stop_fn=early_stop_callback,
            rstate=np.random.default_rng(random_seed),
            catch_eval_exceptions=True,  # 捕获异常，让搜索继续
            max_queue_len=1,           # 保证串行评估（GPU通常是瓶颈）
            show_progressbar=True,      # 禁用进度条，避免大量日志
            timeout=timeout_seconds      # 设置超时
        )
        logger.info("Hyperopt fmin 完成。")

        # 检查是否有有效结果
        if not trials.best_trial or trials.best_trial['result']['status'] != 'ok':
             logger.error("Hyperopt 未找到有效的最佳试验点。")
             best_raw_params = None
        else:
             # 从 best_result_dict (仅含索引) 或 trials 中获取最佳参数
             best_raw_params = space_eval(search_space, best_result_dict)
             logger.info(f"最佳试验损失: {trials.best_trial['result']['loss']:.4f}")
             logger.info(f"找到的最佳原始参数: {best_raw_params}")

    except Exception as e_fmin:
        logger.error(f"Hyperopt fmin 过程意外终止: {e_fmin}", exc_info=True)
        best_raw_params = None

    return best_raw_params, trials