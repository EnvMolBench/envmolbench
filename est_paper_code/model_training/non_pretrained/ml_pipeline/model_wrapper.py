# mypackage/model_wrapper.py

import logging
from typing import Dict, Any, Optional, Type
import numpy as np
from .config import REGRESSION_MODEL_CLASSES, CLASSIFICATION_MODEL_CLASSES, DEFAULT_RANDOM_SEED, DEFAULT_EARLY_STOPPING_ROUNDS

logger = logging.getLogger(__name__)

class ModelWrapper:
    """
    封装不同库的模型，提供统一的、基于CPU的接口和实例化逻辑。
    保证每次实例化都是一个全新的、干净的模型对象。
    """
    def __init__(self, model_name: str, task_type: str = 'regression', base_params: Optional[Dict] = None):
        """
        初始化模型封装器。

        Args:
            model_name: 模型名称 (如 'RandomForestRegressor')。
            task_type: 任务类型 ('regression' 或 'classification')。
            base_params: 将在模型初始化时合并的基础参数。
        """
        self.model_name = model_name
        self.task_type = task_type
        self.base_params = base_params if base_params else {}
        self.model_class = self._get_model_class()
        self.model = self._create_new_instance() # 初始化时创建第一个干净的实例

    def _get_model_class(self) -> Type:
        """根据名称和任务类型获取模型类。"""
        model_map = REGRESSION_MODEL_CLASSES if self.task_type == 'regression' else CLASSIFICATION_MODEL_CLASSES
        model_class = model_map.get(self.model_name)
        if not model_class:
            raise ValueError(f"未知的模型名称 '{self.model_name}' for task '{self.task_type}'")
        return model_class

    def _create_new_instance(self) -> Any:
        """
        创建一个新的、干净的、带有 CPU 默认配置的模型实例。
        这是所有默认参数的唯一来源。
        """
        logger.debug(f"创建新的 '{self.model_name}' (CPU-based) 默认实例...")
        
        instance_params = {}

        # 1. 通用或覆盖型参数 (对那些接受 random_state 的模型设置)
        # 白名单/黑名单方法 (更推荐，更明确)
        if self.model_name not in ['SVR', 'SVC']:
             # 这些模型没有 random_state 参数，所以不添加
             instance_params['random_state'] = DEFAULT_RANDOM_SEED
        
        # 2. 模型专属的初始化参数
        if self.model_name == 'SVC':
            instance_params['probability'] = True
        # elif self.model_name.startswith('SV'):
        #     instance_params['max_iter'] = 5000
        # elif self.model_name == 'LogisticRegression':
        #     instance_params['max_iter'] = 10000
        # elif self.model_name == 'Lasso':
        #     instance_params['max_iter'] = 10000
        elif self.model_name in ['SVC','SVR','LogisticRegression','Lasso']:
            instance_params['max_iter'] = 10000
        elif self.model_name.startswith('XGB'):
            # 【修改】默认不再设置 n_estimators，而是通过参数传入
            instance_params.update({'tree_method': 'hist', 'verbosity': 0, 'n_estimators': 2000}) # 默认值
            if self.model_name == 'XGBClassifier':
                instance_params.update({'use_label_encoder':False,'n_jobs':-1, 'eval_metric': 'logloss'})
            elif self.model_name == 'XGBRegressor':
                instance_params.update({'eval_metric': 'rmse'})

        elif self.model_name.startswith('CatBoost'):
            # 【修改】默认不再设置 iterations，而是通过参数传入
            instance_params.update({'task_type': 'CPU', 'iterations': 2000, 'verbose': False}) # 默认值
            if self.model_name == 'CatBoostRegressor':
                instance_params.update({'loss_function': 'RMSE', 'eval_metric': 'RMSE'})
            elif self.model_name == 'CatBoostClassifier':
                instance_params.update({'loss_function': 'Logloss', 'eval_metric': 'AUC'})
        elif self.model_name.startswith('RandomForest'):
            instance_params['n_jobs'] = -1
        
        instance_params.update(self.base_params)
        instance_params = {k: v for k, v in instance_params.items() if v is not None}

        try:
            return self.model_class(**instance_params)
        except Exception as e:
            logger.error(f"实例化 '{self.model_name}' 失败，参数: {instance_params}", exc_info=True)
            raise

    def get_new_instance_with_params(self, params: Dict) -> Any:
        """
        【已修改】创建一个全新的模型实例，并应用给定的超参数。
        不再硬编码 early_stopping_rounds。
        """
        default_model = self._create_new_instance()
        valid_keys = default_model.get_params().keys()
        
        final_params = default_model.get_params()
        final_params.update(params)
        
        # 过滤掉所有不合法的参数
        filtered_params = {k: v for k, v in final_params.items() if k in valid_keys}
        
        logger.debug(f"最终用于实例化的参数 for '{self.model_name}': {filtered_params}")
        
        try:
            final_model = self.model_class(**filtered_params)
            return final_model
        except Exception as e:
            logger.error(f"用最终参数实例化 '{self.model_name}' 失败: {e}", exc_info=True)
            raise
        

    def set_params(self, params: Dict):
        """设置当前模型实例的参数。这将重新创建实例以保证干净状态。"""
        self.model = self.get_new_instance_with_params(params)

    def fit(self, X: np.ndarray, y: np.ndarray, fit_params: Optional[Dict] = None):
        """
        【已修改】训练模型。为XGBoost添加 early_stopping_rounds 到 fit_params。
        """
        logger.info(f"开始训练 '{self.model_name}'...")
        fit_params = fit_params if fit_params else {}
        
        try:
            self.model.fit(X, y, **fit_params)
            logger.info(f"模型 '{self.model_name}' 训练完成。")
        except Exception as e:
            logger.error(f"模型 '{self.model_name}' 训练失败: {e}", exc_info=True)
            raise

    def predict(self, X: np.ndarray) -> Optional[np.ndarray]:
        """进行预测。"""
        try:
            return self.model.predict(X)
        except Exception as e:
            logger.error(f"模型 '{self.model_name}' 预测失败: {e}", exc_info=True)
            return None

    def predict_proba(self, X: np.ndarray) -> Optional[np.ndarray]:
        """进行概率预测 (如果支持)。"""
        if not hasattr(self.model, 'predict_proba'):
            logger.warning(f"模型 '{self.model_name}' 不支持 predict_proba。")
            return None
        try:
            return self.model.predict_proba(X)
        except Exception as e:
            logger.error(f"模型 '{self.model_name}' 概率预测失败: {e}", exc_info=True)
            return None