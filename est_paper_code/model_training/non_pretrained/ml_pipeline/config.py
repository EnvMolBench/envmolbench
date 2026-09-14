# mypackage/config.py

import sklearn.ensemble
import sklearn.linear_model
import sklearn.svm
from xgboost import XGBRegressor, XGBClassifier
from catboost import CatBoostRegressor, CatBoostClassifier

# --- 基本配置 ---
DEFAULT_RANDOM_SEED = 42
DEFAULT_VALID_SIZE = 0.1
DEFAULT_TEST_SIZE = 0.1
LOG_FILENAME = 'workflow.log'
LOG_LEVEL = 'INFO'

# --- 模型类映射 (用于动态实例化，而非存储实例) ---
REGRESSION_MODEL_CLASSES = {
    "SVR": sklearn.svm.SVR,
    "RandomForestRegressor": sklearn.ensemble.RandomForestRegressor,
    "XGBRegressor": XGBRegressor,
    "CatBoostRegressor": CatBoostRegressor,
    "Ridge": sklearn.linear_model.Ridge,
    "Lasso": sklearn.linear_model.Lasso
}
CLASSIFICATION_MODEL_CLASSES = {
    "RandomForestClassifier": sklearn.ensemble.RandomForestClassifier,
    "XGBClassifier": XGBClassifier,
    "SVC": sklearn.svm.SVC,
    "CatBoostClassifier": CatBoostClassifier,
    "LogisticRegression": sklearn.linear_model.LogisticRegression
}

# --- 特征生成器映射 ---
def get_feature_generator_map():
    """
    延迟导入以避免循环依赖，并返回特征生成器的映射。
    """
    from .feature_engineering import (MorganBinaryFingerprint, MorganCountFingerprint,
                                     MolecularDescriptorsCalculator, MACCSKeysFingerprint)
    return {
        'Morgan': MorganBinaryFingerprint,
        'Morgan_count': MorganCountFingerprint,
        'Molecular_Descriptors': MolecularDescriptorsCalculator,
        'MACCS': MACCSKeysFingerprint
    }

# --- 超参数类型 ---
INTEGER_HYPERPARAMS = [
    'radius', 'length', 'nBits', 'max_depth', 'n_estimators', 'min_samples_split',
    'min_samples_leaf', 'depth', 'iterations', 'min_child_samples',
    'min_child_weight', 'max_iter', 'degree', 'n_bins'
]

# --- 缩放配置 ---
MODELS_REQUIRING_SCALING = ["Ridge", "Lasso", "SVR", "SVC", "LogisticRegression"]
FEATURES_REQUIRING_SCALING = ['Molecular_Descriptors', 'Morgan_count']

# --- 早停配置 ---
DEFAULT_EARLY_STOPPING_ROUNDS = 50
DEFAULT_N_ESTIMATORS_FOR_EARLY_STOPPING = 2000
# --- Hyperopt 配置 ---
DEFAULT_MAX_EVALS = 300
DEFAULT_HYPEROPT_EARLY_STOP = 30
HYPEROPT_TIMEOUT_SECONDS = 360 * 20  # 2 小时
TRIAL_TIMEOUT_SECONDS = 60 * 10  # 10 分钟

# --- 其他配置 ---
DEFAULT_RANDOM_SEED = 42
DEFAULT_VALID_SIZE = 0.1
DEFAULT_TEST_SIZE = 0.1
