# mypackage/feature_engineering.py
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys
import numpy as np
import pandas as pd 
from pathlib import Path
# from mordred import Calculator, descriptors
import logging
from typing import Optional, List, Union, Any, Tuple, Dict
from .config import get_feature_generator_map

logger = logging.getLogger(__name__)

# --- 基类 ---
class BaseFeatureGenerator:
    """特征生成器的基类"""
    def __call__(self, smiles: str) -> Optional[np.ndarray]:
        """接收 SMILES 字符串，返回 NumPy 特征数组或 None"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None: return None
            features = self._calculate_features(mol)
            if features is None: return None
            features = np.asarray(features, dtype=np.float32)
            self._validate_output(features, smiles)
            return features
        except Exception:
            # 避免对无效SMILES的大量日志记录
            return None

    def _calculate_features(self, mol: Chem.Mol) -> Optional[Any]:
        raise NotImplementedError

    def _validate_output(self, features: np.ndarray, smiles: str):
        pass

# --- Morgan 指纹 (二元) ---
class MorganBinaryFingerprint(BaseFeatureGenerator):
    def __init__(self, radius: int = 2, length: int = 1024):
        self.radius = int(radius)
        self.length = int(length)
        if self.radius <= 0 or self.length <= 0: raise ValueError("Radius/length must be positive.")

    def _calculate_features(self, mol: Chem.Mol) -> Optional[List[int]]:
        try:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, int(self.radius), nBits=int(self.length))
            return np.array(list(fp), dtype=np.float32)
        except Exception:
            return None

    def _validate_output(self, features: np.ndarray, smiles: str):
        if len(features) != self.length:
            raise ValueError(f"Morgan Binary FP 长度错误 for {smiles}: expected {self.length}, got {len(features)}")

# --- Morgan 指纹 (计数) ---
class MorganCountFingerprint(BaseFeatureGenerator):
    def __init__(self, radius: int = 2, length: int = 1024):
        self.radius = int(radius)
        self.length = int(length)
        if self.radius <= 0 or self.length <= 0: raise ValueError("Radius/length must be positive.")

    def _calculate_features(self, mol: Chem.Mol) -> Optional[np.ndarray]:
        try:
            fp = AllChem.GetHashedMorganFingerprint(mol, int(self.radius), nBits=int(self.length))
            fp_vec = np.zeros(self.length, dtype=np.float32)
            for idx, count in fp.GetNonzeroElements().items():
                fp_vec[idx] = count
            return fp_vec
        except Exception:
            return None

    def _validate_output(self, features: np.ndarray, smiles: str):
         if len(features) != self.length:
             raise ValueError(f"Morgan Count FP 长度错误 for {smiles}: expected {self.length}, got {len(features)}")

# --- MACCS Keys ---
class MACCSKeysFingerprint(BaseFeatureGenerator):
    EXPECTED_LENGTH = 167
    def __init__(self): pass

    def _calculate_features(self, mol: Chem.Mol) -> Optional[List[int]]:
        try:
            fp = list(MACCSkeys.GenMACCSKeys(mol))
            return np.array(fp, dtype=np.float32)
        except Exception:
            return None

    def _validate_output(self, features: np.ndarray, smiles: str):
         if len(features) != self.EXPECTED_LENGTH:
             raise ValueError(f"MACCS FP 长度错误 for {smiles}: expected {self.EXPECTED_LENGTH}, got {len(features)}")

# --- 分子描述符 ---
class MolecularDescriptorsCalculator(BaseFeatureGenerator):
    def __init__(self):
        self.calculator = Calculator(descriptors, ignore_3D=True)
        self.descriptor_names = [str(d) for d in self.calculator.descriptors]

    def _calculate_features(self, mol: Chem.Mol) -> Optional[np.ndarray]:
        mordred_results = self.calculator(mol)
        desc_values = []
        for desc_name in self.descriptor_names:
            val = mordred_results[desc_name]
            if isinstance(val, (int, float, bool)):
                desc_values.append(float(val))
            else:
                desc_values.append(np.nan)
        return np.array(desc_values, dtype=np.float32)

    def get_descriptor_names(self) -> List[str]:
        return self.descriptor_names

# --- 特征后处理函数 ---

def process_descriptors_numpy(
    X_cpu_raw: np.ndarray,
    descriptor_names: List[str],
    # correlation_threshold: float = 0.8,
    # variance_threshold: float = 0.0,
) -> Optional[Tuple[np.ndarray, List[str]]]:
    """
    在 CPU 上使用 NumPy 直接处理分子描述符特征数组。
    """
    logger.info("开始处理描述符 (NumPy)...")
    if X_cpu_raw is None or X_cpu_raw.size == 0 or X_cpu_raw.shape[1] != len(descriptor_names):
        logger.error("输入描述符数据无效。")
        return None

    current_X = X_cpu_raw
    current_names = list(descriptor_names)

    # 1. 移除包含 NaN 或 Inf 的列
    invalid_mask = np.isnan(current_X).any(axis=0) | np.isinf(current_X).any(axis=0)
    keep_indices_step1 = np.where(~invalid_mask)[0]
    current_X = current_X[:, keep_indices_step1]
    current_names = [current_names[i] for i in keep_indices_step1]
    logger.info(f"移除 {len(invalid_mask) - len(keep_indices_step1)} 个无效列后，形状: {current_X.shape}")

    if current_X.shape[1] == 0: return None

    logger.info(f"描述符处理完成，最终形状: {current_X.shape}")
    return current_X, current_names

def remove_all_zero_columns(features_cpu: np.ndarray) -> np.ndarray:
    """
    移除在所有样本中所有元素均为零的特征列 (NumPy 数组)。
    这种方法对于整数和浮点数数组都适用且意图明确。
    """
    # 检查输入是否有效
    if not isinstance(features_cpu, np.ndarray) or features_cpu.ndim != 2 or features_cpu.shape[1] == 0:
        return features_cpu
    
    cols_to_keep_mask = (features_cpu != 0).any(axis=0)
    
    # 如果所有列都至少有一个非零值，直接返回原数组
    if cols_to_keep_mask.all():
        return features_cpu
    
    num_removed = features_cpu.shape[1] - np.sum(cols_to_keep_mask)
    if num_removed > 0:
        logger.info(f'移除了 {num_removed} 个全零特征列。')
        return features_cpu[:, cols_to_keep_mask]
        
    return features_cpu

# --- 特征加载/生成工作流 ---
def load_or_generate_static_features(
    smiles_series_cpu: pd.Series,
    y_all_labels_cpu: np.ndarray,
    fp_func_name: str,
    cache_path: Path,
    force_regenerate: bool = False
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """加载或生成静态特征 (描述符, MACCS)，返回纯 CPU NumPy 数组。"""
    
    if not force_regenerate and cache_path.exists() and cache_path.stat().st_size > 0:
        logger.info(f"从缓存加载静态特征: {cache_path}")
        try:
            df_cache = pd.read_csv(cache_path)
            if 'label' not in df_cache.columns:
                raise ValueError("缓存文件缺少 'label' 列。")
            feature_cols = [col for col in df_cache.columns if col != 'label']
            X_cpu = df_cache[feature_cols].astype(np.float32).values
            y_cpu = df_cache['label'].values
            logger.info(f"加载静态特征完成，形状: {X_cpu.shape}")
            return X_cpu, y_cpu
        except Exception as e:
            logger.warning(f"加载静态特征缓存失败: {e}。将重新生成。")

    logger.info(f"开始生成静态特征: {fp_func_name} (缓存未找到或需重新生成)")
    FEATURE_GENERATOR_MAP = get_feature_generator_map()
    fp_generator_class = FEATURE_GENERATOR_MAP.get(fp_func_name)
    if not fp_generator_class:
        logger.error(f"未知的特征生成器名称: {fp_func_name}")
        return None
    
    fp_generator = fp_generator_class()
    is_descriptor = isinstance(fp_generator, MolecularDescriptorsCalculator)
    
    smiles_list_cpu = smiles_series_cpu.tolist()
    feature_list, valid_indices = [], []
    for i, smiles in enumerate(smiles_list_cpu):
        fp_array = fp_generator(smiles)
        if fp_array is not None:
            feature_list.append(fp_array)
            valid_indices.append(i)
    
    if not feature_list:
        logger.error(f"未能为 {fp_func_name} 生成任何有效特征。")
        return None

    try:
        X_cpu_raw = np.vstack(feature_list).astype(np.float32)
    except ValueError as e:
        logger.error(f"堆叠特征时出错 ({fp_func_name}): {e}", exc_info=True)
        return None
    
    y_cpu_filtered = y_all_labels_cpu[valid_indices]
    
    # 特征后处理
    if is_descriptor:
        names = fp_generator.get_descriptor_names()
        processed_result = process_descriptors_numpy(X_cpu_raw, names)
        if processed_result is None:
            logger.error("描述符处理后为空。")
            return None
        X_cpu_processed, kept_names = processed_result
        verify_correlation_threshold(X_cpu_processed, 0.8)
    else: # MACCS Keys
        X_cpu_processed = remove_all_zero_columns(X_cpu_raw)
        kept_names = [f'fp_{i}' for i in range(X_cpu_processed.shape[1])]

    if X_cpu_processed.shape[1] == 0:
        logger.error(f"特征后处理后数据为空 ({fp_func_name})。")
        return None

    # 保存到缓存
    try:
        df_to_cache = pd.DataFrame(X_cpu_processed, columns=kept_names)
        df_to_cache['label'] = y_cpu_filtered
        df_to_cache.to_csv(cache_path, index=False)
        logger.info(f"静态特征已保存到缓存: {cache_path}")
    except Exception as e:
        logger.error(f"无法保存静态特征到缓存 {cache_path}: {e}")

    logger.info(f"生成静态特征完成，形状: {X_cpu_processed.shape}")
    return X_cpu_processed, y_cpu_filtered

def verify_correlation_threshold(
    features: Union[np.ndarray, pd.DataFrame],
    threshold: float
) -> bool:
    """验证特征矩阵中的最大相关性是否低于阈值 (NumPy/Pandas)。"""
    logger.info(f"开始验证相关性是否低于 {threshold}...")

    if isinstance(features, np.ndarray):
        num_features = features.shape[1]
    elif isinstance(features, pd.DataFrame):
        num_features = len(features.columns)
    else:
        logger.warning("不支持的输入类型进行相关性验证。")
        return False

    if num_features < 2:
        logger.info("特征数不足 2，无需验证相关性。验证通过。")
        return True

    try:
        if isinstance(features, np.ndarray):
            # 确保只处理数值兼容类型
            if not np.issubdtype(features.dtype, np.number):
                 logger.warning("输入 NumPy 数组非数值类型，无法计算相关性。")
                 return False
            corr_matrix = np.corrcoef(features, rowvar=False)
        elif isinstance(features, pd.DataFrame):
            numeric_cols = features.select_dtypes(include=np.number).columns
            if len(numeric_cols) < 2:
                 logger.info("数值特征数不足 2，无需验证相关性。验证通过。")
                 return True
            corr_matrix = features[numeric_cols].corr().to_numpy() # 转为 NumPy

        np.nan_to_num(corr_matrix, copy=False, nan=0.0)
        corr_matrix_abs = np.abs(corr_matrix)
        # 获取上三角值 (使用 NumPy)
        mask = np.triu(np.ones_like(corr_matrix_abs, dtype=bool), k=1)
        upper_values = corr_matrix_abs[mask]
        max_corr = np.max(upper_values) if upper_values.size > 0 else 0.0

        max_corr_float = float(max_corr)
        if max_corr_float >= threshold:
            logger.warning(f"验证失败：发现最大相关性 {max_corr_float:.4f} >= 阈值 {threshold}")
            return False
        else:
            logger.info(f"验证成功：最大相关性 {max_corr_float:.4f} < 阈值 {threshold}")
            return True

    except Exception as e:
        logger.error(f"验证相关性时出错: {e}", exc_info=True)
        return False # 出错则认为验证失败



def _generate_dynamic_features_on_cpu(
    smiles_list_cpu: List[str],
    fp_generator_instance: Any
) -> Tuple[List[np.ndarray], List[int]]:
    """在 CPU 上迭代生成动态特征，返回 NumPy 数组列表和有效索引。"""
    feature_arrays_list, valid_indices = [], []
    for i, smiles in enumerate(smiles_list_cpu):
        fp_array = fp_generator_instance(smiles)
        if fp_array is not None:
            feature_arrays_list.append(fp_array)
            valid_indices.append(i)
    logger.info(f"为 {len(feature_arrays_list)}/{len(smiles_list_cpu)} 个 SMILES 成功生成动态特征。")
    return feature_arrays_list, valid_indices

def _filter_and_remap_indices(
    original_split: Tuple[List[int], ...],
    valid_indices: List[int]
) -> Tuple[List[int], ...]:
    """根据有效索引过滤划分，并重新映射到新索引。"""
    valid_set = set(valid_indices)
    mapping = {orig_idx: new_idx for new_idx, orig_idx in enumerate(valid_indices)}
    
    remapped_splits = []
    for split in original_split:
        new_split = [mapping[i] for i in split if i in valid_set]
        remapped_splits.append(new_split)
        
    return tuple(remapped_splits)

from scipy import stats

def safe_correlation_matrix(X):
    """使用 scipy 安全计算相关系数矩阵"""
    n_features = X.shape[1]
    corr_matrix = np.ones((n_features, n_features))
    
    for i in range(n_features):
        for j in range(i + 1, n_features):
            x = X[:, i]
            y = X[:, j]
            
            # 使用 scipy 的 pearsonr，它会处理常数情况
            try:
                corr, _ = stats.pearsonr(x, y)
                # pearsonr 在遇到常数时会返回 NaN，我们需要处理
                if np.isnan(corr):
                    corr = 0.0
            except:
                corr = 0.0
            
            corr_matrix[i, j] = corr
            corr_matrix[j, i] = corr
    
    return corr_matrix
def process_descriptors_numpy_modified(
    X_cpu_raw: np.ndarray,
    correlation_threshold: float = 0.8,
    variance_threshold: float = 0.0,
) -> Optional[Tuple[np.ndarray, List[int]]]:
    """
    在 CPU 上使用 NumPy 直接处理分子描述符特征数组。
    该函数会进行无效值过滤、低方差过滤和高相关性过滤。

    Args:
        X_cpu_raw (np.ndarray): 原始的特征数组。
        correlation_threshold (float): 用于移除高度相关特征的阈值。
        variance_threshold (float): 用于移除低方差特征的阈值。

    Returns:
        Optional[Tuple[np.ndarray, List[int]]]:
        一个元组，包含：
        - 处理后的 NumPy 数组。
        - 保留的特征在原始数组中的绝对列索引列表。
        如果输入无效或处理后没有剩余特征，则返回 None。
    """
    logger.info("开始处理描述符 (NumPy)...")
    if X_cpu_raw is None or X_cpu_raw.size == 0:
        logger.error("输入描述符数据无效。")
        return None

    current_X = X_cpu_raw
    # 初始化绝对索引，此时代表所有原始列
    absolute_indices = np.arange(X_cpu_raw.shape[1])

    # 1. 移除包含 NaN 或 Inf 的列
    invalid_mask = np.isnan(current_X).any(axis=0) | np.isinf(current_X).any(axis=0)
    # keep_indices_step1 是相对于当前 current_X (即原始 X) 的索引
    keep_indices_step1 = np.where(~invalid_mask)[0]
    
    current_X = current_X[:, keep_indices_step1]
    # 使用相同的索引来更新我们的绝对索引跟踪器
    absolute_indices = absolute_indices[keep_indices_step1]
    
    logger.info(f"移除 {len(invalid_mask) - len(keep_indices_step1)} 个无效列后，形状: {current_X.shape}")

    if current_X.shape[1] == 0:
        logger.warning("移除无效列后，没有剩余特征。")
        return None

    # 2. 低方差过滤
    variances = np.var(current_X, axis=0)
    # keep_indices_step2_relative 是相对于上一步筛选后的 current_X 的索引
    keep_indices_step2_relative = np.where(variances > variance_threshold)[0]
    num_removed_var = current_X.shape[1] - len(keep_indices_step2_relative)
    
    if num_removed_var > 0:
        current_X = current_X[:, keep_indices_step2_relative]
        # 同样，用相对索引来更新绝对索引跟踪器
        absolute_indices = absolute_indices[keep_indices_step2_relative]
        logger.info(f"移除 {num_removed_var} 个低方差({variance_threshold})列后，形状: {current_X.shape}")
    
    if current_X.shape[1] < 2:
        logger.info("特征数量少于2，跳过相关性过滤。")
        return current_X, absolute_indices.tolist()
    
    # 在相关性计算前添加严格的常数列检查
    std_dev = np.std(current_X, axis=0)
    # 使用更严格的阈值，考虑浮点数精度
    constant_cols = std_dev < 1e-10

    if np.any(constant_cols):
        logger.info(f"移除 {np.sum(constant_cols)} 个常数列")
        non_constant_indices = np.where(~constant_cols)[0]
        current_X = current_X[:, non_constant_indices]
        absolute_indices = absolute_indices[non_constant_indices]
        
    # 3. 高相关性过滤
    corr_matrix = np.corrcoef(current_X, rowvar=False)
    # 处理对角线或常数方差列可能产生的 NaN
    np.nan_to_num(corr_matrix, copy=False, nan=0.0)
    corr_matrix_abs = np.abs(corr_matrix)
    upper = np.triu(corr_matrix_abs, k=1)


    variances = np.var(current_X, axis=0)
    to_drop_indices_relative = set()
    # for i in range(upper.shape[1]):
    #     # 如果当前列已经被标记为删除，则跳过，避免重复检查
    #     if i in to_drop_indices_relative:
    #         continue
    #     for j in range(i + 1, upper.shape[1]):
    #         if upper[i, j] > correlation_threshold:
    #             # 默认移除后面的特征
    #             to_drop_indices_relative.add(j)
    # 遍历所有特征对
    for i in range(corr_matrix_abs.shape[0]):
        if i in to_drop_indices_relative:
            continue
        for j in range(i + 1, corr_matrix_abs.shape[1]):
            if j in to_drop_indices_relative:
                continue
            if corr_matrix_abs[i, j] > correlation_threshold:
                # 选择方差较小的特征进行移除
                if variances[i] >= variances[j]:
                    to_drop_indices_relative.add(j)
                else:
                    to_drop_indices_relative.add(i)
                    break  # 跳出内层循环，因为i已经被标记删除

    
    # keep_indices_step3_relative 是相对于当前 current_X 的索引
    keep_indices_step3_relative = [i for i in range(current_X.shape[1]) if i not in to_drop_indices_relative]
    num_removed_corr = current_X.shape[1] - len(keep_indices_step3_relative)

    if num_removed_corr > 0:
        current_X = current_X[:, keep_indices_step3_relative]
        # 最后一次用相对索引更新绝对索引跟踪器
        absolute_indices = absolute_indices[keep_indices_step3_relative]
        logger.info(f"移除 {num_removed_corr} 个高相关({correlation_threshold})列后，形状: {current_X.shape}")

    logger.info(f"描述符处理完成，最终形状: {current_X.shape}")
    
    # 将最终的绝对索引数组转换为列表返回
    return current_X, absolute_indices.tolist()