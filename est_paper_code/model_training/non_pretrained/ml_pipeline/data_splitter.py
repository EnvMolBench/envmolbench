# mypackage/data_splitter.py
import logging
import pandas as pd
import numpy as np
import random
import itertools
import pickle
from pathlib import Path
from typing import List, Tuple, Optional, Iterator, Union, Dict

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit.ML.Cluster import Butina
from rdkit.SimDivFilters import rdSimDivPickers
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, TimeSeriesSplit

from .config import DEFAULT_TEST_SIZE, DEFAULT_VALID_SIZE, DEFAULT_RANDOM_SEED

logger = logging.getLogger(__name__)
RDLogger.DisableLog('rdApp.*')

class DataSplitter:
    """
    一个封装了多种数据划分策略的类。
    
    支持的策略:
    - Scaffold Split (基于分子骨架)
    - Random Split (随机划分，支持分层)
    - Time Split (基于时间戳，用于时序数据)

    每种策略都支持单次划分 (train/valid/test) 和交叉验证 (CV) 模式。
    """

    def __init__(
        self,
        dataset: pd.DataFrame,
        smiles_col: str = 'smiles',
        label_col: str = 'label',
        time_col: Optional[str] = None,
        cache_path: Optional[Union[str, Path]] = None
    ):
        """
        初始化 DataSplitter。

        Args:
            dataset (pd.DataFrame): 包含所有数据的完整 DataFrame。
            smiles_col (str): SMILES 所在的列名。
            label_col (str): 标签所在的列名。
            time_col (Optional[str]): 时间戳所在的列名，用于时间划分。
            cache_path (Optional[Union[str, Path]]): 用于存储和加载划分结果的 Pickle 文件路径。
        """
        self.dataset = dataset
        self.smiles_col = smiles_col
        self.label_col = label_col
        self.time_col = time_col
        self.cache_path = Path(cache_path) if cache_path else None

        self.indices = np.arange(len(self.dataset))
        self.labels = self.dataset[label_col].values
        
        if smiles_col not in self.dataset.columns:
            logger.warning(f"'{smiles_col}' 列不存在，Scaffold Split 将不可用。")
            self.smiles = None
        else:
            self.smiles = self.dataset[smiles_col].tolist()

        if time_col and time_col not in self.dataset.columns:
            raise ValueError(f"指定的时间列 '{time_col}' 在数据集中不存在。")

        # 内部缓存
        self._scaffold_sets: Optional[List[List[int]]] = None
        self._morgan_fps_cache: Dict[tuple, tuple] = {}
        self._butina_cluster_sets_cache: Dict[tuple, List[List[int]]] = {}
        self._cache_data: dict = self._load_cache()

    def _load_cache(self) -> dict:
        if self.cache_path and self.cache_path.exists():
            try:
                with open(self.cache_path, 'rb') as f:
                    data = pickle.load(f)
                logger.info(f"成功从 {self.cache_path} 加载缓存。")
                return data if isinstance(data, dict) else {}
            except Exception as e:
                logger.warning(f"加载缓存文件 {self.cache_path} 失败: {e}")
        return {}

    def _save_cache(self):
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(self.cache_path, 'wb') as f:
                    pickle.dump(self._cache_data, f)
            except Exception as e:
                logger.error(f"保存缓存到 {self.cache_path} 失败: {e}")

    # --- Scaffold Split ---
    @staticmethod
    def _generate_murcko_scaffold(smiles: str, include_chirality: bool = False) -> Optional[str]:
        """为单个 SMILES 生成 Murcko 骨架字符串。"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                # logger.warning(f"无法解析 SMILES 以生成骨架: {smiles}")
                return None
            scaffold = MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
            return scaffold if scaffold else '' # 返回空字符串而不是 None，以便分组
        except Exception as e:
            logger.error(f"为 '{smiles}' 生成骨架时出错: {e}")
            return None

    def _get_scaffold_sets(self) -> List[List[int]]:
        if self._scaffold_sets is not None:
            return self._scaffold_sets
        if self.smiles is None:
            raise ValueError("SMILES 列未提供，无法生成骨架。")
        failed_scaffold_count = 0    
        scaffolds: Dict[str, List[int]] = {}
        for ind, smiles in enumerate(self.smiles):
            scaffold = self._generate_murcko_scaffold(smiles)
            if scaffold is not None: # 包括空字符串骨架 ''
                if scaffold not in scaffolds:
                    scaffolds[scaffold] = [ind]
                else:
                    scaffolds[scaffold].append(ind)
            else:
                failed_scaffold_count += 1
        if failed_scaffold_count > 0:
            logger.warning(f"总共有 {failed_scaffold_count} 个分子未能生成骨架。")
            
        # 按集合大小降序排序骨架组
        scaffolds = {key: sorted(value) for key, value in scaffolds.items()}
        scaffold_sets = [
        scaffold_set for (scaffold, scaffold_set) in sorted(
            scaffolds.items(), key=lambda x: (len(x[1]), x[1][0]), reverse=True)]
        self._scaffold_sets = scaffold_sets
        logger.info(f"成功生成 {len(scaffold_sets)} 个骨架组。")
        return self._scaffold_sets

    def get_scaffold_train_val_test_split(
        self,
        valid_size: float = DEFAULT_VALID_SIZE,
        test_size: float = DEFAULT_TEST_SIZE
    ) -> Tuple[List[int], List[int], List[int]]:
        cache_key = f"scaffold_single_{valid_size}_{test_size}"
        if cache_key in self._cache_data:
            return self._cache_data[cache_key]

        scaffold_sets = self._get_scaffold_sets()
        train_size = 1.0 - valid_size - test_size
        train_cutoff = int(train_size * len(self.dataset))
        valid_cutoff = int((train_size + valid_size) * len(self.dataset))
        
        train_inds, valid_inds, test_inds = [], [], []

        logger.info("根据骨架组分配索引到训练/验证/测试集...")
        for scaffold_set in scaffold_sets:
            if len(train_inds) + len(scaffold_set) > train_cutoff:
                if len(train_inds) + len(valid_inds) + len(scaffold_set) > valid_cutoff:
                    test_inds += scaffold_set
                else:
                    valid_inds += scaffold_set
            else:
                train_inds += scaffold_set
        
        split = (sorted(train_inds), sorted(valid_inds), sorted(test_inds))
        self._cache_data[cache_key] = split
        self._save_cache()
        return split

    def get_scaffold_cv_splits(
        self, n_splits: int = 5, test_size: float = DEFAULT_TEST_SIZE, seed: int = DEFAULT_RANDOM_SEED
    ) -> List[Tuple[List[int], List[int], List[int]]]:
        cache_key = f"scaffold_cv_{n_splits}_{test_size}_{seed}"
        if cache_key in self._cache_data:
            return self._cache_data[cache_key]

        scaffold_sets = self._get_scaffold_sets()
        random.seed(seed)
        scaffold_sets_shuffled = random.sample(scaffold_sets, len(scaffold_sets))
        
        test_cutoff = int(test_size * len(self.dataset))
        test_inds, train_val_sets = [], []
        current_size = 0
        for sset in scaffold_sets_shuffled:
            if current_size + len(sset) <= test_cutoff:
                test_inds.extend(sset)
                current_size += len(sset)
            else:
                train_val_sets.append(sset)

        folds: List[List[int]] = [[] for _ in range(n_splits)]
        fold_sizes = [0] * n_splits
        for sset in train_val_sets:
            smallest_fold_idx = min(range(n_splits), key=lambda i: fold_sizes[i])
            folds[smallest_fold_idx].extend(sset)
            fold_sizes[smallest_fold_idx] += len(sset)

        splits = []
        for i in range(n_splits):
            val_inds = folds[i]
            train_inds = list(itertools.chain.from_iterable(folds[j] for j in range(n_splits) if i != j))
            splits.append((sorted(train_inds), sorted(val_inds), sorted(test_inds)))

        self._cache_data[cache_key] = splits
        self._save_cache()
        return splits

    # --- Random Split ---
    def get_random_train_val_test_split(
        self,
        valid_size: float = DEFAULT_VALID_SIZE,
        test_size: float = DEFAULT_TEST_SIZE,
        seed: int = DEFAULT_RANDOM_SEED
    ) -> Tuple[List[int], List[int], List[int]]:
        cache_key = f"random_single_{valid_size}_{test_size}_{seed}"
        if cache_key in self._cache_data:
            return self._cache_data[cache_key]

        is_classification = len(np.unique(self.labels)) < 10
        stratify_y = self.labels if is_classification else None
        
        train_val_inds, test_inds = train_test_split(
            self.indices, test_size=test_size, random_state=seed, stratify=stratify_y
        )
        
        # 调整验证集比例以适应剩余数据
        remaining_size = 1.0 - test_size
        relative_valid_size = valid_size / remaining_size
        
        stratify_y_train_val = self.labels[train_val_inds] if is_classification else None
        train_inds, valid_inds = train_test_split(
            train_val_inds, test_size=relative_valid_size, random_state=seed, stratify=stratify_y_train_val
        )
        
        split = (sorted(train_inds.tolist()), sorted(valid_inds.tolist()), sorted(test_inds.tolist()))
        self._cache_data[cache_key] = split
        self._save_cache()
        return split

    def get_random_cv_splits(
        self, n_splits: int = 5, test_size: float = DEFAULT_TEST_SIZE, seed: int = DEFAULT_RANDOM_SEED
    ) -> List[Tuple[List[int], List[int], List[int]]]:
        cache_key = f"random_cv_{n_splits}_{test_size}_{seed}"
        if cache_key in self._cache_data:
            return self._cache_data[cache_key]
        
        is_classification = len(np.unique(self.labels)) < 10
        stratify_y = self.labels if is_classification else None
        
        train_val_indices, test_indices = train_test_split(
            self.indices, test_size=test_size, random_state=seed, stratify=stratify_y
        )
        
        y_train_val = self.labels[train_val_indices]
        if is_classification:
            kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        else:
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        
        splits = []
        for train_rel_idx, val_rel_idx in kf.split(train_val_indices, y_train_val):
            train_abs_idx = train_val_indices[train_rel_idx]
            val_abs_idx = train_val_indices[val_rel_idx]
            splits.append((sorted(train_abs_idx.tolist()), sorted(val_abs_idx.tolist()), sorted(test_indices.tolist())))
        
        self._cache_data[cache_key] = splits
        self._save_cache()
        return splits

    # --- Time Split ---
    def get_time_train_val_test_split(
        self,
        valid_size: float = DEFAULT_VALID_SIZE,
        test_size: float = DEFAULT_TEST_SIZE
    ) -> Tuple[List[int], List[int], List[int]]:
        if not self.time_col: raise ValueError("Time column not specified for time split.")
        cache_key = f"time_single_{valid_size}_{test_size}"
        if cache_key in self._cache_data: return self._cache_data[cache_key]

        sorted_indices = self.dataset.sort_values(by=self.time_col).index.to_numpy()
        n = len(sorted_indices)
        
        test_cutoff = int(n * (1 - test_size))
        valid_cutoff = int(n * (1 - test_size - valid_size))

        test_inds = sorted_indices[test_cutoff:]
        valid_inds = sorted_indices[valid_cutoff:test_cutoff]
        train_inds = sorted_indices[:valid_cutoff]

        split = (sorted(train_inds.tolist()), sorted(valid_inds.tolist()), sorted(test_inds.tolist()))
        self._cache_data[cache_key] = split
        self._save_cache()
        return split

    def get_time_cv_splits(
        self, n_splits: int = 5, test_size: float = DEFAULT_TEST_SIZE
    ) -> List[Tuple[List[int], List[int], List[int]]]:
        if not self.time_col: raise ValueError("Time column not specified for time split.")
        cache_key = f"time_cv_{n_splits}_{test_size}"
        if cache_key in self._cache_data: return self._cache_data[cache_key]

        sorted_indices = self.dataset.sort_values(by=self.time_col).index.to_numpy()
        n = len(sorted_indices)
        
        # 1. 首先分离出最终的测试集，它在CV中永远不变
        test_cutoff = int(n * (1 - test_size))
        test_inds = sorted_indices[test_cutoff:]
        train_val_inds = sorted_indices[:test_cutoff]
        
        # 2. 在剩余的 train_val 数据上应用时序CV
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        splits = []
        # tscv.split 返回的是相对于 train_val_inds 的索引
        for train_rel_idx, val_rel_idx in tscv.split(train_val_inds):
            train_abs_idx = train_val_inds[train_rel_idx]
            val_abs_idx = train_val_inds[val_rel_idx]
            splits.append((sorted(train_abs_idx.tolist()), sorted(val_abs_idx.tolist()), sorted(test_inds.tolist())))

        self._cache_data[cache_key] = splits
        self._save_cache()
        return splits

    # --- Shared fingerprint helper ---
    def _compute_morgan_fps(
        self,
        radius: int = 2,
        n_bits: int = 2048
    ) -> Tuple[list, List[int]]:
        """计算并缓存所有分子的 Morgan 指纹 (ExplicitBitVect)。

        Returns:
            fps: 每个可解析分子的指纹列表。
            valid_indices: 与 fps 一一对应的原始数据集索引。
        """
        if self.smiles is None:
            raise ValueError("SMILES 列未提供，无法计算 Morgan 指纹。")
        cache_key = (radius, n_bits)
        if cache_key in self._morgan_fps_cache:
            return self._morgan_fps_cache[cache_key]

        fps, valid_indices = [], []
        failed = 0
        for idx, smi in enumerate(self.smiles):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                failed += 1
                continue
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
            valid_indices.append(idx)
        if failed:
            logger.warning(f"计算 Morgan 指纹时，{failed} 个分子解析失败并已跳过。")
        self._morgan_fps_cache[cache_key] = (fps, valid_indices)
        return fps, valid_indices

    # --- Butina Split ---
    def _get_butina_cluster_sets(
        self,
        tanimoto_threshold: float = 0.4,
        morgan_radius: int = 2,
        morgan_n_bits: int = 2048
    ) -> Tuple[List[List[int]], List[int]]:
        """计算 Butina 聚类并返回 (cluster_sets, valid_indices)。

        结果缓存于 self._butina_cluster_sets_cache。

        Returns:
            cluster_sets: 按大小降序排列的聚类列表，每个聚类为原始数据集索引的列表。
            valid_indices: 成功计算指纹的分子的原始数据集索引。
        """
        cache_key = (tanimoto_threshold, morgan_radius, morgan_n_bits)
        if cache_key in self._butina_cluster_sets_cache:
            fps, valid_indices = self._compute_morgan_fps(morgan_radius, morgan_n_bits)
            return self._butina_cluster_sets_cache[cache_key], valid_indices

        fps, valid_indices = self._compute_morgan_fps(morgan_radius, morgan_n_bits)
        n = len(fps)

        if n > 5000:
            logger.warning(
                f"Butina 聚类需要计算 {n*(n-1)//2} 个距离值 (约 {n*(n-1)//2*8/1e6:.0f} MB)，"
                f"对于 n={n} 可能较慢且占用大量内存。"
            )

        logger.info(f"正在为 {n} 个分子构建 Tanimoto 距离矩阵...")
        dist_matrix = []
        for i in range(1, n):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            dist_matrix.extend(1.0 - s for s in sims)

        distance_threshold = 1.0 - tanimoto_threshold
        raw_clusters = Butina.ClusterData(dist_matrix, n, distance_threshold, isDistData=True, reordering=False)

        cluster_sets = [
            sorted(valid_indices[local_idx] for local_idx in cluster)
            for cluster in raw_clusters
        ]
        cluster_sets.sort(key=lambda cs: (len(cs), cs[0]), reverse=True)

        if len(cluster_sets) == 1:
            logger.warning(
                "Butina 聚类仅产生 1 个聚类，所有分子将进入训练集。"
                "可尝试增大 tanimoto_threshold 以获得更多聚类。"
            )
        logger.info(f"Butina 聚类完成，共生成 {len(cluster_sets)} 个聚类。")

        self._butina_cluster_sets_cache[cache_key] = cluster_sets
        return cluster_sets, valid_indices

    def get_butina_train_val_test_split(
        self,
        valid_size: float = DEFAULT_VALID_SIZE,
        test_size: float = DEFAULT_TEST_SIZE,
        tanimoto_threshold: float = 0.4,
        morgan_radius: int = 2,
        morgan_n_bits: int = 2048
    ) -> Tuple[List[int], List[int], List[int]]:
        """基于 Butina 聚类的数据集划分。

        整个聚类被整体分配到同一个划分中，防止化学相似分子跨越训练/测试边界。

        Args:
            valid_size: 验证集比例，默认 0.1。
            test_size: 测试集比例，默认 0.1。
            tanimoto_threshold: Butina 相似度阈值（非距离），默认 0.4。
            morgan_radius: Morgan 指纹半径，默认 2。
            morgan_n_bits: Morgan 指纹位数，默认 2048。

        Returns:
            (train_indices, valid_indices, test_indices) 各为排序后的整数列表。

        Notes:
            - 无效 SMILES 的分子被排除在所有划分之外。
            - 若 Butina 仅产生 1 个聚类，valid/test 将为空列表。
        """
        cache_key = f"butina_single_{valid_size}_{test_size}_{tanimoto_threshold}_{morgan_radius}_{morgan_n_bits}"
        if cache_key in self._cache_data:
            return self._cache_data[cache_key]

        cluster_sets, _ = self._get_butina_cluster_sets(tanimoto_threshold, morgan_radius, morgan_n_bits)
        train_size = 1.0 - valid_size - test_size
        train_cutoff = int(train_size * len(self.dataset))
        valid_cutoff = int((train_size + valid_size) * len(self.dataset))

        train_inds, valid_inds, test_inds = [], [], []
        for cluster_set in cluster_sets:
            if len(train_inds) + len(cluster_set) > train_cutoff:
                if len(train_inds) + len(valid_inds) + len(cluster_set) > valid_cutoff:
                    test_inds += cluster_set
                else:
                    valid_inds += cluster_set
            else:
                train_inds += cluster_set

        split = (sorted(train_inds), sorted(valid_inds), sorted(test_inds))
        self._cache_data[cache_key] = split
        self._save_cache()
        return split

    def get_butina_cv_splits(
        self,
        n_splits: int = 5,
        test_size: float = DEFAULT_TEST_SIZE,
        seed: int = DEFAULT_RANDOM_SEED,
        tanimoto_threshold: float = 0.4,
        morgan_radius: int = 2,
        morgan_n_bits: int = 2048
    ) -> List[Tuple[List[int], List[int], List[int]]]:
        """基于 Butina 聚类的交叉验证划分。

        固定测试集通过贪心填充聚类确定，剩余聚类被均匀分配到 n_splits 个折叠中。
        每个折叠的测试集相同。

        Args:
            n_splits: 交叉验证折叠数，默认 5。
            test_size: 最终测试集比例，默认 0.1。
            seed: 随机种子，用于打乱聚类顺序，默认 42。
            tanimoto_threshold: Butina 相似度阈值，默认 0.4。
            morgan_radius: Morgan 指纹半径，默认 2。
            morgan_n_bits: Morgan 指纹位数，默认 2048。

        Returns:
            包含 n_splits 个 (train, valid, test) 元组的列表。
        """
        cache_key = f"butina_cv_{n_splits}_{test_size}_{seed}_{tanimoto_threshold}_{morgan_radius}_{morgan_n_bits}"
        if cache_key in self._cache_data:
            return self._cache_data[cache_key]

        cluster_sets, _ = self._get_butina_cluster_sets(tanimoto_threshold, morgan_radius, morgan_n_bits)
        random.seed(seed)
        cluster_sets_shuffled = random.sample(cluster_sets, len(cluster_sets))

        test_cutoff = int(test_size * len(self.dataset))
        test_inds, train_val_sets = [], []
        current_size = 0
        for cset in cluster_sets_shuffled:
            if current_size + len(cset) <= test_cutoff:
                test_inds.extend(cset)
                current_size += len(cset)
            else:
                train_val_sets.append(cset)

        if len(train_val_sets) < n_splits:
            logger.warning(
                f"Butina 聚类仅有 {len(train_val_sets)} 个聚类可用于 {n_splits} 个折叠，"
                f"部分折叠的验证集可能为空。"
            )

        folds: List[List[int]] = [[] for _ in range(n_splits)]
        fold_sizes = [0] * n_splits
        for cset in train_val_sets:
            smallest = min(range(n_splits), key=lambda i: fold_sizes[i])
            folds[smallest].extend(cset)
            fold_sizes[smallest] += len(cset)

        splits = []
        for i in range(n_splits):
            val_inds = folds[i]
            train_inds = list(itertools.chain.from_iterable(folds[j] for j in range(n_splits) if j != i))
            splits.append((sorted(train_inds), sorted(val_inds), sorted(test_inds)))

        self._cache_data[cache_key] = splits
        self._save_cache()
        return splits

    # --- MaxMin Split ---
    def get_maxmin_train_val_test_split(
        self,
        valid_size: float = DEFAULT_VALID_SIZE,
        test_size: float = DEFAULT_TEST_SIZE,
        seed: int = DEFAULT_RANDOM_SEED,
        morgan_radius: int = 2,
        morgan_n_bits: int = 2048
    ) -> Tuple[List[int], List[int], List[int]]:
        """基于 MaxMin 多样性选择的数据集划分。

        测试集通过在全部分子中选取化学空间覆盖最广的子集确定；
        验证集在剩余分子中再次通过 MaxMin 选取；训练集为剩余分子。
        使用 RDKit 的 LazyPick，避免预计算完整 O(n²) 距离矩阵。

        Args:
            valid_size: 验证集比例，默认 0.1。
            test_size: 测试集比例，默认 0.1。
            seed: 传递给 MaxMinPicker 的随机种子，默认 42。
            morgan_radius: Morgan 指纹半径，默认 2。
            morgan_n_bits: Morgan 指纹位数，默认 2048。

        Returns:
            (train_indices, valid_indices, test_indices) 各为排序后的整数列表。

        Notes:
            - 无效 SMILES 的分子被排除在所有划分之外。
            - 若数据集过小 (n_test + n_val >= n_valid)，降级为顺序分配。
        """
        cache_key = f"maxmin_single_{valid_size}_{test_size}_{seed}_{morgan_radius}_{morgan_n_bits}"
        if cache_key in self._cache_data:
            return self._cache_data[cache_key]

        fps, valid_indices = self._compute_morgan_fps(morgan_radius, morgan_n_bits)
        n_fp = len(fps)
        n_test = max(1, int(test_size * len(self.dataset)))
        n_val = max(1, int(valid_size * len(self.dataset)))

        if n_test + n_val >= n_fp:
            logger.warning(
                f"数据集过小 (n_fp={n_fp}, n_test={n_test}, n_val={n_val})，"
                f"MaxMin 划分降级为顺序分配。"
            )
            test_orig = sorted(valid_indices[i] for i in range(n_test))
            val_orig = sorted(valid_indices[i] for i in range(n_test, n_test + n_val))
            train_orig = sorted(valid_indices[i] for i in range(n_test + n_val, n_fp))
            split = (train_orig, val_orig, test_orig)
            self._cache_data[cache_key] = split
            self._save_cache()
            return split

        picker = rdSimDivPickers.MaxMinPicker()

        def _dist_full(i, j):
            return 1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j])

        test_local = list(picker.LazyPick(_dist_full, n_fp, n_test, firstPicks=[], seed=seed))
        test_local_set = set(test_local)

        remaining_local = [i for i in range(n_fp) if i not in test_local_set]
        remaining_fps = [fps[i] for i in remaining_local]
        n_remaining = len(remaining_fps)

        def _dist_remaining(i, j):
            return 1.0 - DataStructs.TanimotoSimilarity(remaining_fps[i], remaining_fps[j])

        val_in_remaining = list(picker.LazyPick(_dist_remaining, n_remaining, n_val, firstPicks=[], seed=seed))
        val_in_remaining_set = set(val_in_remaining)

        val_local = [remaining_local[i] for i in val_in_remaining]
        train_local = [remaining_local[i] for i in range(n_remaining) if i not in val_in_remaining_set]

        test_orig = sorted(valid_indices[i] for i in test_local)
        val_orig = sorted(valid_indices[i] for i in val_local)
        train_orig = sorted(valid_indices[i] for i in train_local)

        split = (train_orig, val_orig, test_orig)
        self._cache_data[cache_key] = split
        self._save_cache()
        return split

    def get_maxmin_cv_splits(
        self,
        n_splits: int = 5,
        test_size: float = DEFAULT_TEST_SIZE,
        seed: int = DEFAULT_RANDOM_SEED,
        morgan_radius: int = 2,
        morgan_n_bits: int = 2048
    ) -> List[Tuple[List[int], List[int], List[int]]]:
        """基于 MaxMin 多样性选择的交叉验证划分。

        固定测试集从全部分子中通过 MaxMin 选取。对于每个折叠，验证集独立地从
        pool（非测试集分子）中通过 MaxMin 选取（使用 seed+fold_idx 作为种子）。
        不同折叠的验证集允许重叠——确保每个折叠的验证集都具有最强的化学空间覆盖保证。

        Args:
            n_splits: 交叉验证折叠数，默认 5。
            test_size: 最终测试集比例，默认 0.1。
            seed: 基础随机种子，折叠 i 使用 seed+i，默认 42。
            morgan_radius: Morgan 指纹半径，默认 2。
            morgan_n_bits: Morgan 指纹位数，默认 2048。

        Returns:
            包含 n_splits 个 (train, valid, test) 元组的列表。

        Notes:
            - 不同折叠的验证集不保证互斥（与 scaffold/Butina CV 不同）。
            - 所有折叠共享相同的测试集。
            - 无效 SMILES 的分子被排除。
        """
        cache_key = f"maxmin_cv_{n_splits}_{test_size}_{seed}_{morgan_radius}_{morgan_n_bits}"
        if cache_key in self._cache_data:
            return self._cache_data[cache_key]

        fps, valid_indices = self._compute_morgan_fps(morgan_radius, morgan_n_bits)
        n_fp = len(fps)
        n_test = max(1, int(test_size * len(self.dataset)))

        picker = rdSimDivPickers.MaxMinPicker()

        def _dist_full(i, j):
            return 1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j])

        test_local = list(picker.LazyPick(_dist_full, n_fp, n_test, firstPicks=[], seed=seed))
        test_local_set = set(test_local)
        test_orig = sorted(valid_indices[i] for i in test_local)

        pool_local = [i for i in range(n_fp) if i not in test_local_set]
        pool_fps = [fps[i] for i in pool_local]
        n_pool = len(pool_fps)
        n_val_per_fold = n_pool // n_splits

        if n_val_per_fold == 0:
            logger.warning(
                f"pool 过小 (n_pool={n_pool}, n_splits={n_splits})，"
                f"MaxMin CV 各折叠验证集将为空。"
            )

        splits = []
        for fold_idx in range(n_splits):
            if n_val_per_fold > 0:
                _pool_fps = pool_fps  # closure capture

                def _dist_pool(i, j, _fps=_pool_fps):
                    return 1.0 - DataStructs.TanimotoSimilarity(_fps[i], _fps[j])

                val_in_pool = list(picker.LazyPick(
                    _dist_pool, n_pool, n_val_per_fold, firstPicks=[], seed=seed + fold_idx
                ))
                val_in_pool_set = set(val_in_pool)
            else:
                val_in_pool = []
                val_in_pool_set = set()

            train_in_pool = [i for i in range(n_pool) if i not in val_in_pool_set]
            val_orig = sorted(valid_indices[pool_local[i]] for i in val_in_pool)
            train_orig = sorted(valid_indices[pool_local[i]] for i in train_in_pool)
            splits.append((train_orig, val_orig, test_orig))

        self._cache_data[cache_key] = splits
        self._save_cache()
        return splits