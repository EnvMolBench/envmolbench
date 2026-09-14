# mypackage/dataloaders.py

import logging
from typing import List, Optional, Callable

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
from torch.utils.data import Dataset
from fastai.vision.all import (
    DataBlock, Transform, TransformBlock, PILImage, 
    RegressionBlock, CategoryBlock, ColReader, Resize, Normalize, 
    aug_transforms, imagenet_stats, ToTensor, IntToFloatTensor
)
from fastai.vision.all import *
# --- GNN 相关导入 ---
try:
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader as PyGDataLoader
except ImportError:
    Data, PyGDataLoader = None, None
    logging.warning("PyTorch Geometric not installed.")

# --- Fast.ai 相关导入 ---
# 【核心修正点】在这里添加 Transform 和 TransformBlock
try:
    from fastai.vision.all import (
        DataBlock, ImageDataLoaders, Transform, TransformBlock, PILImage, 
        RegressionBlock, CategoryBlock, ColReader, Resize, Normalize, 
        aug_transforms, imagenet_stats, ToTensor, IntToFloatTensor, TensorImage
    )
except ImportError:
    DataBlock, PILImage, Transform, TransformBlock = None, None, None, None
    logging.warning("Fast.ai not installed.")

RDLogger.DisableLog('rdApp.*')
logger = logging.getLogger(__name__)

# ===================================================================
# Part 1: SMILES 到特定特征的转换器 (Featurizers)
# ===================================================================

def smiles_to_image(smiles: str, img_size: int = 224) -> Optional[PILImage]:
    logger.debug(f"尝试将SMILES转换为图像: {smiles}")
    if PILImage is None:
        logger.error("Fast.ai未安装, 无法使用smiles_to_image功能。")
        raise ImportError("Fast.ai not installed.")
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning(f"RDKit无法解析SMILES: {smiles}")
            return None
        img = Draw.MolToImage(mol, size=(img_size, img_size), kekulize=True)
        logger.debug(f"成功为SMILES生成图像: {smiles}")
        return img
    except Exception as e:
        logger.error(f"为SMILES '{smiles}' 生成图像时发生未知错误: {e}", exc_info=False)
        return None

# ... (GNN相关的函数 smiles_to_graph, MolecularGraphDataset, create_gnn_dataloader 保持不变) ...
class MolecularGraphDataset(Dataset):
    """一个为GNN准备图数据的PyTorch Dataset。"""
    def __init__(self, smiles_list: List[str], labels: np.ndarray, featurizer: Callable):
        self.smiles_list = smiles_list
        self.labels = labels
        self.featurizer = featurizer

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx: int) -> Optional[tuple]:
        smiles = self.smiles_list[idx]
        graph = self.featurizer(smiles)
        if graph is None:
            return None
        graph.y = torch.tensor(self.labels[idx], dtype=torch.float)
        return graph

def create_gnn_dataloader(
    smiles_list: List[str],
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = True
) -> Optional[PyGDataLoader]:
    """外部接口：创建用于GNN训练的PyTorch Geometric DataLoader。"""
    if PyGDataLoader is None: return None
    dataset = MolecularGraphDataset(smiles_list, labels, featurizer=smiles_to_graph)
    def collate_fn(batch):
        batch = [item for item in batch if item is not None]
        return PyGDataLoader.collate_fn(batch) if batch else None
    return PyGDataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

# ===================================================================
# Part 3: ResNet 的数据加载器 (Data Loading for ResNet via fast.ai)
# ===================================================================
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
import logging

# 假设 smiles_to_image 函数已经定义好
# 假设 logger 已经配置好

def prepare_image_dataset(
    df: pd.DataFrame,
    image_dir: Path, # 使用Path对象，更稳健
    img_size: int = 224,
    force_regenerate: bool = False # 强制重新生成的开关
) -> pd.DataFrame:
    """
    检查或生成分子图片，并在DataFrame中添加图片路径列。

    Args:
        df: 包含SMILES的原始DataFrame。
        image_dir: 存储图片的目录。
        img_size: 图片尺寸。
        force_regenerate: 如果为True，则删除旧图片并全部重新生成。

    Returns:
        一个带有 'image_path' 列的新DataFrame。
    """
    logger.info(f"开始准备图片数据集，目标目录: {image_dir}")
    image_dir.mkdir(exist_ok=True) # 确保目录存在

    if force_regenerate:
        logger.warning("`force_regenerate`为True，将清空并重新生成所有图片！")
        # 清空目录（谨慎操作！）
        for item in image_dir.iterdir():
            item.unlink()

    image_paths = []
    
    # 我们只对需要生成图片的行进行迭代，效率更高
    items_to_process = []
    for row in df.itertuples():
        image_filename = f"mol_{row.Index}.png"
        image_filepath = image_dir / image_filename
        if not image_filepath.exists():
             items_to_process.append(row)
    
    logger.info(f"共 {len(df)} 个分子，其中 {len(items_to_process)} 个需要生成新图片。")

    # 重新遍历整个df来构建最终的路径列表
    for row in tqdm(df.itertuples(), total=len(df), desc="检查/生成图片"):
        image_filename = f"mol_{row.Index}.png"
        image_filepath = image_dir / image_filename
        
        # 只有在文件不存在时才生成它
        if not image_filepath.exists():
            smiles = row.smiles
            pil_img = smiles_to_image(smiles, img_size=img_size)
            if pil_img:
                pil_img.save(image_filepath)
            else:
                logger.warning(f"索引 {row.Index} 的 SMILES '{smiles}' 转换失败。")
        
        # 无论是否生成，都将预期路径添加到列表中
        image_paths.append(str(image_filepath))

    df['image_path'] = image_paths
    # 理论上，如果所有图片都成功生成，就不需要dropna了
    # 但保留它以防万一
    df.dropna(subset=['image_path'], inplace=True)
    
    logger.info("图片数据集准备完成。")
    return df

def create_resnet_dataloaders_fastai(
    df_with_paths: pd.DataFrame, # <--- 输入是处理过的DataFrame
    task_type: str,
    batch_size: int,
    train_idxs: List[int],
    valid_idxs: List[int],
    img_size: int = 224,
) -> Optional[ImageDataLoaders]:
    logger.info("开始根据图片路径创建ResNet DataLoaders...")
    logger.debug(f"训练集索引数: {len(train_idxs)}, 验证集索引数: {len(valid_idxs)}")

    y_block = CategoryBlock if task_type == 'classification' else RegressionBlock

    dblock = DataBlock(
        blocks=(ImageBlock, y_block),
        get_x=ColReader('image_path'), # 直接使用 'image_path' 列
        get_y=ColReader('label'),
        splitter=IndexSplitter(valid_idxs), # IndexSplitter更清晰
        item_tfms=Resize(img_size),
        batch_tfms=[
            *aug_transforms(do_flip=False, p_affine=0.0, p_lighting=0.0),
            Normalize.from_stats(*imagenet_stats, cuda=torch.cuda.is_available())
        ]
    )
    
    logger.info("DataBlock构建完成，正在从DataFrame创建DataLoaders...")
    try:
        # 使用更新过的df_with_paths
        dataloaders = dblock.dataloaders(df_with_paths, bs=batch_size)
        logger.info(
            f"Fast.ai DataLoaders创建成功。训练集: {len(dataloaders.train_ds)}样本, "
            f"验证集: {len(dataloaders.valid_ds)}样本。"
        )
        return dataloaders
    except Exception as e:
        logger.error(f"dblock.dataloaders()调用失败: {e}", exc_info=True)
        return None