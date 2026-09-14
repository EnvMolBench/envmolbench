# -*- coding: utf-8 -*-

import pandas as pd
from rdkit import Chem
from rdkit.Chem import SaltRemover
import numpy as np
from rdkit import RDLogger
import logging
import os
import sys
from typing import Optional, Union, Tuple # 用于类型提示

logger = logging.getLogger(__name__)

RDLogger.DisableLog('rdApp.*') # 禁用 RDKit C++ 日志

# --- 2. 核心 SMILES 标准化函数 (增加 remove_stereo 参数) ---

def standardize_smiles(smiles: str,
                       remover: SaltRemover.SaltRemover,
                       remove_stereo: bool = False  # 新增参数：是否移除立体化学信息
                       ) -> Optional[str]:
    """
    对单个SMILES进行解析、去盐、（可选去立体化学）、规范化处理。

    Args:
        smiles (str): 输入的SMILES字符串。
        remover (SaltRemover.SaltRemover): RDKit的去盐工具实例。
        remove_stereo (bool): 如果为 True，则移除分子中的立体化学信息。默认为 False。

    Returns:
        Optional[str]: 成功则返回规范化的SMILES，否则返回None。
    """
    if not isinstance(smiles, str) or not smiles:
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning(f"无法解析SMILES: '{smiles}'")
            return None

        # 去盐
        mol_desalted = remover.StripMol(mol, dontRemoveEverything=True)
        if mol_desalted is None:
             logger.warning(f"去盐后分子对象为空: '{smiles}'")
             return None

        # 新增：如果需要，移除立体化学信息
        if remove_stereo:
            try:
                Chem.RemoveStereochemistry(mol_desalted)
                logger.debug(f"移除了SMILES '{smiles}' 的立体化学信息。") # Debug级别日志
            except Exception as stereo_err:
                # 理论上 RemoveStereochemistry 不太可能出错，但以防万一
                logger.warning(f"移除 '{smiles}' 的立体化学信息时发生错误: {stereo_err}")
                # 即使移除失败，通常也可以继续尝试规范化

        # 规范化
        # MolToSmiles 默认保留立体化学，如果上面移除了，这里就不会有
        canonical_smiles = Chem.MolToSmiles(mol_desalted, canonical=True)

        # 检查多组分
        if '.' in canonical_smiles:
             logger.warning(f"规范化后仍为多组分: '{smiles}' -> '{canonical_smiles}'")
             return None

        return canonical_smiles

    except Exception as e:
        # RDKit 可能在 MolFromSmiles 或 MolToSmiles 中因为价态等问题抛出异常
        logger.error(f"处理SMILES '{smiles}' 时发生异常: {e}")
        return None


# --- 3. 主数据处理函数 (增加 remove_stereo 参数) ---

def clean_chemical_data(input_path: str,
                          output_path: str,
                          smiles_col: str = 'smiles',
                          label_col: str = 'label',
                          sheet_name: Union[int, str, None] = 0,
                          remove_stereo: bool = False # 新增参数
                          ) -> Tuple[bool, int]:
    """
    加载、清洗和标准化化学数据 (SMILES 和标签)。

    步骤:
    1. 加载数据 (Excel 或 CSV)。
    2. 基础清洗 (删除空值)。
    3. 标准化 SMILES (去盐、可选去立体化学、规范化、过滤多组分、处理无效)。
    4. 去重 (基于标准化 SMILES 和标签)。
    5. 格式化并保存结果。

    Args:
        input_path (str): 输入文件路径 (.xlsx 或 .csv)。
        output_path (str): 输出 CSV 文件路径。
        smiles_col (str): SMILES 列名。
        label_col (str): 标签列名。
        sheet_name (Union[int, str, None]): Excel 工作表名或索引，None 表示所有表。
        remove_stereo (bool): 是否在标准化过程中移除立体化学信息。默认为 False。

    Returns:
        Tuple[bool, int]: (处理是否成功, 清洗后数据行数)
    """
    logger.info(f"--- 开始处理任务 ---")
    logger.info(f"输入文件: {input_path}")
    logger.info(f"输出文件: {output_path}")
    logger.info(f"移除立体化学信息: {'是' if remove_stereo else '否'}") # 记录选项

    if not os.path.exists(input_path):
        logger.error(f"错误: 输入文件未找到 '{input_path}'")
        return False, 0

    # --- 加载数据 (保持不变) ---
    try:
        if input_path.lower().endswith('.xlsx'):
            df = pd.read_excel(input_path, sheet_name=sheet_name)
            if isinstance(df, dict):
                logger.info(f"读取了多个工作表，将合并它们。")
                df = pd.concat(df.values(), ignore_index=True)
        elif input_path.lower().endswith('.csv'):
            df = pd.read_csv(input_path)
        else:
            logger.error(f"错误: 不支持的文件类型 '{input_path}'. 仅支持 .xlsx 和 .csv。")
            return False, 0
        initial_rows = len(df)
        logger.info(f"成功加载 {initial_rows} 行数据。")
    except Exception as e:
        logger.error(f"加载文件 '{input_path}' 时出错: {e}")
        return False, 0

    # --- 检查必需列 (保持不变) ---
    if smiles_col not in df.columns or label_col not in df.columns:
        logger.error(f"错误: 输入数据缺少必需列 '{smiles_col}' 或 '{label_col}'。")
        return False, 0

    # --- 基础清洗 (保持不变) ---
    df.dropna(subset=[smiles_col, label_col], inplace=True)
    df = df[df[smiles_col].astype(str).str.strip() != ""]
    rows_after_na = len(df)
    logger.info(f"删除包含空值或空白 SMILES/标签的行后，剩余 {rows_after_na} 行 (移除 {initial_rows - rows_after_na} 行)。")
    if df.empty:
        logger.warning("数据在基础清洗后为空，处理终止。")
        return True, 0

    # --- SMILES 标准化 (传递 remove_stereo 参数) ---
    logger.info("开始 SMILES 标准化...")
    remover = SaltRemover.SaltRemover()
    # 在 apply 的 lambda 函数中传递 remove_stereo 参数
    df['_canonical_smiles_'] = df[smiles_col].apply(
        lambda smi: standardize_smiles(smi, remover, remove_stereo=remove_stereo)
    )

    # --- 过滤无效/多组分 SMILES (保持不变) ---
    rows_before_std_filter = len(df)
    df.dropna(subset=['_canonical_smiles_'], inplace=True)
    rows_after_std_filter = len(df)
    logger.info(f"过滤无效/多组分 SMILES 后，剩余 {rows_after_std_filter} 行 (移除 {rows_before_std_filter - rows_after_std_filter} 行)。")
    if df.empty:
        logger.warning("数据在 SMILES 标准化后为空，处理终止。")
        return True, 0

    # --- 去重 (保持不变) ---
    rows_before_dedup = len(df)
    df.drop_duplicates(subset=['_canonical_smiles_', label_col], keep='first', inplace=True)
    rows_after_dedup = len(df)
    logger.info(f"基于标准化 SMILES 和标签去重后，剩余 {rows_after_dedup} 行 (移除 {rows_before_dedup - rows_after_dedup} 行)。")
    rows_before_dedup_1 = len(df)
    df.drop_duplicates(subset=['_canonical_smiles_'], inplace=True, keep=False)
    rows_after_dedup_1 = len(df)
    logger.info(f"基于标准化 SMILES 去重后，剩余 {rows_after_dedup} 行 (移除 {rows_before_dedup_1 - rows_after_dedup_1} 行)。")
    # --- 格式化并保存 (保持不变) ---
    df_final = df[[label_col, '_canonical_smiles_']].rename(columns={'_canonical_smiles_': 'smiles',label_col: 'label'})
    df_final.reset_index(drop=True, inplace=True)

    try:
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            logger.info(f"已创建输出目录: {output_dir}")

        df_final.to_csv(output_path, index=False, encoding='utf-8')
        final_rows = len(df_final)
        logger.info(f"--- 处理成功完成 ---")
        logger.info(f"最终数据包含 {final_rows} 行，已保存至: {output_path}")
        return True, final_rows
    except Exception as e:
        logger.error(f"保存结果到 '{output_path}' 时出错: {e}")
        return False, 0

# --- 4. 示例用法 (增加 remove_stereo 选项) ---
if __name__ == "__main__":
    input_data_path = r'/毒理学/TSHR_agonist_activity_C.xlsx'
    output_data_path_with_stereo = r'/tox/TSHR_agonist_activity_C_clean_with_stereo.csv'
    output_data_path_no_stereo = r'/tox/TSHR_agonist_activity_C_clean_no_stereo.csv'

    # --- 场景 1: 保留立体化学信息 (默认) ---
    print("\n--- 运行场景 1: 保留立体化学信息 ---")
    success1, count1 = clean_chemical_data(
        input_path=input_data_path,
        output_path=output_data_path_with_stereo,
        smiles_col='smiles',
        label_col='label',
        remove_stereo=False # 明确指定为 False (或不传该参数)
    )
    if success1:
        print(f"场景 1 处理成功，生成文件 '{output_data_path_with_stereo}' 包含 {count1} 条记录。")
    else:
        print("场景 1 处理失败。")


    # --- 场景 2: 移除立体化学信息 ---
    print("\n--- 运行场景 2: 移除立体化学信息 ---")
    success2, count2 = clean_chemical_data(
        input_path=input_data_path,
        output_path=output_data_path_no_stereo,
        smiles_col='smiles',
        label_col='label',
        remove_stereo=True # 设置为 True
    )
    if success2:
        print(f"场景 2 处理成功，生成文件 '{output_data_path_no_stereo}' 包含 {count2} 条记录。")
        # 注意：移除立体化学信息后，可能会有更多原本不同的分子变成相同的SMILES，
        # 因此去重后 count2 可能会小于 count1
        if count1 > 0: # 避免除零错误
            print(f"对比：移除立体化学信息后，数据量变化了 {count2 - count1} 行。")
    else:
        print("场景 2 处理失败。")