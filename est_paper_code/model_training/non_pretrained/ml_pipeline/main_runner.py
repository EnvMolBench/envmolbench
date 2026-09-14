# mypackage/main_runner.py (New Class-based version)
import logging
from pathlib import Path
import pandas as pd
import numpy as np
import gc
import os
import torch
from functools import partial
from typing import Dict, Optional, Union, Any
from gnn_suite.models import GNN,GCN
from .data_splitter import DataSplitter
from .config import (
    DEFAULT_RANDOM_SEED,
    REGRESSION_MODEL_CLASSES, CLASSIFICATION_MODEL_CLASSES,
    get_feature_generator_map, INTEGER_HYPERPARAMS,
    DEFAULT_MAX_EVALS, DEFAULT_HYPEROPT_EARLY_STOP, HYPEROPT_TIMEOUT_SECONDS,
    MODELS_REQUIRING_SCALING, FEATURES_REQUIRING_SCALING
)
from .utils import (
    prepare_and_clean_hyperparameters, append_to_csv, generate_output_paths, setup_logger
)
from .feature_engineering import (
    load_or_generate_static_features, _generate_dynamic_features_on_cpu,
    _filter_and_remap_indices, remove_all_zero_columns
)
from .evaluator import evaluate_final_model,calculate_regression_metrics,calculate_classification_metrics
from .hyperopt_search import run_hyperopt_search
# Objective 函数现在直接从 objective.py 导入，但我们会在类中创建一个包装器
from .objective import hyperopt_objective 
from .model_wrapper import ModelWrapper

# --- 新增GNN相关的导入 ---
from gnn_suite.data import SmilesToGraph, get_smiles_tokens, create_gnn_dataloaders
from gnn_suite.models import GNN
from gnn_suite.training import train_gnn_model, predict
from gnn_suite.objective import gnn_hyperopt_objective
logger = logging.getLogger(__name__)

class WorkflowRunner:
    """
    一个封装了完整 QSAR/QSPR 工作流的执行器类。
    管理数据加载、特征生成、模型训练和评估的所有状态和逻辑。
    """
    def __init__(
        self,
        data_name: str,
        input_folder: Union[str, Path],
        model_type: str = 'regression',
        split_type: str = 'scaffold',
        use_cv: bool = False,
        cv_n_splits: int = 5,
        force_regen_static: bool = False,
        iteration: int = 0
    ):
        """
        初始化工作流执行器。

        Args:
            data_name (str): 数据集名称 (不含扩展名)。
            input_folder (Union[str, Path]): 包含数据集CSV的文件夹。
            model_type (str): 'regression' 或 'classification'。
            force_regen_static (bool): 是否强制重新生成静态特征。
            iteration (int): 实验迭代编号，用于区分输出文件。
        """
        self.data_name = data_name
        self.input_folder = Path(input_folder)
        self.model_type = model_type
        self.force_regen_static = force_regen_static
        self.iteration = iteration
        self.split_type = split_type
        self.use_cv = use_cv
        self.cv_n_splits = cv_n_splits

        # 1. 设置路径和日志
        self.paths = self._setup_paths()
        setup_logger(self.paths["log_file"])
        logger.info(f"--- WorkflowRunner for '{data_name}' initialized ---")

        # 2. 加载数据
        self.df, self.smiles, self.labels = self._load_data()

        # 3. 初始化数据划分器
        time_col = 'date' if 'date' in self.df.columns else None
        self.splitter = DataSplitter(self.df, time_col=time_col, cache_path=self.paths["split_cache_pkl"])

        # 4. 获取模型和特征生成器映射
        self.model_classes = REGRESSION_MODEL_CLASSES if model_type == 'regression' else CLASSIFICATION_MODEL_CLASSES
        self.feature_generator_map = get_feature_generator_map()

        # 5. 【消除重复】预加载所有静态特征
        # self.preloaded_static_features = self._preload_features()
        
        # 内部状态
        self.current_hopt_results = {}

        # --- 新增: GNN特定的状态变量 ---
        self.gnn_featurizer = None
        self.graph_data_list = None
        self.gnn_input_dim = None
        self.gnn_edge_dim = 4 # 固定为4，因为我们用的是one-hot键类型
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # self.device = torch.device('cpu')

    def _setup_paths(self) -> Dict[str, Path]:
        """生成并返回所有需要的路径。"""
        # (generate_output_paths 逻辑可以移到这里或保持在 utils)
        # 为了简洁，我们假设 utils.generate_output_paths 已经被更新
        # 我们需要为它提供 split_type 和 cv_n_splits 的占位符，因为这些在运行时才知道
        # 或者修改 generate_output_paths 让它更灵活
        
        # 简化的路径生成
        results_base_folder = self.input_folder
        output_subfolder = results_base_folder / self.data_name
        output_subfolder.mkdir(parents=True, exist_ok=True)
        
        # 使用 iteration 区分结果
        iter_suffix = f"_{self.iteration}"
        # 【新功能】更新跳过逻辑，增加对 split_type 和 cv/single 的检查
        # 我们用一个 'cv_mode' 列来区分 CV 和 single validation
        self.cv_mode_str = f"cv{self.cv_n_splits}" if self.use_cv else "single"

        return {
            "data_path": self.input_folder / f"{self.data_name}.csv",
            "results_data_folder": output_subfolder,
            'predictions_folder': output_subfolder / "predictions",
            "log_file": output_subfolder / f"workflow{iter_suffix}.log",
            "baseline_csv": output_subfolder / f"baseline_metrics{iter_suffix}_{self.split_type}_{self.cv_mode_str}.csv",
            "hyperopt_iter_csv": output_subfolder / f"hyperopt_iterations{iter_suffix}.csv",
            "best_params_csv": output_subfolder / f"best_hyperparameters{iter_suffix}_{self.split_type}_{self.cv_mode_str}.csv",
            # split_cache_pkl 路径现在由 DataSplitter 内部管理，但我们可以提供一个模板
            "split_cache_pkl": output_subfolder / f"split_indices_{self.split_type}_{self.cv_mode_str}.pkl"
        }

    def _load_data(self) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
        """加载数据并返回核心组件。"""
        data_path = self.paths['data_path']
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        logger.info(f"Loading data from {data_path}")
        df = pd.read_csv(data_path)
        smiles = df['smiles']
        labels = np.asarray(df['label'])
        return df, smiles, labels

    def _preload_features(self) -> Dict[str, Any]:
        """【核心】一次性预加载所有静态特征。"""
        logger.info("Pre-loading all static features...")
        preloaded_data = {}
        for fp_name in self.feature_generator_map.keys():
            if fp_name not in ['Morgan', 'Morgan_count']:
                cache_path = self.paths["results_data_folder"] / f"static_features_{fp_name}.csv"
                static_data = load_or_generate_static_features(
                    self.smiles, self.labels, fp_name, cache_path, self.force_regen_static
                )
                preloaded_data[fp_name] = static_data
        logger.info("Static features pre-loading complete.")
        return preloaded_data
    
    def _prepare_gnn_data(self,use_edge_attr: bool):
        """如果尚未处理，则将SMILES转换为图对象列表。"""
        logger.info("首次为GNN准备图数据...")
        df_copy = self.df.copy()
        df_copy['symbols'] = df_copy['smiles'].apply(get_smiles_tokens)
        
        self.gnn_featurizer = SmilesToGraph(df_copy['symbols'].tolist(), use_edge_attr)
        self.gnn_input_dim = self.gnn_featurizer.get_input_dim()
        
        self.graph_data_list = df_copy.apply(
            lambda row: self.gnn_featurizer(row['smiles'], row['label']), axis=1
        ).dropna().tolist()
        logger.info(f"图数据准备完成。共 {len(self.graph_data_list)} 个有效图。")
        if use_edge_attr:
            logger.info(f"GNN输入维度: {self.gnn_input_dim}, 边维度: {self.gnn_edge_dim}")
        else:
            logger.info(f"GCN输入维度: {self.gnn_input_dim}, 边维度: 0 (未使用边特征)")

    def run_baseline_evaluation(self):
        """
        执行基线评估。
        
        Args:
            split_type (str): 使用的数据划分类型 ('scaffold', 'random', 'time')。
        """
        logger.info(f"===== Starting Baseline Evaluation (Split: {self.split_type}) =====")

        # 1. 获取划分
        if self.split_type == 'scaffold':
            split_indices = self.splitter.get_scaffold_train_val_test_split()
        elif self.split_type == 'random':
            split_indices = self.splitter.get_random_train_val_test_split()
        elif self.split_type == 'time':
            split_indices = self.splitter.get_time_train_val_test_split()
        elif self.split_type == 'butina':
            split_indices = self.splitter.get_butina_train_val_test_split()
        elif self.split_type == 'maxmin':
            split_indices = self.splitter.get_maxmin_train_val_test_split()
        else:
            raise ValueError(f"Unknown split type: {self.split_type}")

        # 读取已存在的基线结果以避免重复工作
        existing_df = pd.DataFrame()
        if self.paths["baseline_csv"].exists():
            try:
                existing_df = pd.read_csv(self.paths["baseline_csv"])
            except Exception as e:
                logger.warning(f"Could not read existing baseline CSV: {e}")
        
        # 2. 遍历特征和模型
        for fp_name in self.feature_generator_map.keys():
            is_dynamic = fp_name in ['Morgan', 'Morgan_count']
            
            # 准备特征
            try:
                if is_dynamic:
                    # 对于动态特征，在循环内即时生成
                    fp_gen = self.feature_generator_map[fp_name]()
                    feats, v_indices = _generate_dynamic_features_on_cpu(self.smiles.tolist(), fp_gen)
                    if not feats: continue
                    X_raw = np.vstack(feats).astype(np.float32)
                    X, y = remove_all_zero_columns(X_raw), self.labels[v_indices]
                    current_split = _filter_and_remap_indices(split_indices, v_indices)
                else:
                    # 对于静态特征，直接从预加载的字典中获取
                    static_data = self.preloaded_static_features.get(fp_name)
                    if static_data is None: continue
                    X, y = static_data
                    current_split = split_indices
            except Exception as e:
                logger.error(f"Error preparing features for baseline '{fp_name}': {e}", exc_info=True)
                continue

            # 评估每个模型
            for model_name, model_class in self.model_classes.items():
                
                # 【新功能】更新跳过逻辑，增加对 split_type 的检查
                if not existing_df.empty:
                    # 使用 query 方法使条件更清晰
                    query_str = f"model == '{model_name}' and featuring == '{fp_name}' and split_type == '{self.split_type}'"
                    if not existing_df.query(query_str).empty:
                        logger.info(f"Skipping baseline for {model_name}/{fp_name} with split '{self.split_type}', result exists.")
                        continue
                
                logger.info(f"Running baseline for: {model_name} / {fp_name}")
                try:
                    train_m, valid_m, test_m, _,_,_ = evaluate_final_model(
                        model_name=model_name,
                        fp_name=fp_name,
                        cleaned_best_params={},  # 使用默认参数
                        scaler_type='standard' if model_name in MODELS_REQUIRING_SCALING and fp_name in FEATURES_REQUIRING_SCALING else None,
                        X_all=X,
                        y_all=y,
                        final_split_indices=current_split,
                        task_type=self.model_type,
                        train_on_combined=False,
                        use_early_stopping_final=True
                    )
                    
                    if train_m:
                        wrapper = ModelWrapper(model_name, task_type=self.model_type)
                        result_row = {
                            'data': self.data_name, 'model': model_name, 'featuring': fp_name,
                            'split_type': self.split_type,
                            'default_params': str(wrapper.model.get_params()),
                            **train_m, **valid_m, **test_m
                        }
                        append_to_csv(self.paths["baseline_csv"], result_row, list(result_row.keys()))
                
                except Exception as e_run:
                    logger.error(f"Error running baseline for {model_name}/{fp_name}: {e_run}", exc_info=True)
                finally:
                    gc.collect()

        logger.info(f"===== Baseline Evaluation for '{self.data_name}' Finished =====")

    def run_optimization(
        self,
        hyperparam_space: Dict,
        max_evals: int = DEFAULT_MAX_EVALS,
        early_stop: int = DEFAULT_HYPEROPT_EARLY_STOP,
        timeout: Optional[int] = HYPEROPT_TIMEOUT_SECONDS
    ):
        """
        执行完整的超参数优化流程。
        """
        logger.info(f"===== Starting Hyperparameter Optimization (Split: {self.split_type}, CV: {self.use_cv}) =====")

        # 1. 获取划分策略
        if self.use_cv:
            if self.split_type == 'scaffold': hopt_splits = self.splitter.get_scaffold_cv_splits(self.cv_n_splits)
            elif self.split_type == 'random': hopt_splits = self.splitter.get_random_cv_splits(self.cv_n_splits)
            elif self.split_type == 'time': hopt_splits = self.splitter.get_time_cv_splits(self.cv_n_splits)
            elif self.split_type == 'butina': hopt_splits = self.splitter.get_butina_cv_splits(self.cv_n_splits)
            elif self.split_type == 'maxmin': hopt_splits = self.splitter.get_maxmin_cv_splits(self.cv_n_splits)
            else: raise ValueError(f"Unknown split type: {self.split_type}")
            final_eval_split = hopt_splits[0]
        else:
            if self.split_type == 'scaffold': single_split = self.splitter.get_scaffold_train_val_test_split()
            elif self.split_type == 'random': single_split = self.splitter.get_random_train_val_test_split()
            elif self.split_type == 'time': single_split = self.splitter.get_time_train_val_test_split()
            elif self.split_type == 'butina': single_split = self.splitter.get_butina_train_val_test_split()
            elif self.split_type == 'maxmin': single_split = self.splitter.get_maxmin_train_val_test_split()
            else: raise ValueError(f"Unknown split type: {self.split_type}")
            hopt_splits = [single_split]
            final_eval_split = single_split
        
        existing_df = pd.DataFrame()
        if self.paths["best_params_csv"].exists():
            try: existing_df = pd.read_csv(self.paths["best_params_csv"])
            except Exception as e: logger.warning(f"Could not read existing best params CSV: {e}")

        # 2. 遍历配置进行优化
        for fp_name, feature_config in hyperparam_space.items():
            is_dynamic = fp_name in ['Morgan', 'Morgan_count','Graph']
            if not is_dynamic and self.preloaded_static_features.get(fp_name) is None:
                logger.warning(f"Skipping '{fp_name}' optimization, static features not available.")
                continue

            for model_name, search_space in feature_config.items():
                is_gnn_model = model_name in ['GNN','GCN']
                use_attr = False if model_name =="GCN" else True
                gnn_map = {'GNN': GNN, 'GCN': GCN}
                model_class = gnn_map.get(model_name) if is_gnn_model else None
    
                if not existing_df.empty:
                    query_str = (
                        f"model == '{model_name}' and "
                        f"featuring == '{fp_name}' and "
                        f"split_type == '{self.split_type}' and "
                        f"cv_mode == '{self.cv_mode_str}'"
                    )
                    # print(f"查询字符串: {query_str}")
                    if not existing_df.query(query_str).empty:
                        logger.info(f"Skipping optimization for {model_name}/{fp_name} with split '{self.split_type}' ({self.cv_mode_str}), result exists.")
                        # print(f"Skipping optimization for {model_name}/{fp_name} with split '{self.split_type}' ({self.cv_mode_str}), result exists.")
                        continue

                logger.info(f"--- Optimizing for: {model_name} / {fp_name} (Split: {self.split_type}, Mode: {self.cv_mode_str}) ---")
                if is_gnn_model:
                    # <<< GNN 工作流 >>>
                    self._prepare_gnn_data(use_edge_attr=use_attr) # 确保图数据已准备好
                    objective_fn = partial(
                        gnn_hyperopt_objective,
                        data_list=self.graph_data_list,
                        all_splits=hopt_splits,
                        input_dim=self.gnn_input_dim,
                        edge_dim=self.gnn_edge_dim,
                        device=self.device,
                        task_type=self.model_type,
                        feat_name=fp_name,
                        model_name=model_name,
                        output_log_path=self.paths["hyperopt_iter_csv"],
                        data_name=self.data_name,
                        model_class=model_class
                    )
                else:
                    # 3. 设置并运行 Hyperopt
                    objective_fn = partial(
                        hyperopt_objective,
                        model_class=self.model_classes[model_name],
                        smiles_series_cpu=self.smiles,
                        y_all_labels_cpu=self.labels,
                        preloaded_static_features=self.preloaded_static_features.get(fp_name),
                        fp_func_name=fp_name,
                        all_splits=hopt_splits,
                        output_log_path=self.paths["hyperopt_iter_csv"],
                        data_name=self.data_name,
                        task_type=self.model_type,
                    )

                best_raw_params, trials = run_hyperopt_search(
                    objective_fn, search_space, max_evals, early_stop, DEFAULT_RANDOM_SEED, timeout
                )

                if not best_raw_params:
                    logger.warning(f"No best parameters found for {model_name}/{fp_name}. Skipping final evaluation.")
                    continue
                    
                # 4. 最终评估
                self._final_evaluate_and_save(
                    model_name, fp_name, best_raw_params, trials, final_eval_split)
                gc.collect()

        logger.info(f"===== Hyperparameter Optimization for '{self.data_name}' Finished =====")

    def _final_evaluate_and_save(self, model_name, fp_name, best_raw_params, trials, final_eval_split): # 【新功能】接收额外参数
        """内部辅助函数，用于最终评估和保存结果。"""
        logger.info(f"Performing final evaluation for {model_name}/{fp_name}...")
        is_gnn_model = model_name in ['GNN','GCN']
        gnn_map = {'GNN': GNN, 'GCN': GCN}
        model_class = gnn_map.get(model_name) if is_gnn_model else None

        if is_gnn_model:
            # <<< GNN 最终评估 >>>
            self._evaluate_and_save_gnn(best_raw_params, trials, final_eval_split,model_class)
        else:
            try:
                cleaned_params, scaler_type = prepare_and_clean_hyperparameters(
                    best_raw_params, model_name, fp_name, INTEGER_HYPERPARAMS
                )
                if cleaned_params is None: raise ValueError("Cleaned best params are invalid.")

                # 准备最终评估的数据
                is_dynamic = fp_name in ['Morgan', 'Morgan_count']
                if is_dynamic:
                    radius = best_raw_params.get('radius', 2)
                    length = best_raw_params.get('length', 1024)
                    fp_gen = self.feature_generator_map[fp_name](radius=radius, length=length)
                    feats, v_indices = _generate_dynamic_features_on_cpu(self.smiles.tolist(), fp_gen)
                    X_final_raw = np.vstack(feats).astype(np.float32)
                    X_final, y_final = remove_all_zero_columns(X_final_raw), self.labels[v_indices]
                    eval_indices_remapped = _filter_and_remap_indices(final_eval_split, v_indices)
                else:
                    X_final, y_final = self.preloaded_static_features[fp_name]
                    eval_indices_remapped = final_eval_split

                # 执行评估
                train_m, valid_m, test_m, y_train_pred, y_val_pred, y_test_pred = evaluate_final_model(
                    model_name, fp_name,
                    cleaned_params, scaler_type,
                    X_final, y_final,
                    eval_indices_remapped,
                    self.model_type,
                    train_on_combined=self.use_cv,
                    use_early_stopping_final=not self.use_cv
                )
                train_inds, valid_inds, test_inds = final_eval_split
                # 预测结果保存
                pred_data = pd.DataFrame({
                    'index': np.concatenate([train_inds, valid_inds, test_inds]),
                    'smiles': self.smiles[np.concatenate([train_inds, valid_inds, test_inds])].values,
                    'set': ['train'] * len(train_inds) + ['valid'] * len(valid_inds) + ['test'] * len(test_inds),

                    'true_label': np.concatenate([
                        y_final[train_inds],
                        y_final[valid_inds] if len(valid_inds) > 0 else np.array([]),
                        y_final[test_inds]
                    ]),
                    'predicted_label': np.concatenate([
                        y_train_pred,
                        y_val_pred if len(valid_inds) > 0 else np.array([]),
                        y_test_pred
                    ])
                })
                os.makedirs(self.paths["predictions_folder"], exist_ok=True)
                pred_file_path = self.paths["predictions_folder"] / f"{model_name}_{fp_name}_{self.split_type}_predictions_{self.data_name}.csv"
                pred_data.to_csv(pred_file_path, index=False)
                logger.info(f"Predictions saved to {pred_file_path}")

                # 保存结果
                if train_m:
                    best_loss = trials.best_trial['result']['loss']
                    cv_mode_str = f"cv{self.cv_n_splits}" if self.use_cv else "single"
                    result_data = {
                        'data': self.data_name, 'model': model_name, 'featuring': fp_name,
                        'split_type': self.split_type,  # 使用第一个划分作为标识
                        'cv_mode': cv_mode_str,
                        'best_params': str(best_raw_params),
                        'valid_loss_hopt': best_loss,
                        **train_m, **valid_m, **test_m
                    }
                    append_to_csv(self.paths["best_params_csv"], result_data, list(result_data.keys()))

            except Exception as e:
                logger.error(f"Final evaluation failed for {model_name}/{fp_name}: {e}", exc_info=True)


    def _evaluate_and_save_gnn(self, best_params, trials, split, model_class):
        """专门为GNN执行最终评估和保存结果。"""
        logger.info("--- 开始GNN最终评估 ---")
        
        train_loader, val_loader, test_loader = create_gnn_dataloaders(self.graph_data_list, split)

        model = model_class(
            input_dim=self.gnn_input_dim,
            hidden_dim=int(best_params['hidden_size']),
            output_dim=1,
            num_gnn_layers=int(best_params['num_gnn_layers']),
            dropout_rate=best_params['drop_rate'],
            edge_feature_dim=self.gnn_edge_dim
        )
        
        optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=best_params['lr'], 
            weight_decay=best_params['weight_decay']
        )

        # 使用更长的epoch和patience进行最终训练
        best_model, _ = train_gnn_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=self.device,
            task_type=self.model_type,
            num_epochs=6000, # Final training epochs
            patience=100     # Final training patience
        )
        model_name = model_class.__name__
        torch.save(best_model.state_dict(), self.paths["results_data_folder"] / f"{model_name}_best_model_{self.data_name}.pt")
        # 在所有数据子集上进行预测
        train_preds, train_trues = predict(best_model, train_loader, self.device, self.model_type)
        valid_preds, valid_trues = predict(best_model, val_loader, self.device, self.model_type)
        test_preds, test_trues = predict(best_model, test_loader, self.device, self.model_type)
        
        train_inds, valid_inds, test_inds = split
        # 预测结果保存
        pred_data = pd.DataFrame({
            'index': np.concatenate([train_inds, valid_inds, test_inds]),
            'smiles': self.smiles[np.concatenate([train_inds, valid_inds, test_inds])].values,
            'set': ['train'] * len(train_inds) + ['valid'] * len(valid_inds) + ['test'] * len(test_inds),

            'true_label': np.concatenate([
                train_trues,
                valid_trues if len(valid_inds) > 0 else np.array([]),
                test_trues
            ]),
            'predicted_label': np.concatenate([
                train_preds,
                valid_preds if len(valid_inds) > 0 else np.array([]),
                test_preds
            ])
        })
        os.makedirs(self.paths["predictions_folder"], exist_ok=True)
        pred_file_path = self.paths["predictions_folder"] / f"{model_name}_graph_{self.split_type}_predictions_{self.data_name}.csv"
        pred_data.to_csv(pred_file_path, index=False)
        logger.info(f"Predictions saved to {pred_file_path}")

        # 计算指标
        metrics_calculator = calculate_regression_metrics if self.model_type == 'regression' else calculate_classification_metrics
        train_metrics = metrics_calculator(train_trues, train_preds, 'train')
        valid_metrics = metrics_calculator(valid_trues, valid_preds, 'valid')
        test_metrics = metrics_calculator(test_trues, test_preds, 'test')

        # 保存结果
        result_data = {
            'data': self.data_name, 'model': model_name, 'featuring': 'Graph',
            'split_type': self.split_type,
            'cv_mode': self.cv_mode_str,
            'best_params': str(best_params),
            'valid_loss_hopt': trials.best_trial['result']['loss'],
            **train_metrics, **valid_metrics, **test_metrics
        }
        append_to_csv(self.paths["best_params_csv"], result_data, list(result_data.keys()))
        logger.info(f"GNN最终结果: {result_data}")