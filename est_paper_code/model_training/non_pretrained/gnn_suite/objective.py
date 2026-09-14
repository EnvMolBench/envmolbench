# gnn_suite/objective.py
import logging
import numpy as np
import torch
from hyperopt import STATUS_OK, STATUS_FAIL
from cpu_ml.utils import append_to_csv
import gc
from .models import GNN, GCN
from .data import create_gnn_dataloaders
from .training import train_gnn_model, predict


def gnn_hyperopt_objective(
    params: dict,
    data_list: list,
    all_splits: list,
    input_dim: int,
    edge_dim: int,
    device: torch.device,
    data_name: str,
    model_name: str,
    feat_name: str,
    model_class: type[GNN,GCN],
    output_log_path:str,
    task_type: str
) -> dict:
    """Hyperopt的目标函数，为GNN执行交叉验证并返回平均损失。"""
    result = {'loss': float('inf'), 'status': STATUS_FAIL, 'params': params}
    # 确保整数参数是整数
    int_params = ['hidden_size', 'num_gnn_layers']
    for p in int_params:
        if p in params:
            params[p] = int(params[p])
    try:
        all_val_metrics = []
        for split in all_splits:
            train_loader, val_loader, _ = create_gnn_dataloaders(data_list, split)
            
            model = model_class(
                input_dim=input_dim,
                hidden_dim=params['hidden_size'],
                output_dim=1,
                num_gnn_layers=params['num_gnn_layers'],
                dropout_rate=params['drop_rate'],
                edge_feature_dim=edge_dim
            )
            
            optimizer = torch.optim.Adam(
                model.parameters(), 
                lr=params['lr'], 
                weight_decay=params['weight_decay']
            )
            
            # 使用一个较短的epoch和patience进行超参数搜索
            _, best_val_metric = train_gnn_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                device=device,
                task_type=task_type,
                num_epochs=6000, # Hopt epochs
                patience=10     # Hopt patience
            )
            all_val_metrics.append(best_val_metric)

        # 对于回归(min)，我们直接用均值；对于分类(max)，我们用负均值
        final_loss = np.mean(all_val_metrics)
        result['loss'] = final_loss
        result['status'] = STATUS_OK
    except RuntimeError as e:
        # 【关键修改 2】专门捕获 CUDA OOM
        if "out of memory" in str(e):
            logging.warning(f"CUDA OOM 显存不足，参数: {params}. 已跳过。")
            result['status'] = STATUS_FAIL
            result['loss'] = float('inf')
        else:
            raise e  # 其他严重错误抛出
    finally:
        # 【关键修改 3】确保每次 Trial 结束绝对释放所有废弃显存
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log_header = ['data_name', 'model_name', 'featuring', 'v_loss', 'params', 'ITERATION', 'status']
    append_to_csv(output_log_path, {
        'data_name': data_name, 'model_name': model_name, 'featuring': feat_name,
        'v_loss': result.get('loss', float('inf')),
        'params': str(params),'status': result['status']
    }, log_header)
    gc.collect()

    return result