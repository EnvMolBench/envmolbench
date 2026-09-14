# gnn_suite/training.py
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from torch_geometric.loader import DataLoader
from sklearn.metrics import root_mean_squared_error, roc_auc_score,log_loss
from typing import Tuple

from .models import GNN # 从同级目录的 models.py 导入
import copy
# --- 早停类和权重初始化 ---
class EarlyStopping:
    # (这里的实现与您 notebook 中的完全相同)
    def __init__(self, patience=10, min_delta=0.0, mode='min', save_model=True):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_value = None
        self.best_model_state = None
        self.early_stop = False
        self.mode = mode
        self.save_model = save_model
        if mode not in ['min', 'max']:
            raise ValueError("mode can only be 'min' or 'max'")

    def __call__(self, metric_value, model=None):
        is_better = False
        if self.best_value is None: is_better = True
        elif self.mode == 'min' and metric_value < self.best_value - self.min_delta: is_better = True
        elif self.mode == 'max' and metric_value > self.best_value + self.min_delta: is_better = True

        if is_better:
            self.best_value = metric_value
            self.counter = 0
            if self.save_model and model is not None:
                self.best_model_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

def init_weights(m: nn.Module):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)

# --- 预测函数 ---
def predict(model: GNN, loader: DataLoader, device: torch.device, task_type: str) -> Tuple[np.ndarray, np.ndarray]:
    """为GNN模型生成预测。"""
    model.eval()
    all_preds, all_trues = [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            # 如果模型有边属性，则传入 edge_attr
            # 更安全的检查方式
            if hasattr(data, 'edge_attr') and data.edge_attr is not None:
                out = model(data.x, data.edge_index, data.batch, data.edge_attr)
            else:
                out = model(data.x, data.edge_index, data.batch)
            if task_type == 'classification':
                # 对于二分类，我们通常输出概率
                preds = torch.sigmoid(out).cpu().numpy()
            else: # regression
                preds = out.cpu().numpy()
                
            all_preds.append(preds)
            all_trues.append(data.y.cpu().numpy())

    y_pred = np.concatenate(all_preds).flatten()
    y_true = np.concatenate(all_trues).flatten()
    return y_pred, y_true

# --- 训练核心函数 ---
def train_gnn_model(
    model: GNN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    task_type: str,
    num_epochs: int,
    patience: int
) -> Tuple[GNN, float]:
    """
    通用的GNN训练循环，支持早停和模型状态保存。
    返回训练好的最佳模型和对应的最佳验证损失。
    """
    model.to(device)
    model.apply(init_weights)

    # 根据任务类型选择损失函数和早停模式
    if task_type == 'classification':
        loss_fn = nn.BCEWithLogitsLoss() # 数值稳定性更好
        early_stopping = EarlyStopping(patience=patience, mode='min', save_model=True) # AUC越高越好
    else: # regression
        loss_fn = nn.MSELoss()
        early_stopping = EarlyStopping(patience=patience, mode='min', save_model=True) # RMSE越低越好

    for epoch in range(num_epochs):
        model.train()
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            # 如果模型有边属性，则传入 edge_attr
            # 更安全的检查方式
            if hasattr(data, 'edge_attr') and data.edge_attr is not None:
                out = model(data.x, data.edge_index, data.batch, data.edge_attr)
            else:
                out = model(data.x, data.edge_index, data.batch)
            loss = loss_fn(out, data.y.view_as(out))
            loss.backward()
            optimizer.step()
        
        # 验证
        y_val_pred, y_val_true = predict(model, val_loader, device, task_type)
        
        if task_type == 'classification':
            # val_metric = -roc_auc_score(y_val_true, y_val_pred)
            val_metric = log_loss(y_val_true, y_val_pred)
        else:
            val_metric = root_mean_squared_error(y_val_true, y_val_pred)
        
        early_stopping(val_metric, model)
        if early_stopping.early_stop:
            logging.info(f"早停于第 {epoch + 1} 轮。")
            break
            
    # 加载最佳模型状态
    if early_stopping.best_model_state:
        model.load_state_dict(early_stopping.best_model_state)
        
    return model, early_stopping.best_value