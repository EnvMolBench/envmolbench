#### `gnn_suite/models.py`
# 这个文件只存放 GNN 的模型架构定义，保持清晰。

# gnn_suite/models.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential as Seq, Linear, ReLU, Dropout
from torch_geometric.nn import MessagePassing, BatchNorm, global_add_pool
from torch_geometric.nn import global_add_pool, GraphConv
class CustomConv(MessagePassing):
    """自定义GNN卷积层，能够处理边的特征。"""
    def __init__(self, in_channels: int, out_channels: int, edge_dim: int):
        super().__init__(aggr='add')
        self.mlp = Seq(
            Linear(in_channels + edge_dim, out_channels),
            ReLU(),
            Linear(out_channels, out_channels)
        )

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        combined_features = torch.cat([x_j, edge_attr], dim=1)
        return self.mlp(combined_features)

class GNN(torch.nn.Module):
    """
    一个灵活的、模块化的图神经网络模型，支持逐层递减的隐藏维度，并能利用边的特征。
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 num_gnn_layers: int, dropout_rate: float, edge_feature_dim: int,
                 min_hidden_dim: int = 16):
        super().__init__()
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.dropout_rate = dropout_rate

        dims = [input_dim]
        current_dim = hidden_dim
        for _ in range(num_gnn_layers):
            dims.append(max(current_dim, min_hidden_dim))
            current_dim //= 2
        
        for i in range(num_gnn_layers):
            in_channels, out_channels = dims[i], dims[i+1]
            self.convs.append(CustomConv(in_channels, out_channels, edge_dim=edge_feature_dim))
            self.batch_norms.append(BatchNorm(out_channels))
            
        self.pool = global_add_pool
        last_gnn_dim = dims[-1]
        
        self.mlp = Seq(
            Linear(last_gnn_dim, max(last_gnn_dim // 2, min_hidden_dim)),
            ReLU(),
            Dropout(p=dropout_rate),
            Linear(max(last_gnn_dim // 2, min_hidden_dim), output_dim)
        )

    def forward(self, x, edge_index, batch, edge_attr):
        for i in range(len(self.convs)):
            x = self.convs[i](x, edge_index, edge_attr)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout_rate, training=self.training)
            
        graph_embedding = self.pool(x, batch)
        out = self.mlp(graph_embedding)
        return out
    
class GCN(torch.nn.Module):
    """
    一个灵活的、模块化的图神经网络模型，支持逐层递减的隐藏维度，并能利用边的特征。
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                    num_gnn_layers: int, dropout_rate: float, edge_feature_dim: int,
                    min_hidden_dim: int = 16):
        super().__init__()
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.dropout_rate = dropout_rate

        dims = [input_dim]
        current_dim = hidden_dim
        for _ in range(num_gnn_layers):
            dims.append(max(current_dim, min_hidden_dim))
            current_dim //= 2
        
        for i in range(num_gnn_layers):
            in_channels, out_channels = dims[i], dims[i+1]
            self.convs.append(GraphConv(in_channels, out_channels))
            self.batch_norms.append(BatchNorm(out_channels))
            
        self.pool = global_add_pool
        last_gnn_dim = dims[-1]
        
        self.mlp = Seq(
            Linear(last_gnn_dim, max(last_gnn_dim // 2, min_hidden_dim)),
            ReLU(),
            Dropout(p=dropout_rate),
            Linear(max(last_gnn_dim // 2, min_hidden_dim), output_dim)
        )

    def forward(self, x, edge_index, batch):
        for i in range(len(self.convs)):
            x = self.convs[i](x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout_rate, training=self.training)
            
        graph_embedding = self.pool(x, batch)
        out = self.mlp(graph_embedding)
        return out