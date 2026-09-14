# gnn_suite/data.py
import collections
import logging
from typing import List, Union

import torch
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

# (这里可以复用您 notebook 中的 get_smiles_tokens, SmilesVocabulary, 和 SmilesToGraph 类)
# ... 为简洁起见，我将它们直接整合在这里 ...

def get_smiles_tokens(smiles: str) -> List[str]:
    """从SMILES字符串中提取原子符号列表。"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return []
    mol = Chem.AddHs(mol)
    return [atom.GetSymbol() for atom in mol.GetAtoms()]

class SmilesVocabulary:
    """为SMILES字符串中的原子符号构建词汇表。"""
    def __init__(self, tokens: List[List[str]], min_freq: int = 0, reserved_tokens: List[str] = ['<unk>']):
        tokens = [token for line in tokens for token in line]
        counter = collections.Counter(tokens)
        self.token_freqs = sorted(counter.items(), key=lambda x: x[1], reverse=True)
        self.idx_to_token = list(sorted(set([token for token, freq in self.token_freqs if freq >= min_freq]))) + reserved_tokens
        self.token_to_idx = {token: idx for idx, token in enumerate(self.idx_to_token)}

    def __len__(self):
        return len(self.idx_to_token)

    def __getitem__(self, tokens):
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.unk)
        return [self.__getitem__(token) for token in tokens]

    def to_tokens(self, indices):
        if hasattr(indices, '__len__') and len(indices) > 1:
            return [self.idx_to_token[int(index)] for index in indices]
        return self.idx_to_token[indices]

    @property
    def unk(self):  # Index for the unknown token
        return self.token_to_idx['<unk>']

class SmilesToGraph:
    """将SMILES字符串转换为适用于GNN的图数据对象，并提取边特征。"""
    def __init__(self, tokens: List[List[str]],use_edge_attr: bool = True):
        self.vocab = SmilesVocabulary(tokens=tokens)
        self.symbol = self.vocab.idx_to_token
        self.use_edge_attr = use_edge_attr
    @staticmethod
    def _one_of_k_encoding_unk(x: any, allowable_set: List[any]) -> List[int]:
        if x not in allowable_set: x = allowable_set[-1]
        return [1 if s == x else 0 for s in allowable_set]

    def _get_atom_features(self, atom: Chem.Atom) -> torch.Tensor:
        # (这里的实现与您 notebook 中的完全相同)
        symbol_features = self._one_of_k_encoding_unk(atom.GetSymbol(), self.symbol)
        degree_features = self._one_of_k_encoding_unk(atom.GetDegree(), [0, 1, 2, 3, 4, 5])
        charge_features = [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()]
        hybridization_types = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D, Chem.rdchem.HybridizationType.SP3D2, 'UNSPECIFIED']
        hybridization_features = self._one_of_k_encoding_unk(atom.GetHybridization(), hybridization_types)
        aromatic_features = [1 if atom.GetIsAromatic() else 0]
        num_hs_features = self._one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
        in_ring_features = [1 if atom.IsInRing() else 0]
        features = torch.tensor(symbol_features + degree_features + charge_features + hybridization_features + aromatic_features + num_hs_features + in_ring_features, dtype=torch.float)
        return features

    def __call__(self, smiles: str, label: float) -> Union[Data, None]:
        # (这里的实现与您 notebook 中的完全相同)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logging.warning(f"无法解析SMILES '{smiles}'，跳过。")
            return None
        
        x = torch.stack([self._get_atom_features(atom) for atom in mol.GetAtoms()])
        
        edge_indices, edge_attrs = [], []
        bond_type_map = {
            Chem.rdchem.BondType.SINGLE: [1,0,0,0], Chem.rdchem.BondType.DOUBLE: [0,1,0,0],
            Chem.rdchem.BondType.TRIPLE: [0,0,1,0], Chem.rdchem.BondType.AROMATIC: [0,0,0,1]
        }
        for bond in mol.GetBonds():
            start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bond_features = bond_type_map.get(bond.GetBondType(), [0,0,0,0])
            edge_indices.extend([[start, end], [end, start]])
            edge_attrs.extend([bond_features, bond_features])
        
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous() if edge_indices else torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float) if edge_attrs else torch.empty((0, 4), dtype=torch.float)
        
        y = torch.tensor([label], dtype=torch.float)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y) if self.use_edge_attr else Data(x=x, edge_index=edge_index, y=y)
        
    def get_input_dim(self) -> int:
        """动态计算并返回节点特征的维度。"""
        mol = Chem.MolFromSmiles('C')
        atom = mol.GetAtomWithIdx(0)
        return len(self._get_atom_features(atom))

def create_gnn_dataloaders(data_list, split, batch_size=32, num_workers=0):
    train_inds, valid_inds, test_inds = split
    train_data = [data_list[i] for i in train_inds]
    val_data = [data_list[i] for i in valid_inds]
    test_data = [data_list[i] for i in test_inds] if test_inds else []
    
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers) if test_data else None
    return train_loader, val_loader, test_loader

