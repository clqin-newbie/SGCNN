import torch.nn as nn
from torch import Tensor
import torch
from torch_geometric.data import Data
import torch_geometric.nn
# from torch_geometric.nn import CGConv
from torch import Tensor
from torch.nn import BatchNorm1d
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.typing import Adj, OptTensor

# from sgcnn.models.utils import global_first_pool

class CGConv(MessagePassing):
    """
    PyG MessagePassing 实现，严格对齐 CGCNN 原版 ConvLayer
    Reference: https://github.com/txie-93/cgcnn
    """
    def __init__(self, atom_fea_len: int, nbr_fea_len: int, aggr: str = "add", **kwargs):
        super().__init__(aggr=aggr, **kwargs)
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len

        # 原版：单个Linear，输出 2*atom_fea_len，之后chunk
        self.fc_full = nn.Linear(2 * self.atom_fea_len + self.nbr_fea_len,
                                 2 * self.atom_fea_len)
        self.sigmoid = nn.Sigmoid()
        self.softplus1 = nn.Softplus()
        self.bn1 = nn.BatchNorm1d(2 * self.atom_fea_len)
        self.bn2 = nn.BatchNorm1d(self.atom_fea_len)
        self.softplus2 = nn.Softplus()

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fc_full.weight)
        if self.fc_full.bias is not None:
            nn.init.zeros_(self.fc_full.bias)
        self.bn1.reset_parameters()
        self.bn2.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: Adj, edge_attr: OptTensor = None) -> torch.Tensor:
        """
        Args:
            x: [N, atom_fea_len] 原子特征
            edge_index: [2, E]
            edge_attr: [E, nbr_fea_len] 边（键）特征
        Returns:
            out: [N, atom_fea_len]
        """
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        # out = sum_j m_ij
        out = self.bn2(out)
        out = self.softplus2(x + out)
        return out

    def message(self, x_i: torch.Tensor, x_j: torch.Tensor, edge_attr: OptTensor) -> torch.Tensor:
        # z_ij = [x_i, x_j, e_ij]
        if edge_attr is None:
            z = torch.cat([x_i, x_j], dim=-1)
        else:
            z = torch.cat([x_i, x_j, edge_attr], dim=-1)
        total_gated_fea = self.fc_full(z)
        total_gated_fea = self.bn1(total_gated_fea)
        nbr_filter, nbr_core = total_gated_fea.chunk(2, dim=-1)
        nbr_filter = self.sigmoid(nbr_filter)
        nbr_core = self.softplus1(nbr_core)
        return nbr_filter * nbr_core

    def __repr__(self):
        return f"{self.__class__.__name__}(atom_fea_len={self.atom_fea_len}, nbr_fea_len={self.nbr_fea_len})"

    
class CGCNN(nn.Module):
    def __init__(
            self, dataset, conv_num, pool, dropout_rate, act, batch_norm, 
            pre_fc_num, pre_out_channel, post_fc_num, post_out_channel, kwargs
            ):
        super().__init__()
        # self.linear = nn.LazyLinear(out_channels)
        num_node_features = dataset.num_node_features
        num_edge_features = dataset.num_edge_features
        self.pre_lin_list, self.bn_list1 = self.init_pre_fc(pre_fc_num, num_node_features, pre_out_channel, batch_norm)
        self.conv_list, self.bn_list2 = self.init_conv(conv_num, pre_out_channel, num_edge_features, batch_norm, kwargs)
        self.post_lin_list, self.bn_list3 = self.init_post_fc(post_fc_num, pre_out_channel, post_out_channel, batch_norm)
        self.lin_out = nn.Linear(post_out_channel, 1)
        self.act = getattr(nn.functional, act)
        self.dropout = nn.Dropout(dropout_rate)
        
        self.pool = getattr(torch_geometric.nn, pool)
        
        self.reset_parameters()

    def reset_parameters(self):
        """Resets all learnable parameters of the module"""
        for i in self.pre_lin_list:
            i.reset_parameters()
        for i in self.post_lin_list:
            i.reset_parameters()
        self.lin_out.reset_parameters()
   
    def init_pre_fc(self, pre_fc_num, in_channels, pre_out_channel, batch_norm):
       
        pre_lin_list = torch.nn.ModuleList()
        bn_list = torch.nn.ModuleList()
        if pre_fc_num <=0:
            pre_fc_num = 1
            
        for i in range(pre_fc_num):
            if i == 0:
                lin = torch.nn.Linear(in_channels, pre_out_channel)
                pre_lin_list.append(lin)
                bn_list.append(BatchNorm1d(pre_out_channel) if batch_norm else None) 
            else:
                lin = torch.nn.Linear(pre_out_channel, pre_out_channel)
                pre_lin_list.append(lin)
                bn_list.append(BatchNorm1d(pre_out_channel) if batch_norm else None) 
        return pre_lin_list, bn_list

    def init_post_fc(self, post_fc_num, pre_out_channel, post_out_channel, batch_norm):
        
        post_lin_list = torch.nn.ModuleList()
        bn_list = torch.nn.ModuleList()
        if post_fc_num <=0:
            post_fc_num == 1
            
        for i in range(post_fc_num):
            if i == 0:
                lin = torch.nn.Linear(pre_out_channel, post_out_channel)
                post_lin_list.append(lin) 
                bn_list.append(BatchNorm1d(post_out_channel) if batch_norm else None) 
            else:
                lin = torch.nn.Linear(post_out_channel, post_out_channel)
                post_lin_list.append(lin)
                bn_list.append(BatchNorm1d(post_out_channel) if batch_norm else None) 
        return post_lin_list, bn_list

    def init_conv(self, conv_num, pre_out_channel, num_edge_features, batch_norm, kwargs):
        conv_list = torch.nn.ModuleList()
        bn_list = torch.nn.ModuleList()
        if conv_num <=0:
            return None, None
        for _ in range(conv_num):           
            conv = CGConv(pre_out_channel, num_edge_features, **kwargs)
            conv_list.append(conv)
            bn_list.append(BatchNorm1d(pre_out_channel) if batch_norm else None) 
        return conv_list, bn_list

    def forward(self, data) -> Tensor:
        for id, pre_lin in enumerate(self.pre_lin_list):
            if id == 0:
                out = pre_lin(data.x)

            else:
                out = pre_lin(out)

            if self.bn_list1[id] != None:
                out = self.bn_list1[id](out)    
            out = self.dropout(out)
            out = self.act(out)

        for id, conv in enumerate(self.conv_list):
            if id == 0:
                out = conv(out, data.edge_index, data.edge_attr)
            else:
                out = conv(out, data.edge_index, data.edge_attr)

            if self.bn_list2[id] != None:
                out = self.bn_list2[id](out)

            out = self.dropout(out)
            out = self.act(out)
        out = self.pool(out, data.batch)

        for id, post_lin in enumerate(self.post_lin_list):
            if id == 0:
                out = post_lin(out)
            else:
                out = post_lin(out)
            if self.bn_list3[id] != None:
                out = self.bn_list3[id](out)
            out = self.dropout(out)
            out = self.act(out)
        
        out = self.lin_out(out).reshape(-1)
        return out


if __name__ == "__main__":
    edge_index = torch.tensor([[0, 1],
                           [1, 0],
                           [1, 2],
                           [2, 1],], dtype=torch.long)
    x = torch.tensor([[-1, 0], [0, 3], [1, 4]], dtype=torch.float)
    edge_attr = torch.tensor([[0, 1, 2],
                            [1, 0, 6],
                            [1, 2, 8],
                            [2, 1, 9],], dtype=torch.float)
    data = Data(x=x, edge_index=edge_index.t().contiguous(), edge_attr=edge_attr)
    import yaml
    with open('./model.yml', "r") as ymlfile:
        config = yaml.load(ymlfile, Loader=yaml.FullLoader)['CGCNN']

    model  = CGCNN(data, **config)
    batch = torch.tensor([0, 0, 0])
    print(model(data))