import torch
from torch import Tensor
from torch.nn import BatchNorm1d, Linear
from torch_geometric.data import Data
import torch.nn as nn
import torch_geometric.nn
from torch import Tensor
from torch.nn import BatchNorm1d, Linear
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.typing import Adj, OptTensor


class SGConv(MessagePassing):
    """SGCNN"""
    def __init__(self, num_node_features: int, num_edge_features: int,
                 aggr: str = 'add', 
                 bias: bool = True, **kwargs):
        super().__init__(aggr=aggr, **kwargs)

        self.lin_node_f = Linear(num_node_features*2+num_edge_features, 2*num_node_features, bias=bias)
        self.lin_edge_f = Linear(num_node_features*2+num_edge_features, 2*num_edge_features, bias=bias)
        self.sigmoid = nn.Sigmoid()
        self.softplus1 = nn.Softplus()
        
        self.bn1 = nn.BatchNorm1d(2 * num_edge_features)
        self.bn2 = nn.BatchNorm1d(2 * num_node_features)
        self.bn3 = nn.BatchNorm1d(num_node_features)
        self.softplus2 = nn.Softplus()

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin_node_f.reset_parameters()

        self.lin_edge_f.reset_parameters()

        if self.bn1 is not None:
            self.bn1.reset_parameters()
        if self.bn2 is not None:
            self.bn2.reset_parameters()

    def forward(self, x: Tensor, edge_index: Adj,
                edge_attr: OptTensor = None) -> Tensor:
        # print(x.shape)
       
        if isinstance(x, Tensor):
            x = (x, x)
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        out = out if self.bn3 is None else self.bn3(out)
        out = nn.functional.softplus(x[1] + out)
        return out
    
    def message(self, x_i, x_j, edge_attr: OptTensor) -> Tensor:
        z = torch.cat([x_i, x_j, edge_attr], dim=-1)
        total_gated_fea = self.lin_edge_f(z)
        total_gated_fea = self.bn1(total_gated_fea)
        nbr_filter, nbr_core = total_gated_fea.chunk(2, dim=-1)
        nbr_filter = nn.functional.sigmoid(nbr_filter)
        nbr_core = nn.functional.relu(nbr_core)
        edge_attr = nbr_filter - nbr_core

        z = torch.cat([x_i, x_j, edge_attr], dim=-1)
        total_gated_fea = self.lin_node_f(z)
        total_gated_fea = self.bn2(total_gated_fea)
        nbr_filter, nbr_core = total_gated_fea.chunk(2, dim=-1)
        nbr_filter = nn.functional.sigmoid(nbr_filter)
        nbr_core = nn.functional.relu(nbr_core)
        
        return nbr_filter - nbr_core


    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self.channels}, dim={self.dim})'

  
class SGCNN(nn.Module):
    def __init__(
            self, dataset, conv_num, pool, dropout_rate, act, batch_norm, 
            pre_fc_num, pre_out_channel, post_fc_num, post_out_channel, kwargs
            ):
        super().__init__()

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
            conv = SGConv(pre_out_channel, num_edge_features, **kwargs)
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
        config = yaml.load(ymlfile, Loader=yaml.FullLoader)['SGCNN']

    model  = SGCNN(data, **config)
    batch = torch.tensor([0, 0, 0])
    print(model(data))