import os
import numpy as np
import ase 
from ase import io
import pandas as pd
from tqdm import tqdm
from scipy.stats import rankdata
import torch
from torch_geometric.data import  Data, InMemoryDataset, Dataset
from torch_geometric.utils import dense_to_sparse, add_self_loops
from torch_geometric.transforms import OneHotDegree
from sklearn.preprocessing import LabelBinarizer


##Dataset class from pytorch/pytorch geometric; inmemory case
class StructureDataset(InMemoryDataset):
    def __init__(self, data_path, target_name, processing_args, transform=None, pre_transform=None, pre_filter=None):
        self.processing_args = processing_args
        self.target_name = target_name
        super().__init__(data_path, transform, pre_transform, pre_filter) 
        
        if self.processing_args['type'] == 'bulk+surf':
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        else:
            self.data, self.slices = torch.load(self.processed_paths[1], weights_only=False)

    @property
    def raw_file_names(self):
        data = pd.read_csv(os.path.join(self.root, 'targets.csv'))
        return data.iloc[:, 0].to_list()

    @property
    def processed_file_names(self):
        return ["data_bs.pt", "data_s.pt"]

    def process(self):
        data_list = [...]

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        data_list = process_surf_data(self.root, self.target_name, self.processing_args)
        data, slices = self.collate(data_list)
        if self.processing_args['type'] == 'bulk+surf':
            torch.save((data, slices), self.processed_paths[0])
        else:
            torch.save((data, slices), self.processed_paths[1])

def process_surf_data(data_path, target_name, processing_args):
    target_property_file = os.path.join(data_path, target_name)
    assert os.path.exists(target_property_file), ("targets not found in " + target_property_file)  
    target_data = pd.read_csv(target_property_file, usecols=['name', 'surface_energy'])


    data_list_surf = process_data(data_path + '/surface', target_data, processing_args)
    if processing_args['type'] != 'bulk+surf':
        return data_list_surf
    data_list_bulk = process_data(data_path + '/bulk', target_data, processing_args)
    for data_surf, data_bulk in zip(data_list_surf, data_list_bulk):

        # Data().node_attrs

        data_bulk.edge_index += data_surf.num_nodes # 调整bulk的node_index
        new_edge_index = []
        for i in data_surf.bulk_index:
            for j in data_bulk.edge_index[0].unique():
                new_edge_index.append([i, j.tolist()])
        new_edge_index = torch.tensor(new_edge_index).T
        data_surf.edge_index = torch.cat((data_surf.edge_index,  data_bulk.edge_index, new_edge_index), dim=1) 
        
        new_edge_attr = torch.zeros([new_edge_index.shape[1], processing_args["graph_edge_length"]])
        data_surf.x = torch.cat((data_surf.x, data_bulk.x), dim=0)
        data_surf.edge_attr = torch.cat((data_surf.edge_attr, data_bulk.edge_attr, new_edge_attr), dim=0)
        
    return data_list_surf


def process_data(data_path, target_data, processing_args):

    ## Begin processing data
    # print("Processing data to: " + os.path.join(data_path, "processed"))
   
    ## Load targets
    
    # 数据信息
    if processing_args['num_graph'] == 'all':
        graph_num = target_data.shape[0]  # 图的数量
    else:
        graph_num = processing_args['num_graph']
    ## Process structure files and create structure graphs
    data_list = []   # 图的数据列表
    elements_list = []  # 晶体去重后的元素种类

    # 晶体结构处理
    for index in tqdm(range(0, graph_num), desc='Processing crystal'):

        structure_id = target_data.iloc[index, 0]
        data = Data()
        data.structure_id = structure_id
        ase_crystal = io.read(os.path.join(data_path, structure_id), format='vasp') # 读取晶体结构
        # ase_crystal = ase.io.read(os.path.join(data_path, structure_id)) # 读取晶体结构
        
        # 防止单个原子的晶体
        if ase_crystal.get_global_number_of_atoms() == 1:
            ase_crystal *= (2, 2, 2)

        data.ase = ase_crystal
        ## Compile structure sizes (# of atoms) and elemental compositions
        elements = ase_crystal.get_chemical_symbols()
        elements_list += elements
        elements_list = list(set(elements_list))
        ## Obtain distance matrix with ase
        distance_matrix = ase_crystal.get_all_distances(mic=True)  # mic最小镜像
        ## Create sparse graph from distance matrix
        distance_matrix_trimmed = distance_cutoff(
            distance_matrix,
            processing_args["graph_max_radius"],
            processing_args["graph_max_neighbors"],
        )

        distance_matrix_trimmed = torch.Tensor(distance_matrix_trimmed)  
        edge_index, edge_weight = dense_to_sparse(distance_matrix_trimmed)  # 距离稀疏矩阵以及edge距离属性
        # adjacenct_matrix = (distance_matrix_trimmed != 0).int()  # 邻接矩阵
        # 自循环
        self_loops = True
        if self_loops == True:
            edge_index, edge_weight = add_self_loops(edge_index, edge_weight, fill_value=0)
            # 距离矩阵添加自循环-->邻接矩阵dense
            # adjacenct_matrix = (adjacenct_matrix.fill_diagonal_(1))

        data.edge_index = edge_index
        data.edge_weight = edge_weight
        data.bulk_index = get_bulk_index(ase_crystal, ratio=processing_args["bulk_ratio"], bulk_location=processing_args["bulk_location"])
        # 图的属性值
        y = target_data.iloc[index, 1:]
        # y = torch.Tensor(target)
        y = torch.Tensor(np.array(y, dtype='float32'))
        # print(y)
        # input()
        data.y = y
        if data.y == np.nan:
            print(data.y)
        data_list.append(data)

    # Generates one-hot node features
    lb = LabelBinarizer()
    elements_list = [
    'H', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl',
    'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br',
    'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te', 'I',
    'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At',
    'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu'
    ]
    lb.fit(elements_list)
    
    # Adds node degree to node features (appears to improve performance)
    one_hot_degree = OneHotDegree(processing_args["graph_max_neighbors"] + 1)

    for data in tqdm(data_list, desc='Generating nodes features'): 
        data.x = torch.Tensor(lb.transform(data.ase.get_chemical_symbols()))
        data = one_hot_degree(data)
        # print(data.x)
        del data.ase

    # Generate edge features
    if processing_args["edge_features"]: 
        normalize_edge(data_list, "edge_weight")  # 归一化
        # Distance descriptor using a Gaussian basis
        gaussian_smearing = GaussianSmearing(0, 1, processing_args["graph_edge_length"], 0.2)
        for data in tqdm(data_list, desc='Generating edges features'):
            data.edge_attr = gaussian_smearing(data.edge_weight) # node_num * graph_edge_length
    return data_list

def get_bulk_index(surf, ratio=0.5, bulk_location='centre'):
    positions = surf.get_positions()
    z = positions[:, 2]
    index_list = np.arange(len(z))
    thickness = z.max() - z.min()
    up_bottom = thickness*ratio*1/2
    if bulk_location == 'centre':
        centre = thickness/2 + z.min()
        min = centre-up_bottom
        max = centre+up_bottom
        index_list = index_list[(z>min) & (z<max)].tolist()
    else:
        max = z.min() + thickness*ratio
        index_list = index_list[z<max].tolist()
    return index_list

## 
def distance_cutoff(distance_matrix, max_distance, max_neighbors):
    """Selects edges with distance threshold and limited number of neighbors"""
    mask = distance_matrix > max_distance  # 距离截断

    # distance_matrix_rank = np.ma.array(distance_matrix, mask=mask)
    distance_matrix_rank = rankdata(distance_matrix, method="ordinal", axis=1) # 距离排名
    # 大于截断值的赋0
    # distance_matrix_trimmed = np.nan_to_num(np.where(mask, np.nan, distance_matrix_trimmed))
    distance_matrix_mask = np.where(mask, 0, distance_matrix_rank)
    distance_matrix_mask[distance_matrix_rank > max_neighbors + 1] = 0  # 最大邻居数截断 
    distance_matrix_mask = np.where(distance_matrix_rank==2, 2, distance_matrix_mask)
    # 还原成距离
    distance_matrix = np.where(distance_matrix_mask == 0, distance_matrix_mask, distance_matrix)
    return distance_matrix


##Slightly edited version from pytorch geometric to create edge from gaussian basis
class GaussianSmearing(torch.nn.Module):
    """单个距离属性扩展成高斯分布"""
    def __init__(self, start=0.0, stop=5.0, resolution=50, width=0.05, **kwargs):
        super(GaussianSmearing, self).__init__()
        self.offset = torch.linspace(start, stop, resolution)   # 不同的μ
        # self.coeff = -0.5 / (offset[1] - offset[0]).item() ** 2
        self.coeff = -0.5 / ((stop - start) * width) ** 2  # -γ or -1/2σ^2     

    def forward(self, dist):
        dist = dist.unsqueeze(-1) - self.offset.view(1, -1)  # x-μ
        return torch.exp(self.coeff * torch.pow(dist, 2))

##Normalizes edges
def normalize_edge(data_list, descriptor_label):
    """归一化所有样本的数据"""
    
    mean = 0.0
    std = 0.0
    feature_max = -np.inf
    feature_min = np.inf
    for data in data_list:
        attri = getattr(data, descriptor_label)
        mean += attri.mean()
        std += attri.std()
        # 获得数据样本中节点最大以及最小的属性

        if attri.max() > feature_max:
            feature_max = attri.max()
        if attri.min() < feature_min:
            feature_min = attri.min()
    mean = mean / len(data_list)  # 数据样本节点的平均属性值
    std = std / len(data_list)   # 数据样本节点的属性值的标准差
    
    for data in data_list:
        attri = getattr(data, descriptor_label)
        # MinMaxScaler
        attri = (attri - feature_min) / (feature_max - feature_min)
        # StandardScaler
        # attri = (attri - mean) / std
        data.edge_weight = attri
    

if __name__ == "__main__":
    
    import yaml
    with open('./config.yml', "r") as ymlfile:
            config = yaml.load(ymlfile, Loader=yaml.FullLoader)
    dataset = StructureDataset(
                    config["Global"]['data_path'], config['Processing']
                    )
    print(dataset)
    print(dataset[0])