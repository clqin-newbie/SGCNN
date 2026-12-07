from pymatgen.core.structure import Structure
from pymatgen.core.surface import SlabGenerator, get_symmetrically_distinct_miller_indices
from pathlib import Path
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
import pandas as pd 
from .dataset import StructureDataset
import torch
from torch_geometric.loader import DataLoader
from pymatgen.analysis.wulff import WulffShape, unicodeify_spacegroup
import numpy as np 
import itertools
import plotly.graph_objects as go
from sgcnn.models import SGCNN
from matplotlib import pyplot as plt 
from matplotlib import rcParams
rcParams['font.family']='sans-serif'
plt.rcParams['font.sans-serif'] = ['Times New Roman']  # 如果要显示中文字体,则在此处设为：SimHei
plt.rcParams['axes.unicode_minus'] = False  # 显示负号

class Wulff(WulffShape):

    def get_plotly(
        self,
        color_set="PuBu",
        off_color="red",
        alpha=1,
        custom_colors=None,
        units_in_JPERM2=True,
    ):
        units = "Jm⁻²" if units_in_JPERM2 else "eVÅ⁻²"
        (
            color_list,
            _color_proxy,
            _color_proxy_on_wulff,
            _miller_on_wulff,
            e_surf_on_wulff,
        ) = self._get_colors(color_set, alpha, off_color, custom_colors=custom_colors or {})
    
        planes_data, color_scale, ticktext, tickvals = [], [], [], []
        # 记录每个hkl是否已经画过图例（用于同hkl只显示一次图例）
        hkl_shown = set()
    
        for plane in self.facets:
            if len(plane.points) < 1:
                # empty, plane is not on_wulff.
                continue
    
            plane_color = color_list[plane.index]
            plane_color = (1, 0, 0, 1) if plane_color == off_color else plane_color
    
            pt = self.get_line_in_facet(plane)
            x_pts, y_pts, z_pts = [], [], []
            for p in pt:
                x_pts.append(p[0])
                y_pts.append(p[1])
                z_pts.append(p[2])
    
            # remove duplicate x y z pts to save time
            all_xyz = []
            [all_xyz.append(list(coord)) for coord in np.array([x_pts, y_pts, z_pts]).T if list(coord) not in all_xyz]
            all_xyz = np.array(all_xyz).T
            x_pts, y_pts, z_pts = all_xyz[0], all_xyz[1], all_xyz[2]
            index_list = [int(i) for i in np.linspace(0, len(x_pts) - 1, len(x_pts))]
    
            tri_indices = np.array(list(itertools.combinations(index_list, 3))).T
            hkl_tuple = self.miller_list[plane.index]
            hkl_str = unicodeify_spacegroup(f"({'%s' * len(hkl_tuple) % hkl_tuple})")
            cs = tuple(np.array(plane_color) * 255)
            color = f"rgba({cs[0]:.5f}, {cs[1]:.5f}, {cs[2]:.5f}, {cs[3]:.5f})"
    
            # ========= 核心改动：name / legendgroup / showlegend =========
            showleg = hkl_tuple not in hkl_shown
            if showleg:
                hkl_shown.add(hkl_tuple)
    
            planes_data.append(
                go.Mesh3d(
                    x=x_pts,
                    y=y_pts,
                    z=z_pts,
                    i=tri_indices[0],
                    j=tri_indices[1],
                    k=tri_indices[2],
                    hovertemplate=f"<br>Miller index: {hkl_str}<br>γ={plane.e_surf:.3f} {units}<br>",
                    color=color,
                    text=[f"Miller index: {hkl_str}"] * len(x_pts),
                    name=hkl_str,
                    legendgroup=str(hkl_tuple),
                    showlegend=showleg,
                )
            )
    
            # normalize surface energy from a scale of 0 to 1 for colorbar
            if max(e_surf_on_wulff) == min(e_surf_on_wulff):
                norm_e = 1
            else:
                norm_e = (plane.e_surf - min(e_surf_on_wulff)) / (max(e_surf_on_wulff) - min(e_surf_on_wulff))
            c = [norm_e, color]
            if c not in color_scale:
                color_scale.append(c)
                ticktext.append(f"{plane.e_surf:.3f}")
                tickvals.append(norm_e)
    
        # Add colorbar (保留你原来注释状态，需要时自行打开)
        color_scale = sorted(color_scale, key=lambda c: c[0])
    
        # Format aesthetics: background, axis, etc.
        axis_dict = {
            "title": "",
            "autorange": True,
            "showgrid": False,
            "zeroline": False,
            "ticks": "",
            "showline": False,
            "showticklabels": False,
            "showbackground": False,
        }
        fig = go.Figure(data=planes_data)
        fig.layout.update(
            showlegend=True,
            scene={"xaxis": axis_dict, "yaxis": axis_dict, "zaxis": axis_dict},
        )

        fig._config = {
        "toImageButtonOptions": {"format":"png", "filename":"wulff", "width":1000, "height":1000},
        "plotGlPixelRatio":4,
        "showLink":False
        }
        return fig
    

def load_bulk(path):
    """Read a bulk structure and return the conventional cell (+ analyzer)."""
    s = Structure.from_file(path)
    try:
        sga = SpacegroupAnalyzer(s, symprec=1e-3)
        conv = sga.get_conventional_standard_structure()
        if len(conv) < len(s):        # never shrink below the input cell
            conv = s
    except Exception:
        sga, conv = None, s
    if sga is not None:
        conv = sga.get_conventional_standard_structure()
        if len(conv) >= len(s):
            s = conv
    return s

def get_surf(file, max_index=2, thickness=10, vacuum=15):
    work_dir = Path(file).parent.joinpath(Path(file).stem)
    surface_dir = work_dir.joinpath('surface')
    surface_dir.mkdir(exist_ok=True, parents=True)
    bulk_dir = work_dir.joinpath('bulk')
    bulk_dir.mkdir(exist_ok=True, parents=True)
    bulk = load_bulk(file)
    
    miller_indcies = get_symmetrically_distinct_miller_indices(bulk, max_index)
    data_list = []
    for miller_index in  miller_indcies:
        # 
        slabgen = SlabGenerator(bulk, miller_index, min_slab_size=thickness, min_vacuum_size=vacuum, center_slab=True, 
                    lll_reduce=True,        # ✅ 必须开：作用在最终slab上，整形a/b基矢，接近正交，k点友好，原子数不变
                    primitive=True,         # ✅ 必须开：slab造完之后尝试原胞约化，直接减少原子，这是你减原子的主力
                    max_normal_search=1,    # ✅ 保持1！不要开大
                    reorient_lattice=True,
                    allow_smaller_than_ouc=True,  # ✅ 这里改成 True，关键改动！
                    )
        slabs = slabgen.get_slabs()
        for idx, slab in enumerate(slabs):
            slab = slab.get_sorted_structure()
            ouc_bulk = slab.oriented_unit_cell        
            dirname = '~'.join([str(i) for i in miller_index]) + f'_{idx}'
            data_list.append([dirname, slab.formula, 0, len(slab), miller_index])
            slab.to_file(surface_dir.joinpath(f"{dirname}"), fmt='poscar')
            ouc_bulk.to_file(bulk_dir.joinpath(f"{dirname}"), fmt='poscar')
    info = pd.DataFrame(data_list, columns=['name', 'formula', 'surface_energy', 'num_atom', 'miller_index'])
    info.to_csv(work_dir.joinpath('info.csv'), index=False)

def predict_surf(file):
    work_dir = Path(file).parent.joinpath(Path(file).stem)
    info = pd.read_csv(work_dir.joinpath('info.csv'))
    config = {
        'type': "bulk+surf", 
        'num_graph': "all",  # 需要加载的样本数量
        'graph_max_radius' : 5,  # A
        'graph_max_neighbors' : 12, 
        'edge_features': True,  # 高斯处理
        'graph_edge_length' : 50,   # edge属性长度
        'bulk_location': "centre", # 'bottom or centre'
        "bulk_ratio": 0.3
    }
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dataset = StructureDataset(str(work_dir), 'info.csv', config)
    loader = DataLoader(dataset, batch_size=1024, pin_memory=True)
     # 加载模型参数
    config = {
        'pre_fc_num': 1,
        'pre_out_channel': 50,
        'conv_num': 3,
        'post_fc_num': 1,
        'post_out_channel': 50,
        'pool': "global_mean_pool",
        'dropout_rate': 0.0,
        'batch_norm': True,
        'act': "sigmoid",
        'kwargs': {'aggr': 'mean'}   
    }

    
    model = SGCNN(dataset, **config)
    checkpoint = torch.load('./saved_model/sgcnn.pth', weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])

    model.eval()
    model.to(device)
    pred_list = []
    for data in loader:
        data = data.to(device)
        with torch.no_grad():
            pred = model(data)
            # readout layer
            pred_list += pred.cpu().tolist()
    info['surface_energy'] = pred_list
    info.to_csv(work_dir.joinpath('info.csv'), index=False)

    

def get_wulff(file):
    work_dir = Path(file).parent.joinpath(Path(file).stem)
    info = pd.read_csv(work_dir.joinpath('info.csv'))
    
    df_min = info.loc[info.groupby("miller_index")["surface_energy"].idxmin()]
    nsites = df_min['num_atom'].tolist() 
    bulk = load_bulk(file)
    miller_indcies = [eval(i) for i in df_min['miller_index'].tolist()]
    e_surf_list1 = df_min['surface_energy'].tolist() 
    print(miller_indcies)
    print(e_surf_list1)
    # miller_indcies = [(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 1, 0), (2, 1, 1), (2, 2, 1)]
    # e_surf_list1 = [0.04625, 0.04423, 0.05194, 0.05440, 0.05785, 0.06114]
    miller_indcies = [(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 1, 0), (2, 1, 1), (2, 2, 1)]
    e_surf_list1 = [0.12124, 0.07500, 0.08448, 0.09166, 0.09976, 0.08875]
    # miller_indcies = [
    #     (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2), (0, 2, 1),
    #     (1, 0, 0), (1, 0, 1), (1, 0, 2),
    #     (1, 1, 0), (1, 1, 1), (1, 1, 2),
    #     (1, 2, 0), (1, 2, 1), (1, 2, 2),
    #     (2, 0, 1),
    #     (2, 1, 0), (2, 1, 1), (2, 1, 2),
    #     (2, 2, 1),
    # ]

    # e_surf_list1 = [
    #     0.14783, 0.11749, 0.14188, 0.13301, 0.14014,
    #     0.11870, 0.14196, 0.14349,
    #     0.14421, 0.14394, 0.12920,
    #     0.13368, 0.14602, 0.14368,
    #     0.14493,
    #     0.13664, 0.14321, 0.14035,
    #     0.14868,
    # ]
    e_surf_list2 = [i * 16.02176634 for i in df_min['surface_energy'].tolist()] 
    wulff = Wulff(bulk.lattice, miller_indcies, e_surf_list=e_surf_list1)
    area_dict = wulff.area_fraction_dict
    info_dict = {
        'Miller index': [str(i) for i in area_dict.keys()], 
        'Area fraction (%)': [str(i * 100) for i in area_dict.values()],
        "Surface energy (eV/Å2)": e_surf_list1,
        "Surface energy (J/m2)": e_surf_list2,
        "Number of sites": nsites
        }
    shape_factor = wulff.shape_factor
    weighted_surface_energy1 = wulff.weighted_surface_energy
    weighted_surface_energy2 = weighted_surface_energy1 * 16.02176634
    anisotropy = wulff.anisotropy
    info_dict2 = {
        'Shape factor': [shape_factor],
        "Weighted surface energy (eV/Å2)": [weighted_surface_energy1],
        'Weighted surface energy (J/m2)': [weighted_surface_energy2],
        'Anisotropy': [anisotropy]
    } 
    # print(info_dict)
    print(info_dict2)
    fig = wulff.get_plotly()
    wulff.get_plot()
    # plt.savefig(work_dir.joinpath('wulff.jpg'), dpi=600)
    return fig, pd.DataFrame(info_dict), pd.DataFrame(info_dict2), str(work_dir)
    # wulff.show(color_set='YlGnBu')

if __name__ == "__main__":
    get_surf("./exp/CuPd.cif")