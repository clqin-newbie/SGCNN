# SGCNN

**Crystal surface energy prediction and Wulff equilibrium shape analysis with graph neural networks.**

Given a bulk crystal structure, SGCNN enumerates the symmetry-inequivalent surfaces (slabs), predicts the surface energy of each with a pre-trained graph neural network, and constructs the Wulff shape together with area fractions, shape factor, weighted surface energy, and anisotropy.

Two usage modes are available: a **Gradio web interface** (end-to-end prediction, with Materials Project search or a local structure upload) and **command-line training / evaluation** (`main.py` + `config.yml`).

![SGCNN web interface](figures/2.jpg)

*The Gradio interface: element-based Materials Project search, structure upload, 3D structure view, predicted Wulff shape, and per-facet surface properties.*

---

## Workflow

```mermaid
flowchart LR
    A[Bulk structure<br/>CIF / POSCAR / MP search] --> B[get_surf<br/>SlabGenerator]
    B --> C[info.csv + surface/ + bulk/]
    C --> D[predict_surf<br/>graph building + SGCNN inference]
    D --> E[surface_energy written back to info.csv]
    E --> F[get_wulff<br/>Wulff construction]
    F --> G[3D shape / area fractions / anisotropy]
```

1. **Surface generation** — `SpacegroupAnalyzer` converts the input to a conventional cell, `get_symmetrically_distinct_miller_indices` enumerates Miller indices (up to 2 by default), and `SlabGenerator` builds the slabs (10 Å thickness, 15 Å vacuum by default). The corresponding `oriented_unit_cell` is exported as the bulk reference.
2. **Graph construction** — ASE reads the POSCAR files; edges are formed with a 5 Å radius cutoff and at most 12 nearest neighbors. Node features are element one-hot vectors plus node-degree one-hot vectors; edge features are 50-dimensional Gaussian-smeared distances. In `bulk+surf` mode the bulk graph is attached to the slab's bulk-like atoms.
3. **Prediction** — `saved_model/sgcnn.pth` is loaded and the model outputs a single scalar surface energy in **eV/Å²** (multiply by `16.02176634` for J/m²).
4. **Wulff analysis** — the lowest surface energy for each Miller index is passed to pymatgen's `WulffShape`.

---

## Repository Layout

```
SGCNN/
├── main.py                  # Training / evaluation entry point, reads config.yml
├── gui.py                   # Gradio UI: periodic table, MP search, upload, results
├── config.yml               # Job, training, and graph-building settings
├── model.yml                # SGCNN / CGCNN architecture hyperparameters
├── tools.py                 # Random seed, logging/printing helpers
├── figures/                 # Figures used in this README
├── sgcnn/
│   ├── dataset.py           # StructureDataset: POSCAR -> PyG graphs, bulk+surf stitching
│   ├── train.py             # Training loop, dataset split, model saving
│   ├── prediction.py        # get_surf / predict_surf / get_wulff end-to-end pipeline
│   ├── utils.py             # model_summary, global_first_pool
│   └── models/
│       ├── sgcnn.py         # SGConv + SGCNN (primary model)
│       └── cgcnn.py         # CGConv + CGCNN (reference, aligned with txie-93/cgcnn)
└── saved_model/sgcnn.pth    # Pre-trained weights (~424 KB)
```

> The repository does **not** ship `data/`, `results/`, or `exp/`; these must be created or supplied locally (see below).

---

## Environment

The project was developed and verified in the conda environment `model`:

| Package | Version | Package | Version |
| --- | --- | --- | --- |
| Python | 3.13 | torch | 2.12.0 |
| torch-geometric | 2.8.1 | pymatgen | 2026.10.24 |
| ase | 3.29.0 | mp-api | 0.47.2 |
| numpy | 2.5.5 | pandas | 3.1.1 |
| scipy | 1.18.1 | scikit-learn | 1.9.1 |
| gradio | 6.31.0 | pymatviz | 0.18.0 |
| plotly | 7.1.0 | matplotlib | 3.11.2 |
| pyfiglet | 1.0.4 | tqdm | 4.70.1 |

`PyYAML` is also required. To install from scratch:

```bash
conda create -n model python=3.13
conda activate model
pip install torch torch-geometric pymatgen ase mp-api gradio pymatviz \
            plotly matplotlib pandas scipy scikit-learn pyyaml pyfiglet tqdm
```

> **PyG version note:** `sgcnn/train.py` imports `DataLoader` from `torch_geometric.data` (legacy location), while `sgcnn/prediction.py` uses `torch_geometric.loader`. On recent PyG releases, change the import in `train.py` to `torch_geometric.loader`.

---

## Quick Start

Run all commands from the repository root — the scripts rely on relative paths such as `./config.yml`, `./model.yml`, and `./saved_model/`.

### 1. Gradio Web UI (end-to-end prediction, recommended)

```bash
conda activate model        # or use /home/clqin/.conda/envs/model/bin/python directly
python gui.py
# open http://127.0.0.1:7860 in a browser
```

- **Method 1 — Materials Project:** enter an MP API key, build a chemical system by clicking elements in the periodic table (e.g. `Li-Fe-O`), click `Search MP`, then select a row in the results table to download the structure and run the full pipeline.
- **Method 2 — Upload structure:** upload a CIF / POSCAR (or any pymatgen-readable structure); the calculation starts on upload.
- Tunable parameters: `Max miller index` (default 2), `Slab thickness` (default 10 Å), `Slab vacuum` (default 15 Å).
- Outputs: a 3D structure view (pymatviz), the Wulff shape (plotly), a per-facet properties table, a summary table, and the work directory path.

Each run creates a work directory named after the structure file, next to it:

```
CuPd/
├── info.csv          # Slab metadata and predicted surface energies
├── surface/<name>    # Slab structures in POSCAR format
├── bulk/<name>       # Oriented unit cells in POSCAR format
├── processed/        # Auto-generated graph cache
└── wulff.jpg         # Only if the savefig call in prediction.py is uncommented
```

`info.csv` example:

```
name,formula,surface_energy,num_atom,miller_index
1~0~0_0,Cu8 Pd8,0.0629395842552185,16,"(1, 0, 0)"
```

### 2. Training / Evaluation

```bash
mkdir -p data results
# populate data/ as described in "Data Format" below
python main.py
```

`Global.run_mode` in `config.yml` selects the behaviour:

| run_mode | Behaviour | Output |
| --- | --- | --- |
| `Training` | 0.8 / 0.1 / 0.1 train/val/test split, saves the best-validation model, then evaluates the test set | `saved_model/sgcnn.pth`, `results/y_pred.csv` |
| `Predicting` | Loads existing weights and runs inference on the full dataset | `results/y_pred.csv` |

`Global.model_name` switches between `SGCNN` and `CGCNN`. Setting `Training.load_model: True` freezes every parameter except `post_lin_list`, which is intended for transfer learning / fine-tuning.

`results/y_pred.csv` contains two columns (prediction, target) with default numeric headers:

```
0,1
0.11351057887077332,0.2352568507194519
```

### 3. Python API

```python
from sgcnn.prediction import get_surf, predict_surf, get_wulff

f = "./exp/CuPd.cif"
get_surf(f, max_index=2, thickness=10, vacuum=15)   # generate slabs
predict_surf(f)                                      # predict, write back to info.csv
fig, planes, summary, work_dir = get_wulff(f)        # Wulff analysis
```

> The `__main__` block of `prediction.py` hard-codes `get_surf("./exp/CuPd.cif")`; create `exp/` and place a sample structure there before running the file directly.

---

## Data Format

`Global.data_path` in `config.yml` (default `./data`) points to:

```
data/
├── targets.csv        # Labels; must contain at least `name` and `surface_energy`
├── surface/<name>     # Slab structures in POSCAR (VASP) format
├── bulk/<name>        # Bulk oriented unit cells, POSCAR format (required for bulk+surf)
└── processed/         # Generated automatically on first run
    ├── data_bs.pt     # Graph cache for bulk+surf mode
    └── data_s.pt      # Graph cache for surf mode
```

A real `targets.csv` sample (extra columns are allowed; only `name` and `surface_energy` are read):

```
name,mp_id,formula,surface_energy,num_atom,miller_index,num_elem,type,max_index
1-0_0,mp-72,Ti3,0.1298771556232971,18,111,1,train,1
1-0_1,mp-72,Ti3,0.1337632326177485,30,221,1,train,2
```

- `name` must match the filenames in both `surface/` and `bulk/`; files in the two directories are paired row by row.
- Structures are read by ASE with `format='vasp'`, i.e. POSCAR/CONTCAR.
- `surface_energy` is the regression target in eV/Å².
- A complete example dataset is available in the earlier working directory `/home/clqin/ML_work/surf/SGCNN/data` (`targets.csv` ~1.1 MB, `processed/` cache ~6 GB).

---

## Model

### Graph Construction (`sgcnn/dataset.py`)

| Item | Setting |
| --- | --- |
| Edges | `ase.get_all_distances(mic=True)` -> distance <= 5 Å and 12 nearest neighbors -> self-loops added |
| Node features | One-hot over 89 elements (H-Pu) + 14-dim `OneHotDegree(13)` = 103 dims |
| Edge features | Min-max normalized distances expanded by `GaussianSmearing(0, 1, 50, 0.2)` -> 50 dims |
| bulk+surf | The middle 30% of slab atoms along z (`bulk_ratio` / `bulk_location`) act as attachment points; bulk graph nodes and edges are concatenated, and zero-valued edge features connect these atoms to every bulk node |

![Structure-to-graph schematic](figures/1.jpg)

*Schematic of the structure-to-graph procedure: a periodic lattice with two atomic species (a, b), radius-cutoff neighbor search in the bulk and at a surface (c, d), and the slab/bulk graph assembly used by the `bulk+surf` representation (e, f).*

### Architecture

`pre_fc` -> `conv_num x SGConv` -> `global_mean_pool` -> `post_fc` -> `Linear(-> 1)`, producing a single scalar.

`SGConv` is a gated message-passing layer: it first updates the edge features from `x_i`, `x_j`, and `e_ij` using `sigmoid(filter) - relu(core)`, then derives the node message from the updated edge features. The residual update is `softplus(x + out)`. The main difference from `CGConv` is that CGCNN uses a single linear layer with a `sigmoid x softplus` product gate, while SGCNN uses separate linear layers for edges and nodes with a subtractive gate. `sgcnn/models/cgcnn.py` provides an implementation aligned with [txie-93/cgcnn](https://github.com/txie-93/cgcnn) for comparison.

Hyperparameters in `model.yml` (the `SGCNN` block holds the current defaults):

| Parameter | SGCNN | CGCNN | Meaning |
| --- | --- | --- | --- |
| `pre_fc_num` / `pre_out_channel` | 1 / 50 | 2 / 50 | FC layers before convolution and their width |
| `conv_num` | 3 | 3 | Number of graph convolution layers |
| `post_fc_num` / `post_out_channel` | 1 / 50 | 2 / 50 | FC layers after pooling and their width |
| `pool` | `global_mean_pool` | same | Global readout |
| `act` / `batch_norm` / `dropout_rate` | `sigmoid` / `True` / `0.0` | same | Activation, BN, dropout |
| `kwargs` | `{'aggr': 'mean'}` | same | Message aggregation |

---

## Configuration Reference (`config.yml`)

| Section | Key | Default | Description |
| --- | --- | --- | --- |
| `Global` | `run_mode` | `Training` | `Training` or `Predicting` |
| | `model_name` | `SGCNN` | Must match a block in `model.yml` |
| | `data_path` / `target_name` | `./data` / `targets.csv` | Data directory and label file |
| | `seed` | `20` | Fixed seed for reproducibility |
| `Training` | `train_ratio` / `val_ratio` | `0.8` / `0.1` | Remaining 0.1 is the test set |
| | `epochs` / `lr` / `batch_size` | `20` / `3e-5` / `64` | Training parameters |
| | `loss` | `l1_loss` | Any loss from `torch.nn.functional` |
| | `optimizer` / `scheduler` | `Adam` / `ReduceLROnPlateau` | Both accept `*_args` dicts |
| | `load_model` / `model_path` | `False` / `./saved_model/sgcnn.pth` | If `True`, load weights and freeze the backbone for fine-tuning |
| | `model_save_path` | `./saved_model/sgcnn.pth` | Where the trained model is saved |
| `Predicting` | `model_path` / `load_model` | same / `True` | Inference weights |
| `Processing` | `type` | `bulk+surf` | `surf` uses slab graphs only; `bulk+surf` also stitches the bulk graph |
| | `num_graph` | `all` | Set an integer to load only the first N samples for debugging |
| | `graph_max_radius` / `graph_max_neighbors` | `5` / `12` | Bond cutoff (Å) and max neighbors |
| | `edge_features` / `graph_edge_length` | `True` / `50` | Gaussian edge features on/off and their dimension |
| | `bulk_location` / `bulk_ratio` | `centre` / `0.3` | Region used to select bulk attachment atoms |

---

## Notes and Known Issues

1. **`get_wulff()` currently overwrites the predictions.** Lines 240-241 of `sgcnn/prediction.py` replace the Miller indices and surface energies read from `info.csv` with a hard-coded six-facet example. To make the Wulff shape reflect the model output, comment out those two lines and use the `df_min` values computed above them.
2. **Create directories manually.** Run `mkdir -p data results` before training, otherwise writing `results/y_pred.csv` fails.
3. **Graph caches do not auto-invalidate.** The first run produces `processed/data_bs.pt` or `data_s.pt`; after changing the dataset or any `Processing` setting, delete the corresponding `.pt` file to rebuild the graphs. Caches can be several GB, so watch disk space.
4. **`raw_file_names` is hard-coded to `targets.csv`** in `dataset.py` and is not fully driven by `Global.target_name`; update both if you rename the label file.
5. **Two CPU-related hard-codings:** `global_first_pool` in `sgcnn/utils.py` calls `.cuda()` and will fail on CPU (the default `global_mean_pool` is unaffected); `__all__` in `models/__init__.py` lists model names that are not implemented, so do not import from it.
6. **Units.** `surface_energy` is handled in **eV/Å²** throughout; multiply by `16.02176634` for J/m². The `get_wulff` output table reports both units.
7. **API key safety.** The MP API key is only used from the UI input box; never hard-code it or commit it to the repository.

---

## References

- Crystal Graph CNN: [txie-93/cgcnn](https://github.com/txie-93/cgcnn)
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) · [pymatgen](https://pymatgen.org/) · [ASE](https://wiki.fysik.dtu.dk/ase/) · [Materials Project](https://materialsproject.org/)
