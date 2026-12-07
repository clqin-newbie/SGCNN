import gradio as gr
from mp_api.client import MPRester
import pandas as pd
from sgcnn.prediction import get_surf, predict_surf, get_wulff

# ========== 元素表，行列严格匹配截图布局 ==========
ELEMENTS = [
    # period 1
    {"Z":1,"sym":"H","name":"氢","row":1,"col":1,"cat":"nonmetal"},
    {"Z":2,"sym":"He","name":"氦","row":1,"col":18,"cat":"noble"},
    # period 2
    {"Z":3,"sym":"Li","name":"锂","row":2,"col":1,"cat":"alkali"},
    {"Z":4,"sym":"Be","name":"铍","row":2,"col":2,"cat":"alkaline"},
    {"Z":5,"sym":"B","name":"硼","row":2,"col":13,"cat":"metalloid"},
    {"Z":6,"sym":"C","name":"碳","row":2,"col":14,"cat":"nonmetal"},
    {"Z":7,"sym":"N","name":"氮","row":2,"col":15,"cat":"nonmetal"},
    {"Z":8,"sym":"O","name":"氧","row":2,"col":16,"cat":"nonmetal"},
    {"Z":9,"sym":"F","name":"氟","row":2,"col":17,"cat":"halogen"},
    {"Z":10,"sym":"Ne","name":"氖","row":2,"col":18,"cat":"noble"},
    # period 3
    {"Z":11,"sym":"Na","name":"钠","row":3,"col":1,"cat":"alkali"},
    {"Z":12,"sym":"Mg","name":"镁","row":3,"col":2,"cat":"alkaline"},
    {"Z":13,"sym":"Al","name":"铝","row":3,"col":13,"cat":"metal"},
    {"Z":14,"sym":"Si","name":"硅","row":3,"col":14,"cat":"metalloid"},
    {"Z":15,"sym":"P","name":"磷","row":3,"col":15,"cat":"nonmetal"},
    {"Z":16,"sym":"S","name":"硫","row":3,"col":16,"cat":"nonmetal"},
    {"Z":17,"sym":"Cl","name":"氯","row":3,"col":17,"cat":"halogen"},
    {"Z":18,"sym":"Ar","name":"氩","row":3,"col":18,"cat":"noble"},
    # period4
    {"Z":19,"sym":"K","name":"钾","row":4,"col":1,"cat":"alkali"},
    {"Z":20,"sym":"Ca","name":"钙","row":4,"col":2,"cat":"alkaline"},
    {"Z":21,"sym":"Sc","name":"钪","row":4,"col":3,"cat":"transition"},
    {"Z":22,"sym":"Ti","name":"钛","row":4,"col":4,"cat":"transition"},
    {"Z":23,"sym":"V","name":"钒","row":4,"col":5,"cat":"transition"},
    {"Z":24,"sym":"Cr","name":"铬","row":4,"col":6,"cat":"transition"},
    {"Z":25,"sym":"Mn","name":"锰","row":4,"col":7,"cat":"transition"},
    {"Z":26,"sym":"Fe","name":"铁","row":4,"col":8,"cat":"transition"},
    {"Z":27,"sym":"Co","name":"钴","row":4,"col":9,"cat":"transition"},
    {"Z":28,"sym":"Ni","name":"镍","row":4,"col":10,"cat":"transition"},
    {"Z":29,"sym":"Cu","name":"铜","row":4,"col":11,"cat":"transition"},
    {"Z":30,"sym":"Zn","name":"锌","row":4,"col":12,"cat":"transition"},
    {"Z":31,"sym":"Ga","name":"镓","row":4,"col":13,"cat":"metal"},
    {"Z":32,"sym":"Ge","name":"锗","row":4,"col":14,"cat":"metalloid"},
    {"Z":33,"sym":"As","name":"砷","row":4,"col":15,"cat":"metalloid"},
    {"Z":34,"sym":"Se","name":"硒","row":4,"col":16,"cat":"nonmetal"},
    {"Z":35,"sym":"Br","name":"溴","row":4,"col":17,"cat":"halogen"},
    {"Z":36,"sym":"Kr","name":"氪","row":4,"col":18,"cat":"noble"},
    # period5
    {"Z":37,"sym":"Rb","name":"铷","row":5,"col":1,"cat":"alkali"},
    {"Z":38,"sym":"Sr","name":"锶","row":5,"col":2,"cat":"alkaline"},
    {"Z":39,"sym":"Y","name":"钇","row":5,"col":3,"cat":"transition"},
    {"Z":40,"sym":"Zr","name":"锆","row":5,"col":4,"cat":"transition"},
    {"Z":41,"sym":"Nb","name":"铌","row":5,"col":5,"cat":"transition"},
    {"Z":42,"sym":"Mo","name":"钼","row":5,"col":6,"cat":"transition"},
    {"Z":43,"sym":"Tc","name":"锝","row":5,"col":7,"cat":"transition"},
    {"Z":44,"sym":"Ru","name":"钌","row":5,"col":8,"cat":"transition"},
    {"Z":45,"sym":"Rh","name":"铑","row":5,"col":9,"cat":"transition"},
    {"Z":46,"sym":"Pd","name":"钯","row":5,"col":10,"cat":"transition"},
    {"Z":47,"sym":"Ag","name":"银","row":5,"col":11,"cat":"transition"},
    {"Z":48,"sym":"Cd","name":"镉","row":5,"col":12,"cat":"transition"},
    {"Z":49,"sym":"In","name":"铟","row":5,"col":13,"cat":"metal"},
    {"Z":50,"sym":"Sn","name":"锡","row":5,"col":14,"cat":"metal"},
    {"Z":51,"sym":"Sb","name":"锑","row":5,"col":15,"cat":"metalloid"},
    {"Z":52,"sym":"Te","name":"碲","row":5,"col":16,"cat":"metalloid"},
    {"Z":53,"sym":"I","name":"碘","row":5,"col":17,"cat":"halogen"},
    {"Z":54,"sym":"Xe","name":"氙","row":5,"col":18,"cat":"noble"},
    # period6 Cs Ba, col3空，从col4开始Hf
    {"Z":55,"sym":"Cs","name":"铯","row":6,"col":1,"cat":"alkali"},
    {"Z":56,"sym":"Ba","name":"钡","row":6,"col":2,"cat":"alkaline"},
    {"Z":72,"sym":"Hf","name":"铪","row":6,"col":4,"cat":"transition"},
    {"Z":73,"sym":"Ta","name":"钽","row":6,"col":5,"cat":"transition"},
    {"Z":74,"sym":"W","name":"钨","row":6,"col":6,"cat":"transition"},
    {"Z":75,"sym":"Re","name":"铼","row":6,"col":7,"cat":"transition"},
    {"Z":76,"sym":"Os","name":"锇","row":6,"col":8,"cat":"transition"},
    {"Z":77,"sym":"Ir","name":"铱","row":6,"col":9,"cat":"transition"},
    {"Z":78,"sym":"Pt","name":"铂","row":6,"col":10,"cat":"transition"},
    {"Z":79,"sym":"Au","name":"金","row":6,"col":11,"cat":"transition"},
    {"Z":80,"sym":"Hg","name":"汞","row":6,"col":12,"cat":"transition"},
    {"Z":81,"sym":"Tl","name":"铊","row":6,"col":13,"cat":"metal"},
    {"Z":82,"sym":"Pb","name":"铅","row":6,"col":14,"cat":"metal"},
    {"Z":83,"sym":"Bi","name":"铋","row":6,"col":15,"cat":"metal"},
    {"Z":84,"sym":"Po","name":"钋","row":6,"col":16,"cat":"metal"},
    {"Z":85,"sym":"At","name":"砹","row":6,"col":17,"cat":"halogen"},
    {"Z":86,"sym":"Rn","name":"氡","row":6,"col":18,"cat":"noble"},
    # period7 Fr Ra, col3空，col4开始Rf
    {"Z":87,"sym":"Fr","name":"钫","row":7,"col":1,"cat":"alkali"},
    {"Z":88,"sym":"Ra","name":"镭","row":7,"col":2,"cat":"alkaline"},
    {"Z":104,"sym":"Rf","name":"𬬻","row":7,"col":4,"cat":"transition"},
    {"Z":105,"sym":"Db","name":"𬭊","row":7,"col":5,"cat":"transition"},
    {"Z":106,"sym":"Sg","name":"𬭳","row":7,"col":6,"cat":"transition"},
    {"Z":107,"sym":"Bh","name":"𬭛","row":7,"col":7,"cat":"transition"},
    {"Z":108,"sym":"Hs","name":"𬭶","row":7,"col":8,"cat":"transition"},
    {"Z":109,"sym":"Mt","name":"鿏","row":7,"col":9,"cat":"transition"},
    {"Z":110,"sym":"Ds","name":"𫟼","row":7,"col":10,"cat":"transition"},
    {"Z":111,"sym":"Rg","name":"𬬭","row":7,"col":11,"cat":"transition"},
    {"Z":112,"sym":"Cn","name":"鎶","row":7,"col":12,"cat":"transition"},
    {"Z":113,"sym":"Nh","name":"鉨","row":7,"col":13,"cat":"metal"},
    {"Z":114,"sym":"Fl","name":"𫓧","row":7,"col":14,"cat":"metal"},
    {"Z":115,"sym":"Mc","name":"镆","row":7,"col":15,"cat":"metal"},
    {"Z":116,"sym":"Lv","name":"𫟷","row":7,"col":16,"cat":"metal"},
    {"Z":117,"sym":"Ts","name":"鿬","row":7,"col":17,"cat":"halogen"},
    {"Z":118,"sym":"Og","name":"鿫","row":7,"col":18,"cat":"noble"},
]

# 底部两行，直接平铺，不再折叠
LANTHANIDES = [
    {"Z":57,"sym":"La","name":"镧","cat":"lanthanide"},
    {"Z":58,"sym":"Ce","name":"铈","cat":"lanthanide"},
    {"Z":59,"sym":"Pr","name":"镨","cat":"lanthanide"},
    {"Z":60,"sym":"Nd","name":"钕","cat":"lanthanide"},
    {"Z":61,"sym":"Pm","name":"钷","cat":"lanthanide"},
    {"Z":62,"sym":"Sm","name":"钐","cat":"lanthanide"},
    {"Z":63,"sym":"Eu","name":"铕","cat":"lanthanide"},
    {"Z":64,"sym":"Gd","name":"钆","cat":"lanthanide"},
    {"Z":65,"sym":"Tb","name":"铽","cat":"lanthanide"},
    {"Z":66,"sym":"Dy","name":"镝","cat":"lanthanide"},
    {"Z":67,"sym":"Ho","name":"钬","cat":"lanthanide"},
    {"Z":68,"sym":"Er","name":"铒","cat":"lanthanide"},
    {"Z":69,"sym":"Tm","name":"铥","cat":"lanthanide"},
    {"Z":70,"sym":"Yb","name":"镱","cat":"lanthanide"},
    {"Z":71,"sym":"Lu","name":"镥","cat":"lanthanide"},
]
ACTINIDES = [
    {"Z":89,"sym":"Ac","name":"锕","cat":"actinide"},
    {"Z":90,"sym":"Th","name":"钍","cat":"actinide"},
    {"Z":91,"sym":"Pa","name":"镤","cat":"actinide"},
    {"Z":92,"sym":"U","name":"铀","cat":"actinide"},
    {"Z":93,"sym":"Np","name":"镎","cat":"actinide"},
    {"Z":94,"sym":"Pu","name":"钚","cat":"actinide"},
    {"Z":95,"sym":"Am","name":"镅","cat":"actinide"},
    {"Z":96,"sym":"Cm","name":"锔","cat":"actinide"},
    {"Z":97,"sym":"Bk","name":"锫","cat":"actinide"},
    {"Z":98,"sym":"Cf","name":"锎","cat":"actinide"},
    {"Z":99,"sym":"Es","name":"锿","cat":"actinide"},
    {"Z":100,"sym":"Fm","name":"镄","cat":"actinide"},
    {"Z":101,"sym":"Md","name":"钔","cat":"actinide"},
    {"Z":102,"sym":"No","name":"锘","cat":"actinide"},
    {"Z":103,"sym":"Lr","name":"铹","cat":"actinide"},
]

CAT_COLOR = {
    "alkali": "#ff9999",
    "alkaline": "#ffdd99",
    "transition": "#99ccff",
    "lanthanide": "#cc99ff",
    "actinide": "#ff99cc",
    "metal": "#cccccc",
    "metalloid": "#99ddbb",
    "nonmetal": "#b8e186",
    "halogen": "#ffff99",
    "noble": "#aaddff",
}

css_rules = []
for e in ELEMENTS:
    css_rules.append(f"#elem-{e['sym']} {{ background: {CAT_COLOR[e['cat']]} !important; }}")
for e in LANTHANIDES:
    css_rules.append(f"#elem-{e['sym']} {{ background: {CAT_COLOR[e['cat']]} !important; }}")
for e in ACTINIDES:
    css_rules.append(f"#elem-{e['sym']} {{ background: {CAT_COLOR[e['cat']]} !important; }}")

css = """
/* 每个周期固定为18列，避免 Gradio Row 的 Flex 自动分配宽度 */
.periodic-grid {
    display: grid !important;
    grid-template-columns: repeat(18, 48px) !important;
    grid-auto-rows: 48px !important;
    column-gap: 8px !important;
    row-gap: 0 !important;
    justify-content: center !important;
    align-items: center !important;
    width: 100% !important;
    min-width: 0 !important;
    box-sizing: border-box !important;
    padding: 0 !important;
}

/* Grid 的直接子组件必须占据一个固定网格单元 */
.periodic-grid > * {
    width: 48px !important;
    min-width: 48px !important;
    max-width: 48px !important;
    height: 48px !important;
    min-height: 48px !important;
    flex: none !important;
    margin: 0 !important;
}

/* 元素按钮 */
.period-btn,
.period-btn button {
    width: 48px !important;
    min-width: 48px !important;
    max-width: 48px !important;
    height: 48px !important;
    min-height: 48px !important;
    padding: 2px !important;
    font-size: 14px !important;
    border: 1px solid #888 !important;
    box-sizing: border-box !important;
}

/* 选中状态 */
.period-btn.selected {
    border: 3px solid #222 !important;
    font-weight: bold !important;
}

/* 空白格 */
.empty-cell {
    display: block !important;
    width: 48px !important;
    min-width: 48px !important;
    max-width: 48px !important;
    height: 48px !important;
}

/* 外层容器占满可用宽度，不创建内部滚动区域 */
.periodic-table-scroll {
    width: 100% !important;
    min-width: 0 !important;
    overflow: visible !important;
}
""" + "\n".join(css_rules)


# ========== 业务逻辑 ==========
def toggle_element(sym, selected):
    if sym in selected:
        selected.remove(sym)
    else:
        selected.add(sym)
    chemsys = "-".join(sorted(selected))
    return selected, chemsys

def clear_selected():
    return set(), ""
    
def show_mp_surf_info(evt: gr.SelectData, mp_api_key, max_index, thickness, vacuum):
    # 在这里写你的操作：加载结构、跑计算、绘图等
    mp_id = evt.row_value[0]
    with MPRester(mp_api_key) as mpr:
        struct = mpr.get_structure_by_material_id(mp_id)

    # 可以直接返回struct，或者导出POSCAR字符串
    file = f'./{struct.formula}.cif'
    struct.to(file)
    get_surf(file, max_index, thickness, vacuum)
    predict_surf(file)
    plot, info1, info2, work_dir = get_wulff(file)
    from pymatgen.core.structure import Structure
    struct = Structure.from_file(file)
    import pymatviz as pmv
    fig = pmv.structure_3d(struct, atom_size=10)
    return fig, plot, info1, info2, work_dir


def show_surf_info(file, max_index, thickness, vacuum):
    get_surf(file, max_index, thickness, vacuum)
    predict_surf(file)
    plot, info1, info2, work_dir = get_wulff(file)
    from pymatgen.core.structure import Structure
    struct = Structure.from_file(file)
    import pymatviz as pmv
    fig = pmv.structure_3d(struct, atom_size=10)
    return fig, plot, info1, info2, work_dir

def mp_search(chemsys, api_key):
    if not chemsys:
        return pd.DataFrame()
    try:
        with MPRester(api_key) as mpr:
            docs = mpr.materials.search(
                chemsys=chemsys,
                fields=["material_id", "formula_pretty", "nsites", "symmetry"]
            )
        rows = []
        for d in docs:
            rows.append({
                "mp-id": d.material_id,
                "formula": d.formula_pretty,
                "nsites": d.nsites,
                "symmetry": d.symmetry.symbol
            })
        return pd.DataFrame(rows)
    except Exception as e:
        return pd.DataFrame([{"error": str(e)}])

    
# ========== Gradio UI 渲染 ==========
with gr.Blocks(title="MP-style Periodic Table Search", css=css) as demo:
    gr.Button(value="Surface tool (SGCNN)", size='lg')
    gr.Markdown("# Get structure")
    gr.Markdown("## Method1: Materials Project")
    selected_state = gr.State(set())

    with gr.Row():
        api_key = gr.Textbox(label="MP API Key", type="password", scale=2)
        chemsys_input = gr.Textbox(
            label="Chemical System (Li-Fe-O)",
            scale=3
        )
        with gr.Row():
            clear_btn = gr.Button("Clear", scale=1)
            search_btn = gr.Button(
                        "Search MP",
                        variant="primary"
                    )

    btn_map = {}

    # 周期表区域：使用固定18列 CSS Grid，避免 Gradio Flex 布局挤压空白格
    with gr.Column(elem_classes=["periodic-table-scroll"]):

        # 主周期表：7行 × 18列
        for r in range(1, 8):
            with gr.Row(elem_classes=["periodic-grid"]):
                for c in range(1, 19):
                    elem = next(
                        (
                            e for e in ELEMENTS
                            if e["row"] == r and e["col"] == c
                        ),
                        None
                    )

                    if elem is not None:
                        b = gr.Button(
                            elem["sym"],
                            elem_id=f"elem-{elem['sym']}",
                            elem_classes=["period-btn"],
                            scale=0,
                            min_width=48
                        )

                        btn_map[elem["sym"]] = b

                        b.click(
                            toggle_element,
                            inputs=[
                                gr.State(elem["sym"]),
                                selected_state
                            ],
                            outputs=[
                                selected_state,
                                chemsys_input
                            ]
                        )
                    else:
                        gr.HTML(
                            "<div class='empty-cell'></div>",
                            elem_classes=["empty-cell-wrapper"],
                            scale=0
                        )

        # 与主表留出间距
        gr.Markdown(" ")

        # 镧系：前3列留空，从第4列开始
        with gr.Row(elem_classes=["periodic-grid"]):
            for _ in range(3):
                gr.HTML(
                    "<div class='empty-cell'></div>",
                    elem_classes=["empty-cell-wrapper"],
                    scale=0
                )

            for e in LANTHANIDES:
                b = gr.Button(
                    e["sym"],
                    elem_id=f"elem-{e['sym']}",
                    elem_classes=["period-btn"],
                    scale=0,
                    min_width=48
                )

                btn_map[e["sym"]] = b

                b.click(
                    toggle_element,
                    inputs=[
                        gr.State(e["sym"]),
                        selected_state
                    ],
                    outputs=[
                        selected_state,
                        chemsys_input
                    ]
                )

        # 锕系：前3列留空，从第4列开始
        with gr.Row(elem_classes=["periodic-grid"]):
            for _ in range(3):
                gr.HTML(
                    "<div class='empty-cell'></div>",
                    elem_classes=["empty-cell-wrapper"],
                    scale=0
                )

            for e in ACTINIDES:
                b = gr.Button(
                    e["sym"],
                    elem_id=f"elem-{e['sym']}",
                    elem_classes=["period-btn"],
                    scale=0,
                    min_width=48
                )

                btn_map[e["sym"]] = b

                b.click(
                    toggle_element,
                    inputs=[
                        gr.State(e["sym"]),
                        selected_state
                    ],
                    outputs=[
                        selected_state,
                        chemsys_input
                    ]
                )


    result_table = gr.Dataframe(
            label="Search results",
            interactive=False
        )
    gr.Markdown("<hr style='margin: 10px 0 20px 0; border: 2px; height:2px; background:#e53e3e;'>")
    gr.Markdown("## Method2: Upload structre")
    
    file = gr.File(label='Upload structre')
    gr.Markdown("<hr style='margin: 10px 0 20px 0; border: 2px dashed #2374b8; background: transparent;'>")
    
    
    gr.Markdown("# Properties")
    with gr.Row(equal_height=True):
        max_index = gr.Number(label="Max miller index", value=2, minimum=1, step=1, precision=0)
        thickness = gr.Number(label="Slab thickness", value=10, minimum=6,  step=0.1)
        vacuum = gr.Number(label="Slab vacuum", value=15, minimum=10,  step=0.1)
        work_dir = gr.Textbox(label='Work dir')
    with gr.Row(equal_height=True):
        structure = gr.Plot(label='Structure')
        wulff = gr.Plot(label='Wulff shape')
    
    surface_table1 = gr.Dataframe(
        label="Surface properties",
        interactive=False
    )
    surface_table2 = gr.Dataframe(
        label="Surface properties",
        interactive=False
    )
    
    clear_btn.click(
        clear_selected,
        outputs=[selected_state, chemsys_input]
    )
    file.upload(show_surf_info, [file, max_index, thickness, vacuum], [structure, wulff, surface_table1, surface_table2, work_dir])
    result_table.select(show_mp_surf_info, [api_key, max_index, thickness, vacuum], [structure, wulff, surface_table1, surface_table2, work_dir])

    search_btn.click(
        mp_search,
        inputs=[
            chemsys_input,
            api_key
        ],
        outputs=[result_table]
    )

demo.launch()
