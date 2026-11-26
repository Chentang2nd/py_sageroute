# py_sageroute

基于 **SAGERoute (DATE 2023)** 与 **SAGERoute 2.0 (DATE 2024)** 论文及 **PKU-IDEA/PANDA** 接口规范实现的独立 Python 模拟集成电路布线后端。

## 核心算法与模块映射

| 模块 | 对应算法与职责 |
|---|---|
| `src/py_sageroute/gds_io.py` | 原生二进制 GDSII v6.0 读写器（IBM System/360 浮点编解码、`SREF` 展平、`ENDLIB` 字节完整性审计） |
| `src/py_sageroute/db.py` / `parsers.py` | 1 nm 整数 DBU 版图数据库 `HierDB`，支持 `lef.json`、`allconfig.json`、SPICE 网表、PCell GDS 及 `gp.gds`/`pp.gds` 刚体变换反演 |
| `src/py_sageroute/post_place.py` | 布局后衬底保护环（Guard Ring）、顶层电源条（`M6` IO Stripes）识别及敏感差分对绕行禁布区生成 |
| `src/py_sageroute/steiner.py` | SAGERoute Alg. 1：哈夫曼启发式自底向上电流加权 $k$-叉 Steiner 树与虚节点（Dummy Node）补齐 |
| `src/py_sageroute/wire_sizing.py` | 基于 `scipy.optimize.linprog(..., method="highs")` 的逆线宽（$z_e = 1/w_e$）线性规划线宽优化（EM、IR-Drop、差分对称压降、路径电阻与寄生电容约束） |
| `src/py_sageroute/symmetry.py` | 自动对称轴检测（垂直镜像/水平镜像/中心对称）及全对称、自对称、部分对称引脚配对 |
| `src/py_sageroute/hierarchical.py` | SAGERoute 2.0 层次化子电路边界虚引脚（Fake Pin）二次规划（SLSQP QP）分配与多比特总线捆绑布线 |
| `src/py_sageroute/drc.py` / `via_selector.py` | 空间哈希网格 DRC 引擎（最小间距、宽线并行跑线长度 PRL、线端 EOL、通孔间距）与通孔去重/线段合并 |
| `src/py_sageroute/grid_graph.py` / `astar_router.py` | 非均匀 3D 网格 + Off-Grid 精确引脚接入、方向感知低折弯 A*、自引导对称布线（SAGERoute Alg. 2）与协商拥塞拆线重布（Rip-up & Reroute） |
| `src/py_sageroute/verifier.py` | 独立物理几何签核器：从落盘 `<top>.route.gds` 重新读取多边形并构建 3D 空间并查集（Union-Find），逐指（Per-Finger）验证开路、网间短路及 LVS 端口标签 |

## 运行方式（`uv` 隔离环境）

### 1. 运行测试套件

```powershell
Set-Location d:\work\Claud\panda_native_colab\py_sageroute; uv run pytest -v
```

### 2. 运行 TSMC N65 `double_tail_comparator` 布线（`pdk-accurate` 模式）

```powershell
Set-Location d:\work\Claud\panda_native_colab\py_sageroute; uv run py-sageroute `
  --tech_json ..\inputs\lef.json `
  --config_json ..\inputs\allconfig.json `
  --netlist ..\inputs\topology_clean.sp `
  --cell_gds_dir ..\inputs\pcells `
  --sym_group_json ..\inputs\multi_symmetric_group.json `
  --sym_net_json ..\inputs\symmetric_net.json `
  --symmetry_json ..\inputs\symmetry.json `
  --stdcell_json ..\inputs\stdcell.json `
  --pp_gds ..\panda_n65_gds_retry_20261116T091130Z\double_tail_comparator.pp.gds `
  --gp_gds ..\panda_n65_gds_retry_20261116T091130Z\double_tail_comparator.gp.gds `
  --output_dir artifacts\n65_pdk_accurate `
  --top_cell double_tail_comparator `
  --rule-mode pdk-accurate
```

## TSMC N65 基准实测对比（`double_tail_comparator`）

| 指标 | 原生 C++ `routing` ELF（600s 重试） | `py_sageroute` (`panda-compat`) | `py_sageroute` (`pdk-accurate`) |
|---|---|---|---|
| 多引脚网络连通数 | `2 / 9` | `2 / 9`（复现 `min_spacing=1500 nm` 瓶颈） | **`9 / 9`（100% 逐指全连通）** |
| 网间物理短路数 | 存在未合并冗余重叠 | `0` | **`0`** |
| LVS 顶层端口标签 | `8 / 8` | `8 / 8` | **`8 / 8`** |
| 通孔数量（Vias） | `3,234,891`（未去重膨胀） | `0` | **`85`（精确去重）** |
| `<top>.route.gds` 体积 | `206.7 MB` | `42.6 KB` | **`65.0 KB`（`ENDLIB` 完整）** |
