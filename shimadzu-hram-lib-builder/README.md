# 岛津 LC/Q-TOF 高分辨 MS/MS 自动建库工作台

面向暴露组学高分辨自建库场景的 Streamlit Web 工具，实现从 **Shimadzu LabSolutions `.mzML`（多 CE）+ 方法参数表 + 标准品总表** 到 **岛津高分辨数据库导入 CSV** 的全流程自动化与可视化人工复核。

## 核心功能

1. **低内存流式解析多 CE `.mzML` / `.mzML.gz`**
   - 采用 `ElementTree.iterparse` 边解析边释放内存，完美适配 Streamlit Community Cloud 免费版资源。
   - 同一套混标只需上传 **1 份方法参数表（`.xlsx`/`.csv`）+ 多个不同 CE 的 `.mzML`**，自动以 `mzML` 内部真实碰撞能量为准，独立建库不融合。
2. **多 CE 跨针 RT 锚定 + 同分异构体识别**
   - 自动叠加所有 CE 的 TIC 色谱图定位候选峰，选定主峰后跨 CE 联动同步。
   - 自动高亮同一针内前体离子相同的同分异构体组，结合参考 RT、已知 MRM 子离子与公库二级谱实现自动分峰与人工确认。
3. **公共质谱库镜像对比工作台（Mirror Plot）**
   - 内置 **PubChem PUG-REST**（带单同位素质量防错阀，自动补全 CAS / SMILES / InChI / InChIKey）。
   - 自动拉取 **MassBank Europe** 与 **MoNA** 同极性 MS/MS 标准谱（亦支持上传本地 `.msp` 谱库离线匹配），计算 **Modified Cosine + Spectral Entropy** 相似度。
   - 提供可交互式上下镜像图对比、多参考谱切换、逐 Scan 微调及 **mzCloud** 一键速查入口。
4. **岛津官方 SOP 四层除杂 + 公库白名单捞回**
   - **第一层**：剔除高于母离子上限的共流出干扰峰与低绝对底噪。
   - **第二层**：基峰归一化至 `10,000,000` 后，按岛津 SOP 4.2 保留 ≥ 5% 强峰与残留母离子；**命中公库标准碎片或总表 MRM Q3 的碎片享低响应白名单优先保留**（默认 ≥ 0.5% 即捞回）。
   - **第三层**：本地纯 Python 子分子式合法性枚举（元素子集 + RDBE 校验），自动识别并剔除既不在公库又无合法子分子式的高响应杂峰。
   - **第四层**：可勾选碎片清单实时重归一化，可选按 SOP 4.2 将碎片与母离子替换为理论精确 $m/z$。
5. **严格复刻岛津库 CSV 导入格式**
   - 严格保留岛津 Library Editor 导出的 37 列固定表头（含特殊空格与 `强度  k` 双空格）、动态峰列扩展、行尾逗号及 `UTF-8 with BOM (CRLF)` 编码。

## 项目结构

```text
shimadzu-hram-lib-builder/
├── app.py                                    # Streamlit 主程序（4大功能标签页）
├── requirements.txt                          # 轻量化依赖
├── .streamlit/config.toml                    # 上传上限与主题配置
├── data/
│   └── 暴露组学标准品总表_标准化版.xlsx         # 内置180条暴露组标准品固定总表
└── core/
    ├── chemistry.py                          # 精确质量、加合推断、快速子分子式校验
    ├── mzml_parser.py                        # 流式 mzML/mzML.gz 解析与多 CE 寻峰
    ├── method_master.py                      # 方法表与总表对齐、异构体分组
    ├── public_db.py                          # PubChem / MassBank / MoNA / 本地 MSP 接口
    ├── spectrum_cleaner.py                   # 相似度打分、四层 SOP+公库白名单除杂引擎
    ├── shimadzu_export.py                    # 岛津高分辨库 CSV 精准导出
    └── plotting.py                           # Plotly 叠加色谱图与镜像对比图
```

## 快速部署（GitHub + Streamlit Community Cloud）

1. 将本仓库全部文件推送到你的 GitHub 仓库（如 `L-Shiheng/shimadzu-hram-lib-builder`）。
2. 登录 [Streamlit Community Cloud](https://share.streamlit.io/)，点击 **New app**。
3. 选择对应仓库、分支（`main`）及入口文件 **`app.py`**，点击 **Deploy** 即可（约 1–2 分钟完成部署）。

## 本地运行（macOS / Windows）

```bash
pip install -r requirements.txt
streamlit run app.py
```

> **上传提速小技巧**：单个未压缩 `.mzML` 约 40–60 MB，建议上传前用 gzip 压缩为 `.mzML.gz`（体积仅约 5–8 MB），本工具原生支持直接拖入解析。
