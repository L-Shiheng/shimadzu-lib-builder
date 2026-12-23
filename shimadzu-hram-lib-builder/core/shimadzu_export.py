"""Export curated MS/MS library entries strictly matching Shimadzu LabSolutions HRAM CSV schema,
including optional Structure Folder / Structure (.mol) columns and bundled ZIP packaging."""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Exact 37 fixed column headers from Shimadzu LabSolutions Library Editor CSV export
# (Preserves trailing spaces on '# ' and '前体离子 m/z ' and double space in '强度  k')
SHIMADZU_FIXED_HEADERS: List[str] = [
    "# ",
    "CAS #",
    "化合物名称",
    "同义词/示性式",
    "理论分子量",
    "分子式",
    "结构式文件夹",
    "结构式",
    "类型",
    "URL",
    "描述",
    "色谱柱",
    "保留时间",
    "色谱图描述",
    "前体离子",
    "前体离子 m/z ",
    "前体离子的质谱ID",
    "MS段数",
    "质谱描述",
    "电离方法",
    "质量范围",
    "碰撞能量",
    "碰撞气流量",
    "极性",
    "仪器",
    "数据文件夹",
    "数据文件名",
    "分析者",
    "分析日期和时间",
    "样品信息",
    "SMILES",
    "InChI",
    "提供方",
    "NIST",
    "碰撞气类型",
    "数据描述",
    "峰数",
]


@dataclass
class ExportRecord:
    cas: str
    compound_name: str
    synonym: str
    exact_mass: Optional[float]
    formula: str
    category_type: str
    url: str
    description: str
    column: str
    rt_min: float
    chromatogram_desc: str
    adduct: str
    precursor_mz: float
    ms_stage: int
    spectrum_desc: str
    ionization: str
    ce: float
    cid_gas_flow: str
    polarity: str  # '+' or '-'
    instrument: str
    data_folder: str
    data_filename: str
    analyst: str
    analysis_datetime: str
    sample_info: str
    smiles: str
    inchi: str
    provider: str
    cid_gas_type: str
    data_desc: str
    peaks: List[Tuple[float, int]]  # list of (m/z, normalized_intensity_1e7), sorted by m/z asc
    structure_folder: str = ""  # Column [6] 结构式文件夹 (Windows path without trailing backslash)
    structure_filename: str = ""  # Column [7] 结构式 (e.g., Sulfamerazine.mol)


def format_compound_name(
    en_name: str,
    raw_method_name: str,
    ce: float,
    style: str = "en_cn_ce",
) -> str:
    """Format compound name according to user preference (e.g., Sulfamerazine-磺胺-磺胺甲嘧啶-CE45)."""
    ce_int = int(round(ce)) if abs(ce - round(ce)) < 1e-6 else ce
    ce_tag = f"CE{ce_int}"
    en = (en_name or "").strip()
    raw = (raw_method_name or "").strip()
    if style == "en_cn_ce":
        if en:
            return f"{en}-{raw}-{ce_tag}"
        return f"{raw}-{ce_tag}"
    elif style == "raw_ce":
        return f"{raw}-{ce_tag}"
    elif style == "en_space_cn_ce":
        if en:
            return f"{en} {raw}-{ce_tag}"
        return f"{raw}-{ce_tag}"
    return f"{raw}-{ce_tag}"


def normalize_windows_folder(folder_path: str) -> str:
    """Normalize a Windows folder path for Shimadzu CSV (backslashes, no trailing slash)."""
    if not folder_path:
        return ""
    s = str(folder_path).strip().replace("/", "\\").rstrip("\\")
    return s


def build_shimadzu_csv_bytes(
    records: List[ExportRecord],
    include_smiles_inchi: bool = True,
    trailing_comma: bool = True,
) -> bytes:
    """
    Serialize ExportRecord list into UTF-8-SIG (BOM) CRLF CSV matching Shimadzu LabSolutions format.
    """
    valid_records = [r for r in records if len(r.peaks) > 0]
    max_peaks = max((len(r.peaks) for r in valid_records), default=0)

    header = list(SHIMADZU_FIXED_HEADERS)
    for k in range(1, max_peaks + 1):
        header.append(f"m/z {k}")
        header.append(f"强度  {k}")  # Exact double-space matching demo database.csv
    if trailing_comma:
        header.append("")

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(header)

    for idx, rec in enumerate(valid_records, 1):
        peaks_sorted = sorted(rec.peaks, key=lambda p: p[0])
        min_mz = peaks_sorted[0][0]
        max_mz = peaks_sorted[-1][0]
        mass_range = f"{min_mz:.6f} - {max_mz:.6f}"
        pol_cn = "正" if rec.polarity in ("+", "正", "positive") else "负"

        s_folder = normalize_windows_folder(rec.structure_folder) if rec.structure_filename else ""
        s_file = (rec.structure_filename or "").strip()

        row: List[str] = [
            str(idx),
            rec.cas or "",
            rec.compound_name or "",
            rec.synonym or "",
            f"{rec.exact_mass:.6f}" if rec.exact_mass is not None else "",
            rec.formula or "",
            s_folder,  # 结构式文件夹
            s_file,    # 结构式 (.mol)
            (rec.category_type or "").replace(",", "、").strip(),
            rec.url or "",
            rec.description or "",
            rec.column or "",
            f"{rec.rt_min:.3f}",
            rec.chromatogram_desc or "",
            rec.adduct or ("[M+H]+" if pol_cn == "正" else "[M-H]-"),
            f"{rec.precursor_mz:.6f}",
            "",  # 前体离子的质谱ID
            str(rec.ms_stage),
            rec.spectrum_desc or "",
            rec.ionization or "",
            mass_range,
            f"{rec.ce:.1f}",
            rec.cid_gas_flow or "",
            pol_cn,
            rec.instrument or "LCMS-9050",
            rec.data_folder or "",
            rec.data_filename or "",
            rec.analyst or "",
            rec.analysis_datetime or "",
            rec.sample_info or f"CE{int(round(rec.ce))}",
            rec.smiles if include_smiles_inchi else "",
            rec.inchi if include_smiles_inchi else "",
            rec.provider or "",
            "",  # NIST
            rec.cid_gas_type or "",
            rec.data_desc or "",
            str(len(peaks_sorted)),
        ]
        for mz, norm_i in peaks_sorted:
            row.append(f"{mz:.6f}")
            row.append(str(int(round(norm_i))))
        if trailing_comma:
            row.append("")
        writer.writerow(row)

    return buf.getvalue().encode("utf-8-sig")


def build_library_bundle_zip(
    csv_files: Dict[str, bytes],
    mol_files: Dict[str, str],
    structure_folder_configured: str = "",
) -> bytes:
    """
    Package Shimadzu CSV file(s) and generated .mol structure files into a single ZIP archive.
    """
    bio = io.BytesIO()
    norm_folder = normalize_windows_folder(structure_folder_configured)
    readme_txt = (
        "岛津 LabSolutions Insight 高分辨库导入说明（含 .mol 结构式）\r\n"
        "==========================================================\r\n"
        f"1. 请将本压缩包内的 mol 文件夹中的所有 .mol 文件复制到工作站电脑路径：\r\n"
        f"   {norm_folder or '(CSV 同级目录或您自定义的结构式文件夹)'}\r\n"
        "   （注意：该路径需与 CSV 中「结构式文件夹」列保持完全一致！）\r\n"
        "2. 在 LabSolutions Insight Library Editor 中导入本压缩包内的 .csv 文件。\r\n"
        "3. 导入后点击任意条目，右侧结构图窗口应立即显示二维化学结构式，\r\n"
        "   且可在 Insight Explore 的 Assign 页面直接进行碎片结构归属。\r\n"
        f"\r\n本次共打包 CSV 文件 {len(csv_files)} 个，.mol 结构式文件 {len(mol_files)} 个。\r\n"
    )
    with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as zf:
        for csv_name, csv_bytes in csv_files.items():
            zf.writestr(csv_name, csv_bytes)
        for mol_name, mol_text in sorted(mol_files.items()):
            zf.writestr(f"mol/{mol_name}", mol_text.encode("utf-8"))
        zf.writestr("导入说明.txt", readme_txt.encode("utf-8-sig"))
    return bio.getvalue()


def build_mol_only_zip(
    mol_files: Dict[str, str],
    target_folder: str = r"C:\LabSolutions\MSLibrary",
    pack_title: str = "暴露组学标准品 .mol 结构式包",
) -> bytes:
    """
    Package .mol files flat at ZIP root (for direct extraction into target_folder,
    e.g., C:\LabSolutions\MSLibrary without nested subfolders).
    """
    bio = io.BytesIO()
    norm_folder = normalize_windows_folder(target_folder)
    readme_txt = (
        f"{pack_title}\r\n"
        "==========================================================\r\n"
        f"请将本压缩包内的全部 .mol 文件直接解压/复制到工作站固定路径：\r\n"
        f"  {norm_folder}\r\n\r\n"
        "说明：\r\n"
        "1. 放入后，该目录即为工作站本地固定结构式目录。\r\n"
        "2. 后续日常建库在 Streamlit 中只需单独下载 1 个 .csv 文件并导入\r\n"
        "   LabSolutions Insight，软件会自动从该目录读取二维结构式并内嵌到 .mlb 库中。\r\n"
        f"\r\n本次共包含 .mol 文件：{len(mol_files)} 个。\r\n"
    )
    with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as zf:
        for mol_name, mol_text in sorted(mol_files.items()):
            zf.writestr(mol_name, mol_text.encode("utf-8"))
        zf.writestr("_解压路径说明.txt", readme_txt.encode("utf-8-sig"))
    return bio.getvalue()
