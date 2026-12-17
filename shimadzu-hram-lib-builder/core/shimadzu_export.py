"""Export curated MS/MS library entries strictly matching Shimadzu LabSolutions HRAM CSV schema."""

from __future__ import annotations

import csv
import io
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

        row: List[str] = [
            str(idx),
            rec.cas or "",
            rec.compound_name or "",
            rec.synonym or "",
            f"{rec.exact_mass:.6f}" if rec.exact_mass is not None else "",
            rec.formula or "",
            "",  # 结构式文件夹
            "",  # 结构式
            rec.category_type or "",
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
            rec.ionization or "ESI",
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
