"""Load and align Shimadzu LabSolutions method Excel/CSV files with user-uploaded Master Tables (v3.1).
Features:
- Automatic UTF-8 / UTF-8-SIG / GB18030 / GBK CSV decoding
- Flexible Chinese & English column aliases for both Master Table and Method Table
- Automatic exact mass & precursor m/z completion from molecular formula
- Built-in standardized blank Master Table Excel template generator
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

from core.chemistry import calc_exact_mass, calc_precursor_mz, infer_adduct


@dataclass
class TargetEvent:
    event_no: int
    raw_method_name: str
    cn_name: str
    en_name: str
    category: str
    polarity: str  # '+' or '-'
    method_precursor_mz: float
    theoretical_precursor_mz: Optional[float]
    exact_mass: Optional[float]
    formula: str
    adduct: str
    rt_start: float
    rt_end: float
    ref_rt: Optional[float]
    mrm_q3_quant: Optional[float]
    mrm_q3_qual: Optional[float]
    cas: str
    smiles: str
    inchi: str
    inchikey: str
    compound_id: str = ""
    mol_filename: str = ""
    is_isomer_group: bool = False
    isomer_group_id: str = ""
    master_matched: bool = False
    mass_check_ok: bool = True
    mass_error_mda: Optional[float] = None
    notes: str = ""


def _norm_pol(val: object) -> str:
    s = str(val).strip().lower()
    if s in ("-", "neg", "negative", "负", "负离子"):
        return "-"
    return "+"


def _clean_name_key(name: str) -> str:
    if not name:
        return ""
    s = str(name).strip()
    s = re.sub(r"\s+", "", s)
    s = s.replace("（", "(").replace("）", ")")
    return s.lower()


def _split_prefix_cn(name: str) -> Tuple[str, str]:
    s = str(name).strip()
    if "-" in s:
        cat, rest = s.split("-", 1)
        return cat.strip(), re.sub(r"\+H$", "", rest.strip()).strip()
    return "", re.sub(r"\+H$", "", s).strip()


def _read_csv_flexible(raw_bytes: bytes) -> pd.DataFrame:
    """Read CSV bytes trying UTF-8-SIG, UTF-8, GB18030, GBK, then Latin-1."""
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin1"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
        except Exception as exc:
            last_err = exc
            continue
    raise ValueError(f"无法解码 CSV 文件（已尝试 UTF-8 / GBK / GB18030）：{last_err}")


MASTER_COL_ALIASES: Dict[str, List[str]] = {
    "化合物ID": ["化合物ID", "编号", "ID", "Compound ID", "CompoundID"],
    "原始方法表名称": ["原始方法表名称", "方法表名称", "方法名称", "化合物名称", "名称", "Compound Name", "Method Name", "Name"],
    "标准中文名": ["标准中文名", "中文名", "中文名称", "Chinese Name", "CN Name", "CN"],
    "英文名": ["英文名", "英文名称", "English Name", "EN Name", "English", "Compound", "EN"],
    "分类": ["分类", "类别", "类型", "Category", "Class", "Type"],
    "极性": ["极性", "+/-", "Polarity", "Ion Mode", "Mode"],
    "分子式": ["分子式", "化学式", "Formula", "Molecular Formula", "MF"],
    "默认加合离子": ["默认加合离子", "加合离子", "加合物", "前体离子", "Adduct", "Precursor Type"],
    "理论单同位素分子量": ["理论单同位素分子量", "理论分子量", "精确分子量", "Exact Mass", "Monoisotopic Mass", "MW", "Mass"],
    "理论前体_m/z": ["理论前体_m/z", "理论前体m/z", "理论前体 m/z", "前体离子 m/z", "前体m/z", "Precursor m/z", "Precursor Ion m/z", "m/z"],
    "参考RT(min)": ["参考RT(min)", "参考RT", "保留时间", "RT", "RT(min)", "RT (min)", "Retention Time"],
    "原MRM_定量Q3": ["原MRM_定量Q3", "定量Q3", "定量离子", "Q3", "Quant Q3", "Product Ion 1"],
    "原MRM_定性Q3": ["原MRM_定性Q3", "定性Q3", "定性离子", "Qual Q3", "Product Ion 2"],
    "CAS号": ["CAS号", "CAS #", "CAS#", "CAS", "CAS No", "CAS Number"],
    "SMILES": ["SMILES", "Canonical SMILES", "Isomeric SMILES"],
    "InChI": ["InChI"],
    "InChIKey": ["InChIKey", "InChiKey", "INCHIKEY"],
    "结构式文件名": ["结构式文件名", "结构式", "MOL", "Mol Filename", "Structure"],
}


def _standardize_master_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map flexible Chinese/English column headers onto canonical Master Table column names."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    rename_map: Dict[str, str] = {}
    used_targets = set()

    # Exact matches first
    for canonical, aliases in MASTER_COL_ALIASES.items():
        if canonical in df.columns:
            used_targets.add(canonical)
            continue
        for alias in aliases:
            if alias in df.columns and alias not in rename_map:
                rename_map[alias] = canonical
                used_targets.add(canonical)
                break

    # Case-insensitive fallback for remaining unmapped canonical columns
    col_lower_map = {c.lower(): c for c in df.columns if c not in rename_map and c not in used_targets}
    for canonical, aliases in MASTER_COL_ALIASES.items():
        if canonical in used_targets:
            continue
        for alias in aliases:
            al = alias.lower()
            if al in col_lower_map:
                orig_col = col_lower_map.pop(al)
                rename_map[orig_col] = canonical
                used_targets.add(canonical)
                break

    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def load_master_table(file_or_path) -> pd.DataFrame:
    """Load a standardized or flexible-header Master Table Excel/CSV (supports UTF-8 & GBK)."""
    if isinstance(file_or_path, str):
        if file_or_path.lower().endswith(".csv"):
            with open(file_or_path, "rb") as f:
                df = _read_csv_flexible(f.read())
        else:
            xls = pd.ExcelFile(file_or_path)
            sheet = "标准品总表_Master" if "标准品总表_Master" in xls.sheet_names else xls.sheet_names[0]
            df = pd.read_excel(file_or_path, sheet_name=sheet)
    elif isinstance(file_or_path, bytes):
        if file_or_path[:4] == b"PK\x03\x04":
            xls = pd.ExcelFile(io.BytesIO(file_or_path))
            sheet = "标准品总表_Master" if "标准品总表_Master" in xls.sheet_names else xls.sheet_names[0]
            df = pd.read_excel(io.BytesIO(file_or_path), sheet_name=sheet)
        else:
            df = _read_csv_flexible(file_or_path)
    else:
        fname = getattr(file_or_path, "name", "")
        raw = file_or_path.getvalue() if hasattr(file_or_path, "getvalue") else file_or_path.read()
        if fname.lower().endswith(".csv"):
            df = _read_csv_flexible(raw)
        else:
            xls = pd.ExcelFile(io.BytesIO(raw))
            sheet = "标准品总表_Master" if "标准品总表_Master" in xls.sheet_names else xls.sheet_names[0]
            df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet)

    df = _standardize_master_columns(df)

    # Ensure expected standard columns exist
    expected_str_cols = [
        "化合物ID", "原始方法表名称", "标准中文名", "英文名", "分类",
        "极性", "分子式", "默认加合离子", "CAS号", "SMILES", "InChI", "InChIKey", "结构式文件名",
    ]
    for c in expected_str_cols:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str).str.strip()

    for num_c in ["理论单同位素分子量", "理论前体_m/z", "参考RT(min)", "原MRM_定量Q3", "原MRM_定性Q3"]:
        if num_c not in df.columns:
            df[num_c] = pd.NA
        df[num_c] = pd.to_numeric(df[num_c], errors="coerce")

    # Drop completely empty rows (no name, no formula, no precursor)
    has_any = (
        (df["原始方法表名称"] != "")
        | (df["标准中文名"] != "")
        | (df["英文名"] != "")
        | (df["分子式"] != "")
        | df["理论前体_m/z"].notna()
    )
    df = df[has_any].reset_index(drop=True)

    # Auto-complete derived columns from formula/names if user uploaded a minimal table
    for i, row in df.iterrows():
        if not row["化合物ID"]:
            df.at[i, "化合物ID"] = f"STD{i + 1:03d}"
        if not row["原始方法表名称"]:
            df.at[i, "原始方法表名称"] = row["标准中文名"] or row["英文名"] or f"STD{i + 1:03d}"
        pol = _norm_pol(row["极性"]) if row["极性"] else "+"
        df.at[i, "极性"] = pol
        add = row["默认加合离子"] or ("[M+H]+" if pol == "+" else "[M-H]-")
        df.at[i, "默认加合离子"] = add
        form = row["分子式"]
        if form:
            if pd.isna(row["理论单同位素分子量"]):
                em = calc_exact_mass(form)
                if em is not None:
                    df.at[i, "理论单同位素分子量"] = round(em, 6)
            if pd.isna(row["理论前体_m/z"]):
                pmz = calc_precursor_mz(form, add)
                if pmz is not None:
                    df.at[i, "理论前体_m/z"] = round(pmz, 6)

    return df


def build_blank_master_template_xlsx() -> bytes:
    """Generate a standardized blank Master Table Excel template with 2 public textbook examples."""
    sample_rows = [
        {
            "化合物ID": "STD001",
            "原始方法表名称": "示例-咖啡因",
            "标准中文名": "咖啡因",
            "英文名": "Caffeine",
            "分类": "示例标准品",
            "极性": "+",
            "分子式": "C8H10N4O2",
            "理论单同位素分子量": 194.080376,
            "默认加合离子": "[M+H]+",
            "理论前体_m/z": 195.087652,
            "参考RT(min)": 5.20,
            "原MRM_定量Q3": 138.07,
            "原MRM_定性Q3": 110.07,
            "CAS号": "58-08-2",
            "SMILES": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            "InChI": "InChI=1S/C8H10N4O2/c1-10-4-9-6-5(10)7(13)12(3)8(14)11(6)2/h4H,1-3H3",
            "InChIKey": "RYYVLZVUVIJVGH-UHFFFAOYSA-N",
            "结构式文件名": "Caffeine.mol",
        },
        {
            "化合物ID": "STD002",
            "原始方法表名称": "示例-对乙酰氨基酚",
            "标准中文名": "对乙酰氨基酚",
            "英文名": "Acetaminophen",
            "分类": "示例标准品",
            "极性": "+",
            "分子式": "C8H9NO2",
            "理论单同位素分子量": 151.063329,
            "默认加合离子": "[M+H]+",
            "理论前体_m/z": 152.070605,
            "参考RT(min)": 3.85,
            "原MRM_定量Q3": 110.06,
            "原MRM_定性Q3": 93.03,
            "CAS号": "103-90-2",
            "SMILES": "CC(=O)NC1=CC=C(C=C1)O",
            "InChI": "InChI=1S/C8H9NO2/c1-6(10)9-7-2-4-8(11)5-3-7/h2-5,11H,1H3,(H,9,10)",
            "InChIKey": "RZVAJINKPMORJF-UHFFFAOYSA-N",
            "结构式文件名": "Acetaminophen.mol",
        },
    ]
    guide_rows = [
        {"字段名": "原始方法表名称", "是否必填": "强烈建议", "说明": "与 LabSolutions 方法表中的「化合物名称」对应，用于自动精确对齐（忽略空格与全半角括号）。"},
        {"字段名": "英文名", "是否必填": "推荐填写", "说明": "用于自动联网查询 PubChem 与 MassBank/MoNA；若只填中文名，工作台也支持联网自动中文→英文匹配与精确质量核验。"},
        {"字段名": "分子式", "是否必填": "推荐填写", "说明": "如 C8H10N4O2，程序自动重算理论分子量与理论前体 m/z，并用于 SOP 子分子式验证。"},
        {"字段名": "极性 / 默认加合离子", "是否必填": "建议填写", "说明": "极性填 + 或 -；加合离子如 [M+H]+、[M-H]-、[M+NH4]+、[M+Na]+、[M+HCOO]-。"},
        {"字段名": "参考RT(min) / 原MRM_定量Q3", "是否必填": "可选", "说明": "多峰、同分异构体或无公库谱时，辅助自动定峰与低响应特征碎片白名单捞回。"},
        {"字段名": "CAS号 / SMILES / InChIKey", "是否必填": "可选", "说明": "可直接留空，上传后在「③ 导出建库 → 总表与 MOL 管理」一键通过 PubChem 批量补全并下载保存。"},
        {"字段名": "表头与编码兼容性", "是否必填": "提示", "说明": "兼容常见中英文表头（如 Name/Formula/CAS/RT）及 UTF-8/GBK 编码 CSV；您上传的总表仅存在当前浏览器临时会话中，关闭即销毁。"},
    ]
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        pd.DataFrame(sample_rows).to_excel(writer, sheet_name="标准品总表_Master", index=False)
        pd.DataFrame(guide_rows).to_excel(writer, sheet_name="填写说明", index=False)
    return bio.getvalue()


def parse_method_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Parse a LabSolutions exported method Excel/CSV file (supports UTF-8 & GBK CSV and optional metadata cols)."""
    if filename.lower().endswith(".csv"):
        df = _read_csv_flexible(file_bytes)
    else:
        df = pd.read_excel(io.BytesIO(file_bytes))

    df.columns = [str(c).strip() for c in df.columns]

    col_aliases = {
        "event_no": ["事件号", "Event#", "Event", "序号", "#"],
        "polarity": ["+/-", "Polarity", "极性"],
        "scan_type": ["类型", "Type"],
        "rt_start": ["开始 (min)", "开始(min)", "Start (min)", "Start Time"],
        "rt_end": ["结束 (min)", "结束(min)", "End (min)", "End Time"],
        "precursor_mz": ["前体离子 m/z", "前体离子m/z", "Precursor Ion m/z", "Precursor m/z", "理论前体_m/z"],
        "compound_name": ["化合物名称", "Compound Name", "名称", "原始方法表名称", "Name"],
        "ce": ["CE", "碰撞能量"],
        # Optional metadata columns if user adds them directly to method table
        "en_name": ["英文名", "英文名称", "English Name", "EN Name"],
        "formula": ["分子式", "化学式", "Formula", "Molecular Formula"],
        "cas": ["CAS号", "CAS #", "CAS#", "CAS"],
        "adduct": ["默认加合离子", "加合离子", "Adduct"],
    }

    resolved: Dict[str, Optional[str]] = {}
    for key, aliases in col_aliases.items():
        found = None
        for a in aliases:
            if a in df.columns:
                found = a
                break
        if found is None:
            for c in df.columns:
                if any(a.lower() == c.lower() for a in aliases):
                    found = c
                    break
        resolved[key] = found

    if resolved["precursor_mz"] is None:
        raise ValueError(f"方法文件缺少前体离子列，检测到列: {list(df.columns)}")

    out = pd.DataFrame()
    out["event_no"] = (
        pd.to_numeric(df[resolved["event_no"]], errors="coerce").fillna(pd.Series(range(1, len(df) + 1))).astype(int)
        if resolved["event_no"]
        else range(1, len(df) + 1)
    )
    out["polarity"] = df[resolved["polarity"]].apply(_norm_pol) if resolved["polarity"] else "+"
    out["scan_type"] = df[resolved["scan_type"]].astype(str).str.strip() if resolved["scan_type"] else "MS/MS"
    out["rt_start"] = pd.to_numeric(df[resolved["rt_start"]], errors="coerce").fillna(0.0) if resolved["rt_start"] else 0.0
    out["rt_end"] = pd.to_numeric(df[resolved["rt_end"]], errors="coerce").fillna(60.0) if resolved["rt_end"] else 60.0
    out["precursor_mz"] = pd.to_numeric(df[resolved["precursor_mz"]], errors="coerce")
    out["compound_name"] = (
        df[resolved["compound_name"]].fillna("").astype(str).str.strip()
        if resolved["compound_name"]
        else out["precursor_mz"].apply(lambda x: f"Precursor_{x:.4f}")
    )

    for opt_k in ("en_name", "formula", "cas", "adduct"):
        if resolved[opt_k]:
            out[opt_k] = df[resolved[opt_k]].fillna("").astype(str).str.strip()
        else:
            out[opt_k] = ""

    mask_ms2 = out["precursor_mz"].notna() & (out["precursor_mz"] > 0)
    if resolved["scan_type"]:
        mask_ms2 = mask_ms2 & out["scan_type"].str.upper().str.contains("MS/MS|MS2|PRODUCT", na=True)
    out = out[mask_ms2].reset_index(drop=True)
    return out


def align_method_with_master(
    method_df: Optional[pd.DataFrame],
    master_df: Optional[pd.DataFrame],
    mzml_traces_summary: Optional[List[Tuple[str, float, float, float]]] = None,
    mz_tol_da: float = 0.01,
) -> List[TargetEvent]:
    """
    Build TargetEvent list by aligning method_df (or fallback mzML traces) with master_df.
    Also detects duplicate-precursor isomer groups sharing overlapping RT windows.
    """
    by_raw: Dict[str, pd.Series] = {}
    by_cn: Dict[str, pd.Series] = {}
    by_en: Dict[str, pd.Series] = {}
    master_rows: List[pd.Series] = []
    if master_df is not None and len(master_df) > 0:
        for _, row in master_df.iterrows():
            master_rows.append(row)
            k1 = _clean_name_key(row.get("原始方法表名称", ""))
            k2 = _clean_name_key(row.get("标准中文名", ""))
            k3 = _clean_name_key(row.get("英文名", ""))
            if k1:
                by_raw[k1] = row
            if k2 and k2 not in by_cn:
                by_cn[k2] = row
            if k3 and k3 not in by_en:
                by_en[k3] = row

    if method_df is None or len(method_df) == 0:
        if not mzml_traces_summary:
            return []
        rows_tmp = []
        for idx, (pol, prec_mz, min_rt, max_rt) in enumerate(mzml_traces_summary, 1):
            matched_name = f"Unknown_{prec_mz:.4f}"
            if master_rows:
                hits = [
                    r for r in master_rows
                    if _norm_pol(r.get("极性", "+")) == pol
                    and pd.notna(r.get("理论前体_m/z"))
                    and abs(float(r["理论前体_m/z"]) - prec_mz) <= mz_tol_da
                ]
                if len(hits) == 1:
                    matched_name = str(hits[0]["原始方法表名称"])
                elif len(hits) > 1:
                    matched_name = " / ".join(str(h["原始方法表名称"]) for h in hits[:3])
            rows_tmp.append(
                {
                    "event_no": idx,
                    "polarity": pol,
                    "rt_start": round(min_rt, 2),
                    "rt_end": round(max_rt, 2),
                    "precursor_mz": prec_mz,
                    "compound_name": matched_name,
                    "en_name": "",
                    "formula": "",
                    "cas": "",
                    "adduct": "",
                }
            )
        method_df = pd.DataFrame(rows_tmp)

    targets: List[TargetEvent] = []
    for _, r in method_df.iterrows():
        ev_no = int(r["event_no"])
        raw_name = str(r["compound_name"]).strip()
        pol = _norm_pol(r["polarity"])
        prec_mz = float(r["precursor_mz"])
        rt_s = float(r["rt_start"])
        rt_e = float(r["rt_end"])

        opt_en = str(r.get("en_name", "") or "").strip()
        opt_formula = str(r.get("formula", "") or "").strip()
        opt_cas = str(r.get("cas", "") or "").strip()
        opt_adduct = str(r.get("adduct", "") or "").strip()

        m_row: Optional[pd.Series] = None
        k_raw = _clean_name_key(raw_name)
        cat_guess, cn_guess = _split_prefix_cn(raw_name)
        k_cn = _clean_name_key(cn_guess)
        k_en = _clean_name_key(opt_en)

        if k_raw in by_raw:
            m_row = by_raw[k_raw]
        elif k_cn in by_cn:
            m_row = by_cn[k_cn]
        elif k_raw in by_en:
            m_row = by_en[k_raw]
        elif k_en and k_en in by_en:
            m_row = by_en[k_en]
        elif master_rows:
            mass_hits = [
                mr for mr in master_rows
                if _norm_pol(mr.get("极性", "+")) == pol
                and pd.notna(mr.get("理论前体_m/z"))
                and abs(float(mr["理论前体_m/z"]) - prec_mz) <= 0.005
            ]
            if len(mass_hits) == 1:
                m_row = mass_hits[0]

        if m_row is not None:
            formula = str(m_row.get("分子式", "")).strip() or opt_formula
            adduct = str(m_row.get("默认加合离子", "")).strip() or opt_adduct or ("[M+H]+" if pol == "+" else "[M-H]-")
            em = float(m_row["理论单同位素分子量"]) if pd.notna(m_row.get("理论单同位素分子量")) else calc_exact_mass(formula)
            theo_mz = float(m_row["理论前体_m/z"]) if pd.notna(m_row.get("理论前体_m/z")) else calc_precursor_mz(formula, adduct)
            if formula and theo_mz is not None and abs(theo_mz - prec_mz) > mz_tol_da:
                alt_add, alt_mz = infer_adduct(formula, prec_mz, pol, tol_da=mz_tol_da)
                if alt_mz is not None and abs(alt_mz - prec_mz) <= mz_tol_da:
                    adduct, theo_mz = alt_add, alt_mz

            err_mda = (prec_mz - theo_mz) * 1000.0 if theo_mz is not None else None
            mass_ok = (abs(err_mda) <= mz_tol_da * 1000.0) if err_mda is not None else True

            targets.append(
                TargetEvent(
                    event_no=ev_no,
                    raw_method_name=raw_name,
                    cn_name=str(m_row.get("标准中文名", "")).strip() or cn_guess,
                    en_name=str(m_row.get("英文名", "")).strip() or opt_en,
                    category=str(m_row.get("分类", "")).strip() or cat_guess,
                    polarity=pol,
                    method_precursor_mz=prec_mz,
                    theoretical_precursor_mz=theo_mz,
                    exact_mass=em,
                    formula=formula,
                    adduct=adduct,
                    rt_start=rt_s,
                    rt_end=rt_e,
                    ref_rt=float(m_row["参考RT(min)"]) if pd.notna(m_row.get("参考RT(min)")) else None,
                    mrm_q3_quant=float(m_row["原MRM_定量Q3"]) if pd.notna(m_row.get("原MRM_定量Q3")) else None,
                    mrm_q3_qual=float(m_row["原MRM_定性Q3"]) if pd.notna(m_row.get("原MRM_定性Q3")) else None,
                    cas=str(m_row.get("CAS号", "")).strip() or opt_cas,
                    smiles=str(m_row.get("SMILES", "")).strip(),
                    inchi=str(m_row.get("InChI", "")).strip(),
                    inchikey=str(m_row.get("InChIKey", "")).strip(),
                    compound_id=str(m_row.get("化合物ID", "")).strip(),
                    mol_filename=str(m_row.get("结构式文件名", "")).strip(),
                    master_matched=True,
                    mass_check_ok=mass_ok,
                    mass_error_mda=err_mda,
                    notes="" if mass_ok else f"方法m/z与总表理论值偏差 {err_mda:+.1f} mDa",
                )
            )
        else:
            auto_en = opt_en
            if not auto_en:
                cand_en = cn_guess or raw_name
                if cand_en and re.fullmatch(r"[A-Za-z0-9\s\-(),.'\[\]/+]+", cand_en) and any(ch.isalpha() for ch in cand_en):
                    if not cand_en.lower().startswith(("unknown_", "precursor_")):
                        auto_en = cand_en

            em = calc_exact_mass(opt_formula) if opt_formula else None
            adduct = opt_adduct or ("[M+H]+" if pol == "+" else "[M-H]-")
            theo_mz = None
            err_mda = None
            mass_ok = False
            if opt_formula:
                inferred_add, inferred_mz = infer_adduct(opt_formula, prec_mz, pol, tol_da=mz_tol_da)
                if inferred_mz is not None:
                    adduct, theo_mz = inferred_add, inferred_mz
                    err_mda = (prec_mz - theo_mz) * 1000.0
                    mass_ok = abs(err_mda) <= mz_tol_da * 1000.0

            targets.append(
                TargetEvent(
                    event_no=ev_no,
                    raw_method_name=raw_name,
                    cn_name=cn_guess,
                    en_name=auto_en,
                    category=cat_guess,
                    polarity=pol,
                    method_precursor_mz=prec_mz,
                    theoretical_precursor_mz=theo_mz,
                    exact_mass=em,
                    formula=opt_formula,
                    adduct=adduct,
                    rt_start=rt_s,
                    rt_end=rt_e,
                    ref_rt=None,
                    mrm_q3_quant=None,
                    mrm_q3_qual=None,
                    cas=opt_cas,
                    smiles="",
                    inchi="",
                    inchikey="",
                    master_matched=False,
                    mass_check_ok=mass_ok,
                    mass_error_mda=err_mda,
                    notes=(
                        "方法表自带分子式(质量校验通过)"
                        if (opt_formula and mass_ok)
                        else "待联网匹配（支持中文名自动解析与精确质量核验）"
                    ),
                )
            )

    buckets: Dict[Tuple[str, float], List[TargetEvent]] = {}
    for t in targets:
        key = (t.polarity, round(t.method_precursor_mz, 3))
        buckets.setdefault(key, []).append(t)

    group_counter = 0
    for key, group in buckets.items():
        if len(group) > 1:
            group_counter += 1
            gid = f"ISO-{group_counter} ({key[0]}{key[1]:.3f})"
            for t in group:
                t.is_isomer_group = True
                t.isomer_group_id = gid

    return targets
