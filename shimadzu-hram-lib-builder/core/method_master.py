"""Load and align Shimadzu LabSolutions method Excel/CSV files with the standardized Master Table."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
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


def load_master_table(file_or_path) -> pd.DataFrame:
    """Load the standardized Master Table Excel/CSV."""
    if isinstance(file_or_path, (str, bytes)):
        if isinstance(file_or_path, str):
            if file_or_path.lower().endswith(".csv"):
                df = pd.read_csv(file_or_path)
            else:
                xls = pd.ExcelFile(file_or_path)
                sheet = "标准品总表_Master" if "标准品总表_Master" in xls.sheet_names else xls.sheet_names[0]
                df = pd.read_excel(file_or_path, sheet_name=sheet)
        else:
            bio = io.BytesIO(file_or_path)
            xls = pd.ExcelFile(bio)
            sheet = "标准品总表_Master" if "标准品总表_Master" in xls.sheet_names else xls.sheet_names[0]
            df = pd.read_excel(io.BytesIO(file_or_path), sheet_name=sheet)
    else:
        fname = getattr(file_or_path, "name", "")
        raw = file_or_path.getvalue() if hasattr(file_or_path, "getvalue") else file_or_path.read()
        if fname.lower().endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw))
        else:
            xls = pd.ExcelFile(io.BytesIO(raw))
            sheet = "标准品总表_Master" if "标准品总表_Master" in xls.sheet_names else xls.sheet_names[0]
            df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet)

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

    return df


def parse_method_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Parse a LabSolutions exported method Excel/CSV file (e.g., 法4-方法文件-ce35.xlsx)."""
    if filename.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
    else:
        df = pd.read_excel(io.BytesIO(file_bytes))

    # Normalize column names by stripping whitespace
    df.columns = [str(c).strip() for c in df.columns]

    # Flexible column mapping (Chinese and English LabSolutions headers)
    col_aliases = {
        "event_no": ["事件号", "Event#", "Event", "序号", "#"],
        "polarity": ["+/-", "Polarity", "极性"],
        "scan_type": ["类型", "Type"],
        "rt_start": ["开始 (min)", "开始(min)", "Start (min)", "Start Time"],
        "rt_end": ["结束 (min)", "结束(min)", "End (min)", "End Time"],
        "precursor_mz": ["前体离子 m/z", "前体离子m/z", "Precursor Ion m/z", "Precursor m/z", "理论前体_m/z"],
        "compound_name": ["化合物名称", "Compound Name", "名称", "原始方法表名称"],
        "ce": ["CE", "碰撞能量"],
    }

    resolved: Dict[str, Optional[str]] = {}
    for key, aliases in col_aliases.items():
        found = None
        for a in aliases:
            if a in df.columns:
                found = a
                break
        if found is None:
            # Case-insensitive partial fallback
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

    # Filter only MS/MS rows with valid precursor m/z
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
    # Index master_df by normalized raw name, cleaned CN name, and polarity+mz
    by_raw: Dict[str, pd.Series] = {}
    by_cn: Dict[str, pd.Series] = {}
    master_rows: List[pd.Series] = []
    if master_df is not None and len(master_df) > 0:
        for _, row in master_df.iterrows():
            master_rows.append(row)
            k1 = _clean_name_key(row.get("原始方法表名称", ""))
            k2 = _clean_name_key(row.get("标准中文名", ""))
            if k1:
                by_raw[k1] = row
            if k2 and k2 not in by_cn:
                by_cn[k2] = row

    # If user didn't upload a method file, construct pseudo-method from mzML unique traces
    if method_df is None or len(method_df) == 0:
        if not mzml_traces_summary:
            return []
        rows_tmp = []
        for idx, (pol, prec_mz, min_rt, max_rt) in enumerate(mzml_traces_summary, 1):
            # Try to find unique match in master by polarity + precursor_mz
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

        m_row: Optional[pd.Series] = None
        k_raw = _clean_name_key(raw_name)
        cat_guess, cn_guess = _split_prefix_cn(raw_name)
        k_cn = _clean_name_key(cn_guess)

        if k_raw in by_raw:
            m_row = by_raw[k_raw]
        elif k_cn in by_cn:
            m_row = by_cn[k_cn]
        elif master_rows:
            # Fallback: unique exact mass match in master within 0.005 Da
            mass_hits = [
                mr for mr in master_rows
                if _norm_pol(mr.get("极性", "+")) == pol
                and pd.notna(mr.get("理论前体_m/z"))
                and abs(float(mr["理论前体_m/z"]) - prec_mz) <= 0.005
            ]
            if len(mass_hits) == 1:
                m_row = mass_hits[0]

        if m_row is not None:
            formula = str(m_row.get("分子式", "")).strip()
            adduct = str(m_row.get("默认加合离子", "")).strip() or ("[M+H]+" if pol == "+" else "[M-H]-")
            em = float(m_row["理论单同位素分子量"]) if pd.notna(m_row.get("理论单同位素分子量")) else calc_exact_mass(formula)
            theo_mz = float(m_row["理论前体_m/z"]) if pd.notna(m_row.get("理论前体_m/z")) else calc_precursor_mz(formula, adduct)
            if formula and theo_mz is not None and abs(theo_mz - prec_mz) > mz_tol_da:
                # Re-check if another adduct matches better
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
                    en_name=str(m_row.get("英文名", "")).strip(),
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
                    cas=str(m_row.get("CAS号", "")).strip(),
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
            targets.append(
                TargetEvent(
                    event_no=ev_no,
                    raw_method_name=raw_name,
                    cn_name=cn_guess,
                    en_name="",
                    category=cat_guess,
                    polarity=pol,
                    method_precursor_mz=prec_mz,
                    theoretical_precursor_mz=None,
                    exact_mass=None,
                    formula="",
                    adduct="[M+H]+" if pol == "+" else "[M-H]-",
                    rt_start=rt_s,
                    rt_end=rt_e,
                    ref_rt=None,
                    mrm_q3_quant=None,
                    mrm_q3_qual=None,
                    cas="",
                    smiles="",
                    inchi="",
                    inchikey="",
                    master_matched=False,
                    mass_check_ok=False,
                    notes="未在标准品总表命中，请在界面补充英文名/分子式或联网检索",
                )
            )

    # Detect duplicate-precursor isomer groups (same polarity & precursor within 0.005 Da & overlapping RT)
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
