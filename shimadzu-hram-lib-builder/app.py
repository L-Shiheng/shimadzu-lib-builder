"""
Shimadzu LC/Q-TOF HRAM MS/MS Library Builder (Exposomics Automation Workbench)
Deployable on GitHub + Streamlit Community Cloud.
"""

from __future__ import annotations

import datetime
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import openpyxl
import pandas as pd
import streamlit as st

from core.chemistry import calc_exact_mass, calc_precursor_mz
from core.method_master import (
    TargetEvent,
    align_method_with_master,
    load_master_table,
    parse_method_file,
)
from core.mzml_parser import (
    CandidatePeak,
    MzMLFileData,
    PrecursorTrace,
    ScanRecord,
    detect_multice_candidate_peaks,
    find_matching_trace,
    parse_mzml_bytes,
)
from core.plotting import build_mirror_plot_fig, build_multice_chromatogram_fig
from core.public_db import (
    ReferenceSpectrum,
    build_mzcloud_url,
    fetch_mol_block,
    fetch_pubchem_metadata,
    fetch_reference_spectra_combined,
    load_bundled_msp_folder,
    make_safe_mol_filename,
    parse_msp_bytes,
)
from core.shimadzu_export import (
    ExportRecord,
    build_library_bundle_zip,
    build_mol_only_zip,
    build_shimadzu_csv_bytes,
    format_compound_name,
    normalize_windows_folder,
)
from core.spectrum_cleaner import (
    CleanedPeakRow,
    CleaningConfig,
    clean_spectrum_four_layer,
    cleaned_rows_to_dataframe,
    rank_reference_spectra_for_ce,
    renormalize_cleaned_rows,
    score_candidate_peaks,
)

st.set_page_config(
    page_title="岛津高分辨 MS/MS 自动建库工作台",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_MASTER_PATH = os.path.join(os.path.dirname(__file__), "data", "暴露组学标准品总表_标准化版.xlsx")
DEFAULT_MOL_FOLDER = r"D:\OneDrive - SHIMADZU\MOL"


# ----------------------------
# Cached loaders & API helpers
# ----------------------------
@st.cache_data(show_spinner=False)
def cached_parse_mzml(file_bytes: bytes, filename: str) -> MzMLFileData:
    return parse_mzml_bytes(file_bytes, filename)


@st.cache_data(show_spinner=False)
def cached_parse_msp(msp_bytes: bytes) -> List[ReferenceSpectrum]:
    return parse_msp_bytes(msp_bytes)


def cached_pubchem(en_name: str, expected_mass: Optional[float], force_refresh: bool = False):
    """Fetch PubChem metadata; only cache successful non-transient hits so 503/timeout failures are ALWAYS retried."""
    cache = st.session_state.setdefault("pubchem_ok_cache", {})
    key = (str(en_name or "").strip().lower(), round(expected_mass, 3) if expected_mass is not None else None)
    if not force_refresh and key in cache:
        return cache[key]
    pc = fetch_pubchem_metadata(en_name, expected_exact_mass=expected_mass)
    # Only cache when CID succeeded AND no transient CAS failure occurred
    if pc.cid is not None and not pc.transient_error:
        cache[key] = pc
    return pc


def cached_public_ms2(
    inchikey: str,
    en_name: str,
    polarity: str,
    use_massbank: bool,
    use_mona: bool,
    skip_mona_if_massbank_hit: bool = True,
    force_refresh: bool = False,
) -> Tuple[List[ReferenceSpectrum], List[str]]:
    """Fetch online MS2 spectra; only cache non-empty results so timeouts/503 never poison cache."""
    cache = st.session_state.setdefault("ms2_ok_cache", {})
    key = (
        str(inchikey or "").strip().upper(),
        str(en_name or "").strip().lower(),
        polarity,
        use_massbank,
        use_mona,
        skip_mona_if_massbank_hit,
    )
    if not force_refresh and key in cache:
        return cache[key], []
    diag: List[str] = []
    sps = fetch_reference_spectra_combined(
        inchikey=inchikey,
        en_name=en_name,
        polarity=polarity,
        local_msp=None,
        use_massbank=use_massbank,
        use_mona=use_mona,
        skip_mona_if_massbank_hit=skip_mona_if_massbank_hit,
        diagnostics=diag,
    )
    if sps:
        cache[key] = sps
    return sps, diag


@st.cache_data(show_spinner=False)
def cached_bundled_msp(data_dir: str) -> Tuple[List[ReferenceSpectrum], List[str]]:
    return load_bundled_msp_folder(data_dir)


def init_state() -> None:
    defaults = {
        "master_df": None,
        "mzml_files": {},  # filename -> MzMLFileData
        "method_df": None,
        "method_filename": "",
        "local_msp": [],
        "targets": [],  # List[TargetEvent]
        "ce_traces_by_target": {},  # idx -> Dict[ce, PrecursorTrace]
        "candidates_by_target": {},  # idx -> List[CandidatePeak]
        "scored_peaks_by_target": {},  # idx -> List[dict]
        "ref_spectra_by_target": {},  # idx -> List[ReferenceSpectrum]
        "curations": {},  # idx -> dict(selected_peak_id, scan_overrides, manual_keep_map, status)
        "active_target_idx": 0,
        "data_ready": False,
        "parse_success_msg": "",
        "mol_cache": {},  # cache_key -> {"mol_text": str, "source": str}
        "mol_fetch_summary": "",
        "master_mol_zip_bytes": None,
        "master_mol_msg": "",
        "inc_mol_zip_bytes": None,
        "inc_mol_msg": "",
        "pubchem_ok_cache": {},
        "ms2_ok_cache": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if st.session_state["master_df"] is None and os.path.exists(DEFAULT_MASTER_PATH):
        st.session_state["master_df"] = load_master_table(DEFAULT_MASTER_PATH)

    if "bundled_msp_loaded" not in st.session_state:
        data_dir = os.path.dirname(DEFAULT_MASTER_PATH)
        b_sps, b_names = cached_bundled_msp(data_dir)
        st.session_state["bundled_msp"] = b_sps
        st.session_state["bundled_msp_names"] = b_names
        if b_sps and not st.session_state["local_msp"]:
            st.session_state["local_msp"] = list(b_sps)
        st.session_state["bundled_msp_loaded"] = True


def build_cleaning_config_from_sidebar() -> CleaningConfig:
    return CleaningConfig(
        ppm_tol=float(st.session_state.get("cfg_ppm_tol", 10.0)),
        min_da_tol=float(st.session_state.get("cfg_min_da_tol", 0.005)),
        mrm_q3_tol_da=float(st.session_state.get("cfg_mrm_tol", 0.15)),
        precursor_upper_margin_da=float(st.session_state.get("cfg_prec_margin", 0.05)),
        min_abs_intensity=float(st.session_state.get("cfg_min_abs_int", 100.0)),
        main_rel_threshold_pct=float(st.session_state.get("cfg_main_rel_pct", 5.0)),
        rescue_min_rel_pct=float(st.session_state.get("cfg_rescue_rel_pct", 0.5)),
        min_peaks_floor=int(st.session_state.get("cfg_min_peaks_floor", 4)),
        protect_precursor=bool(st.session_state.get("cfg_protect_prec", True)),
        auto_drop_unassigned_high=bool(st.session_state.get("cfg_auto_drop_unassigned", True)),
        replace_with_theoretical_mz=bool(st.session_state.get("cfg_replace_theo", False)),
    )


def get_active_scan_for_target_ce(
    t_idx: int,
    ce: float,
) -> Tuple[Optional[ScanRecord], List[ScanRecord]]:
    """Return currently active ScanRecord (respecting candidate selection & manual scan override) and all non-empty scans in trace."""
    ce_traces: Dict[float, PrecursorTrace] = st.session_state["ce_traces_by_target"].get(t_idx, {})
    trace = ce_traces.get(ce)
    all_scans = trace.non_empty_scans if trace else []

    cur = st.session_state["curations"].get(t_idx, {})
    override_scan_num = cur.get("scan_overrides", {}).get(ce)
    if override_scan_num is not None and all_scans:
        for sc in all_scans:
            if sc.scan_num == override_scan_num:
                return sc, all_scans

    sel_pid = cur.get("selected_peak_id")
    cands: List[CandidatePeak] = st.session_state["candidates_by_target"].get(t_idx, [])
    for c in cands:
        if c.peak_id == sel_pid:
            return c.ce_scan_map.get(ce), all_scans

    if cands:
        return cands[0].ce_scan_map.get(ce), all_scans
    return None, all_scans


def get_cleaned_rows_for_target_ce(
    t_idx: int,
    ce: float,
    cfg: CleaningConfig,
    override_replace_theo: Optional[bool] = None,
) -> Tuple[List[CleanedPeakRow], str, Optional[ScanRecord]]:
    """Compute 4-layer cleaned peaks and apply any manual checkbox edits stored in session state."""
    target: TargetEvent = st.session_state["targets"][t_idx]
    scan, _ = get_active_scan_for_target_ce(t_idx, ce)
    if scan is None:
        return [], "该 CE 在此保留时间处无有效二级谱图", None

    refs: List[ReferenceSpectrum] = st.session_state["ref_spectra_by_target"].get(t_idx, [])
    use_cfg = CleaningConfig(**cfg.__dict__)
    if override_replace_theo is not None:
        use_cfg.replace_with_theoretical_mz = override_replace_theo

    rows, qc_msg = clean_spectrum_four_layer(
        scan=scan,
        parent_formula=target.formula,
        adduct=target.adduct,
        polarity=target.polarity,
        theoretical_precursor_mz=target.theoretical_precursor_mz,
        ref_spectra=refs,
        mrm_q3_quant=target.mrm_q3_quant,
        mrm_q3_qual=target.mrm_q3_qual,
        cfg=use_cfg,
    )

    # Apply manual checkbox overrides if user edited this (ce, scan_num)
    cur = st.session_state["curations"].get(t_idx, {})
    manual_map: Dict[float, bool] = cur.get("manual_keep_map", {}).get((ce, scan.scan_num), {})
    if manual_map:
        for r in rows:
            k = round(r.measured_mz, 5)
            if k in manual_map:
                if r.keep != manual_map[k]:
                    r.keep = manual_map[k]
                    r.tag = "人工勾选入库" if r.keep else "人工取消剔除"
        rows = renormalize_cleaned_rows(rows, replace_theoretical=use_cfg.replace_with_theoretical_mz)

    return rows, qc_msg, scan


def run_alignment_and_peak_detection(
    mzml_map: Dict[str, MzMLFileData],
    method_df: Optional[pd.DataFrame],
    master_df: Optional[pd.DataFrame],
    mz_tol_da: float = 0.008,
) -> None:
    """Align method/master/mzMLs and run multi-CE chromatographic peak detection for all targets."""
    # Collect mzML unique traces summary in case method_df is not uploaded
    trace_summary_dict: Dict[Tuple[str, float], Tuple[float, float]] = {}
    for mf in mzml_map.values():
        for (pol, _), tr in mf.traces.items():
            key = (pol, round(tr.precursor_mz, 4))
            rt_lo = float(tr.rt_array[0]) if len(tr.rt_array) else 0.0
            rt_hi = float(tr.rt_array[-1]) if len(tr.rt_array) else 60.0
            if key not in trace_summary_dict:
                trace_summary_dict[key] = (rt_lo, rt_hi)
            else:
                old_lo, old_hi = trace_summary_dict[key]
                trace_summary_dict[key] = (min(old_lo, rt_lo), max(old_hi, rt_hi))

    trace_summary_list = [(k[0], k[1], v[0], v[1]) for k, v in sorted(trace_summary_dict.items())]
    targets = align_method_with_master(method_df, master_df, mzml_traces_summary=trace_summary_list, mz_tol_da=mz_tol_da)

    ce_traces_by_target: Dict[int, Dict[float, PrecursorTrace]] = {}
    candidates_by_target: Dict[int, List[CandidatePeak]] = {}
    scored_peaks_by_target: Dict[int, List[Dict]] = {}
    ref_spectra_by_target: Dict[int, List[ReferenceSpectrum]] = {}
    curations: Dict[int, Dict] = {}

    local_msp: List[ReferenceSpectrum] = st.session_state.get("local_msp", [])

    # Sort mzML files by dominant CE
    for idx, t in enumerate(targets):
        ce_traces: Dict[float, PrecursorTrace] = {}
        for mf in sorted(mzml_map.values(), key=lambda x: x.dominant_ce):
            tr = find_matching_trace(mf, t.method_precursor_mz, t.polarity, tol_da=mz_tol_da)
            if tr is not None:
                ce_val = round(tr.ce if tr.ce > 0 else mf.dominant_ce, 2)
                # Avoid collision if two files share exact CE (add tiny offset or prefer larger TIC)
                if ce_val not in ce_traces or float(np.max(tr.tic_array)) > float(np.max(ce_traces[ce_val].tic_array)):
                    ce_traces[ce_val] = tr

        ce_traces_by_target[idx] = ce_traces
        cands = detect_multice_candidate_peaks(
            ce_traces,
            rt_start=t.rt_start,
            rt_end=t.rt_end,
            max_candidates=5,
        )
        candidates_by_target[idx] = cands

        # Pre-populate any local MSP matches immediately
        local_refs = (
            fetch_reference_spectra_combined(
                inchikey=t.inchikey,
                en_name=t.en_name,
                polarity=t.polarity,
                local_msp=local_msp,
                precursor_mz=t.method_precursor_mz,
                use_massbank=False,
                use_mona=False,
            )
            if local_msp
            else []
        )
        ref_spectra_by_target[idx] = local_refs

        scored = score_candidate_peaks(
            candidates=cands,
            ref_spectra=local_refs,
            theoretical_precursor_mz=t.theoretical_precursor_mz,
            ref_rt=t.ref_rt,
            mrm_q3_quant=t.mrm_q3_quant,
            mrm_q3_qual=t.mrm_q3_qual,
        )
        scored_peaks_by_target[idx] = scored

        default_pid = scored[0]["peak_id"] if scored else None
        curations[idx] = {
            "selected_peak_id": default_pid,
            "scan_overrides": {},
            "manual_keep_map": {},
            "ref_idx_override": {},
            "status": "pending",  # pending / confirmed / skipped
        }

    # Smart distinct peak assignment for isomer groups sharing the exact same candidate list
    isomer_groups: Dict[str, List[int]] = {}
    for idx, t in enumerate(targets):
        if t.is_isomer_group and t.isomer_group_id:
            isomer_groups.setdefault(t.isomer_group_id, []).append(idx)
    for gid, idxs in isomer_groups.items():
        used_pids = set()
        # Sort group members by ref_rt if known
        idxs_sorted = sorted(idxs, key=lambda i: targets[i].ref_rt if targets[i].ref_rt is not None else 999.0)
        for i in idxs_sorted:
            scored = scored_peaks_by_target[i]
            chosen = None
            for item in scored:
                if item["peak_id"] not in used_pids:
                    chosen = item["peak_id"]
                    break
            if chosen is not None:
                curations[i]["selected_peak_id"] = chosen
                used_pids.add(chosen)

    st.session_state["targets"] = targets
    st.session_state["ce_traces_by_target"] = ce_traces_by_target
    st.session_state["candidates_by_target"] = candidates_by_target
    st.session_state["scored_peaks_by_target"] = scored_peaks_by_target
    st.session_state["ref_spectra_by_target"] = ref_spectra_by_target
    st.session_state["curations"] = curations
    st.session_state["active_target_idx"] = 0
    st.session_state["data_ready"] = True


def render_sidebar() -> Dict:
    st.sidebar.title("⚙️ 参数与全局配置")

    with st.sidebar.expander("🧹 SOP 四层除杂与白名单规则", expanded=True):
        st.slider("SOP 相对响应主阈值 (%)", 0.5, 20.0, 5.0, 0.5, key="cfg_main_rel_pct", help="岛津 SOP 4.2 默认 5% (≥500,000 / 10,000,000)")
        st.slider("公库/MRM 白名单低响应捞回下限 (%)", 0.0, 5.0, 0.5, 0.1, key="cfg_rescue_rel_pct", help="命中公库标准碎片或总表 MRM Q3 时，低于 5% 亦优先保留")
        st.number_input("最少保留峰数保底 (SOP 4.2)", 1, 15, 4, 1, key="cfg_min_peaks_floor")
        st.number_input("原始绝对强度底噪下限 (counts)", 0, 5000, 100, 50, key="cfg_min_abs_int")
        col_a, col_b = st.columns(2)
        with col_a:
            st.number_input("质量容差 (ppm)", 2.0, 50.0, 10.0, 1.0, key="cfg_ppm_tol")
        with col_b:
            st.number_input("最小容差 (Da)", 0.001, 0.050, 0.005, 0.001, format="%.3f", key="cfg_min_da_tol")
        st.checkbox("保护残留母离子峰 (SOP 4.2)", value=True, key="cfg_protect_prec")
        st.checkbox("自动剔除无合法子式且未命中公库的高响应杂峰", value=True, key="cfg_auto_drop_unassigned")
        st.checkbox("导出时替换为理论精确 m/z (SOP 4.2)", value=False, key="cfg_replace_theo", help="开启后将母离子与通过子分子式验证的碎片替换为理论精确 m/z")

    with st.sidebar.expander("🌐 公共数据库与检索源", expanded=False):
        use_massbank = st.checkbox("启用 MassBank Europe API (主库)", value=True)
        use_mona = st.checkbox("启用 MoNA REST API (补充库)", value=True)
        skip_mona_on_mb = st.checkbox(
            "MassBank 命中后跳过 MoNA（推荐，提速 5 倍）",
            value=True,
            help="仅当 MassBank 未查到谱图时再请求 MoNA，可大幅缩短等待时间并减少 MoNA 超时。",
        )
        auto_pubchem = st.checkbox("检索时自动用 PubChem 补全 CAS/SMILES/InChI", value=True)

    with st.sidebar.expander("📋 岛津库导出全局元数据预设", expanded=False):
        name_style = st.selectbox(
            "化合物命名格式",
            options=["en_cn_ce", "en_space_cn_ce", "raw_ce"],
            format_func=lambda x: {
                "en_cn_ce": "英文名-原始中文名-CExx (如 Sulfamerazine-磺胺-磺胺甲嘧啶-CE45)",
                "en_space_cn_ce": "英文名 原始中文名-CExx (如 Cimbuterol 兴奋剂-西布特罗-CE45)",
                "raw_ce": "原始中文名-CExx (如 磺胺-磺胺甲嘧啶-CE45)",
            }[x],
            index=0,
        )
        ionization = st.text_input("电离方法", value="ESI")
        cid_gas_flow = st.text_input("碰撞气流量", value="17.0000")
        cid_gas_type = st.text_input("碰撞气类型", value="Argon")
        column_name = st.text_input("色谱柱", value="")
        analyst = st.text_input("分析者", value="System Administrator")
        analysis_dt = st.text_input("分析日期和时间", value=datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S"))
        provider = st.text_input("提供方", value="Shimadzu China Innovation Center")
        default_type = st.text_input("默认类型 (总表有分类时自动附加)", value="暴露组学")
        include_smiles = st.checkbox("CSV 中写入 SMILES 与 InChI", value=True)
        trailing_comma = st.checkbox("严格复刻岛津行尾逗号格式", value=True)

    return {
        "use_massbank": use_massbank,
        "use_mona": use_mona,
        "skip_mona_on_mb": skip_mona_on_mb,
        "auto_pubchem": auto_pubchem,
        "name_style": name_style,
        "ionization": ionization,
        "cid_gas_flow": cid_gas_flow,
        "cid_gas_type": cid_gas_type,
        "column_name": column_name,
        "analyst": analyst,
        "analysis_dt": analysis_dt,
        "provider": provider,
        "default_type": default_type,
        "include_smiles": include_smiles,
        "trailing_comma": trailing_comma,
    }


def main() -> None:
    init_state()
    opts = render_sidebar()
    cfg = build_cleaning_config_from_sidebar()

    st.title("🧪 岛津 LC/Q-TOF 高分辨 MS/MS 自动建库工作台")
    st.caption("支持多 CE 批量解析 · 跨针 RT 锚定 · MassBank/MoNA 镜像对比选峰 · 岛津 SOP 四层除杂与公库白名单捞回 · 岛津库 CSV 一键导出")

    tab_upload, tab_review, tab_overview, tab_export = st.tabs(
        [
            "1️⃣ 数据导入与公库检索",
            "2️⃣ 交互镜像复核工作台",
            "3️⃣ 全批次总览与质控",
            "4️⃣ 岛津 CSV 导出与总表工具",
        ]
    )

    # ==========================================================
    # TAB 1: Data Upload, Alignment, and Public DB Enrichment
    # ==========================================================
    with tab_upload:
        col1, col2 = st.columns([1.2, 1.0])

        with col1:
            st.subheader("① 上传采集数据与方法参数")
            mzml_uploads = st.file_uploader(
                "上传一个或多个不同 CE 的 .mzML / .mzML.gz 文件（建议同混标多 CE 一起拖入）",
                type=["mzml", "gz"],
                accept_multiple_files=True,
                help="推荐本地 gzip 压缩为 .mzML.gz 后上传，体积缩小约 85%，速度极快。",
            )
            method_upload = st.file_uploader(
                "上传对应 LabSolutions 方法参数表（.xlsx / .csv，如 法4-方法文件-ce35.xlsx）",
                type=["xlsx", "xls", "csv"],
                help="同套混标多个 CE 文件只需上传一份方法表，程序自动以 mzML 内部真实 CE 为准。",
            )

        with col2:
            st.subheader("② 标准品总表与可选本地谱库")
            master_upload = st.file_uploader(
                "上传自定义标准品总表（留空则自动使用内置 180 条标准化总表）",
                type=["xlsx", "xls", "csv"],
            )
            if master_upload is not None:
                try:
                    st.session_state["master_df"] = load_master_table(master_upload)
                    st.success(f"已加载自定义总表：{len(st.session_state['master_df'])} 条化合物")
                except Exception as e:
                    st.error(f"总表解析失败：{e}")
            elif st.session_state["master_df"] is not None:
                st.info(f"当前使用内置标准化总表：{len(st.session_state['master_df'])} 条暴露组标准品")

            msp_uploads = st.file_uploader(
                "（可选）上传本地 .msp 参考谱库（支持多选，如 MoNA 导出的 HMDB.msp / MassBank.msp，离线秒匹配）",
                type=["msp"],
                accept_multiple_files=True,
            )
            if msp_uploads:
                merged_sp = list(st.session_state.get("bundled_msp", []))
                for mf_up in msp_uploads:
                    merged_sp.extend(cached_parse_msp(mf_up.getvalue()))
                st.session_state["local_msp"] = merged_sp
                st.success(f"已加载本地/内置 MSP 谱库：共 {len(merged_sp)} 张参考谱图")
            elif st.session_state.get("bundled_msp_names"):
                st.info("已自动加载仓库内置 MSP：" + "、".join(st.session_state["bundled_msp_names"]))

        st.divider()
        col_btn1, col_btn2, col_btn3 = st.columns([1.2, 1.3, 1.2])
        with col_btn1:
            run_parse = st.button("🚀 解析 mzML 并对齐方法与总表", type="primary", use_container_width=True)
        with col_btn2:
            run_db_batch = st.button(
                "🌐 一键联网补全 PubChem 并拉取公库 MS/MS",
                disabled=not st.session_state["data_ready"],
                use_container_width=True,
                help="为本次所有化合物补全 CAS/SMILES/InChI/InChIKey，拉取 MassBank & MoNA 标准谱并重算多峰匹配打分。",
            )
        with col_btn3:
            auto_confirm_btn = st.button(
                "⚡ 一键批量确认高置信度单峰条目",
                disabled=not st.session_state["data_ready"],
                use_container_width=True,
                help="自动将“仅检出 1 个主峰 + 非异构体 + 精确质量校验通过”的条目设为已确认，仅把多峰/异构体留作人工复核。",
            )

        if run_parse:
            if not mzml_uploads:
                st.warning("请先至少上传一个 .mzML 或 .mzML.gz 数据文件。")
            else:
                mzml_map: Dict[str, MzMLFileData] = {}
                prog = st.progress(0.0, text="正在流式解析 mzML 文件...")
                for i, uf in enumerate(mzml_uploads):
                    prog.progress((i + 0.3) / len(mzml_uploads), text=f"正在解析 {uf.name} ...")
                    mzml_map[uf.name] = cached_parse_mzml(uf.getvalue(), uf.name)
                    prog.progress((i + 1.0) / len(mzml_uploads), text=f"已解析 {uf.name}")
                prog.empty()

                method_df = None
                if method_upload is not None:
                    try:
                        method_df = parse_method_file(method_upload.getvalue(), method_upload.name)
                        st.session_state["method_filename"] = method_upload.name
                    except Exception as e:
                        st.error(f"方法表解析失败：{e}")
                        st.stop()

                st.session_state["mzml_files"] = mzml_map
                st.session_state["method_df"] = method_df

                with st.spinner("正在执行方法对齐、异构体检测与多 CE 跨针寻峰..."):
                    run_alignment_and_peak_detection(
                        mzml_map=mzml_map,
                        method_df=method_df,
                        master_df=st.session_state["master_df"],
                    )
                st.session_state["parse_success_msg"] = (
                    f"解析完成！共载入 {len(mzml_map)} 个 mzML 文件，对齐 {len(st.session_state['targets'])} 个目标事件。"
                    " 现在可点击「🌐 一键联网补全 PubChem 并拉取公库 MS/MS」。"
                )
                st.rerun()

        if st.session_state.get("parse_success_msg"):
            st.success(st.session_state["parse_success_msg"])
        elif mzml_uploads and not st.session_state["data_ready"]:
            st.info("已检测到上传的数据文件，请先点击上方左侧「🚀 解析 mzML 并对齐方法与总表」，解析完成后右侧两个按钮将自动解锁。")

        if run_db_batch and st.session_state["data_ready"]:
            st.session_state["parse_success_msg"] = ""
            targets: List[TargetEvent] = st.session_state["targets"]
            prog = st.progress(0.0, text="阶段 1/2：正在通过 PubChem 补全 CAS / SMILES / InChIKey（带限流与自动重试）...")
            local_msp = st.session_state.get("local_msp", [])
            master_df = st.session_state.get("master_df")

            hit_pubchem = 0
            fail_pubchem_names: List[str] = []
            hit_ms2 = 0
            hit_mb = 0
            hit_mona = 0
            hit_local = 0
            all_diag: List[str] = []
            n_tot = max(len(targets), 1)

            # Stage 1: PubChem enrichment (gentle rate-limited + 3x retry + never cache errors)
            for idx, t in enumerate(targets):
                prog.progress((idx + 0.5) / (n_tot * 2), text=f"[阶段 1/2 | {idx+1}/{n_tot}] PubChem 补全 {t.cn_name or t.raw_method_name} ...")
                query_name = t.en_name or t.cn_name
                if opts["auto_pubchem"] and query_name and (not t.cas or not t.inchikey or not t.smiles):
                    pc = cached_pubchem(query_name, t.exact_mass)
                    if pc.cid is not None:
                        if pc.mass_verified or t.exact_mass is None:
                            hit_pubchem += 1
                            if pc.cas and not t.cas:
                                t.cas = pc.cas
                            if pc.smiles and not t.smiles:
                                t.smiles = pc.smiles
                            if pc.inchi and not t.inchi:
                                t.inchi = pc.inchi
                            if pc.inchikey and not t.inchikey:
                                t.inchikey = pc.inchikey
                            if not t.formula and pc.formula:
                                t.formula = pc.formula
                                t.exact_mass = calc_exact_mass(pc.formula)
                                t.theoretical_precursor_mz = calc_precursor_mz(pc.formula, t.adduct)
                            if master_df is not None and t.compound_id:
                                mask = master_df["化合物ID"] == t.compound_id
                                if mask.any():
                                    if t.cas:
                                        master_df.loc[mask, "CAS号"] = t.cas
                                    if t.smiles:
                                        master_df.loc[mask, "SMILES"] = t.smiles
                                    if t.inchi:
                                        master_df.loc[mask, "InChI"] = t.inchi
                                    if t.inchikey:
                                        master_df.loc[mask, "InChIKey"] = t.inchikey
                            if not t.cas:
                                fail_pubchem_names.append(f"{t.cn_name or t.en_name}(无CAS)")
                        else:
                            t.notes = (t.notes + " | " if t.notes else "") + pc.status_msg
                            fail_pubchem_names.append(f"{t.cn_name or t.en_name}(质量校验未通过)")
                    else:
                        fail_pubchem_names.append(f"{t.cn_name or t.en_name}({pc.status_msg})")
                        all_diag.append(f"PubChem: {pc.status_msg}")

            # Stage 2: Concurrent MS/MS reference retrieval (4 workers, skips MoNA when MassBank hits)
            ms2_cache = st.session_state.setdefault("ms2_ok_cache", {})
            skip_mona_flag = bool(opts.get("skip_mona_on_mb", True))

            def _fetch_one_ms2(idx_t: int):
                t_obj = targets[idx_t]
                cache_k = (
                    str(t_obj.inchikey or "").strip().upper(),
                    str(t_obj.en_name or "").strip().lower(),
                    t_obj.polarity,
                    opts["use_massbank"],
                    opts["use_mona"],
                    skip_mona_flag,
                )
                if cache_k in ms2_cache:
                    return idx_t, ms2_cache[cache_k], [], cache_k
                d_msgs: List[str] = []
                sps = fetch_reference_spectra_combined(
                    inchikey=t_obj.inchikey,
                    en_name=t_obj.en_name,
                    polarity=t_obj.polarity,
                    local_msp=None,
                    use_massbank=opts["use_massbank"],
                    use_mona=opts["use_mona"],
                    skip_mona_if_massbank_hit=skip_mona_flag,
                    diagnostics=d_msgs,
                )
                return idx_t, sps, d_msgs, cache_k

            online_results_map: Dict[int, List[ReferenceSpectrum]] = {}
            done_ms2 = 0
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(_fetch_one_ms2, i) for i in range(len(targets))]
                for fut in as_completed(futs):
                    idx_r, sps_r, d_r, ck_r = fut.result()
                    if sps_r:
                        ms2_cache[ck_r] = sps_r
                    online_results_map[idx_r] = sps_r
                    if d_r:
                        all_diag.extend(d_r)
                    done_ms2 += 1
                    prog.progress(
                        0.5 + 0.5 * (done_ms2 / n_tot),
                        text=f"[阶段 2/2 | {done_ms2}/{n_tot}] 并发拉取公库 MS/MS 标准谱...",
                    )

            for idx, t in enumerate(targets):
                online_refs = online_results_map.get(idx, [])
                local_refs = (
                    fetch_reference_spectra_combined(
                        inchikey=t.inchikey,
                        en_name=t.en_name,
                        polarity=t.polarity,
                        local_msp=local_msp,
                        precursor_mz=t.method_precursor_mz,
                        use_massbank=False,
                        use_mona=False,
                    )
                    if local_msp
                    else []
                )
                all_refs = local_refs + online_refs
                st.session_state["ref_spectra_by_target"][idx] = all_refs
                if all_refs:
                    hit_ms2 += 1
                    if any(r.source == "MassBank" for r in all_refs):
                        hit_mb += 1
                    if any("MoNA" in r.source for r in all_refs):
                        hit_mona += 1
                    if any("MSP" in r.source for r in all_refs):
                        hit_local += 1

                cands = st.session_state["candidates_by_target"].get(idx, [])
                scored = score_candidate_peaks(
                    candidates=cands,
                    ref_spectra=all_refs,
                    theoretical_precursor_mz=t.theoretical_precursor_mz,
                    ref_rt=t.ref_rt,
                    mrm_q3_quant=t.mrm_q3_quant,
                    mrm_q3_qual=t.mrm_q3_qual,
                )
                st.session_state["scored_peaks_by_target"][idx] = scored
                if scored and st.session_state["curations"][idx]["status"] == "pending":
                    st.session_state["curations"][idx]["selected_peak_id"] = scored[0]["peak_id"]

            # Re-apply distinct assignment for isomer groups
            isomer_groups: Dict[str, List[int]] = {}
            for idx, t in enumerate(targets):
                if t.is_isomer_group and t.isomer_group_id:
                    isomer_groups.setdefault(t.isomer_group_id, []).append(idx)
            for gid, idxs in isomer_groups.items():
                used_pids = set()
                # Prioritize isomer with highest DB cosine score first
                idxs_sorted = sorted(
                    idxs,
                    key=lambda i: st.session_state["scored_peaks_by_target"][i][0]["total_score"]
                    if st.session_state["scored_peaks_by_target"][i]
                    else 0.0,
                    reverse=True,
                )
                for i in idxs_sorted:
                    for item in st.session_state["scored_peaks_by_target"][i]:
                        if item["peak_id"] not in used_pids:
                            st.session_state["curations"][i]["selected_peak_id"] = item["peak_id"]
                            used_pids.add(item["peak_id"])
                            break

            prog.empty()
            st.success(f"联网检索完成！PubChem 校验补全 {hit_pubchem} 条，成功获取公库 MS/MS 标准谱 {hit_ms2}/{len(targets)} 条 "
                       f"（其中 MassBank 命中 {hit_mb} 条、MoNA 命中 {hit_mona} 条、本地/内置 MSP 命中 {hit_local} 条）。")
            if fail_pubchem_names:
                st.warning(
                    f"⚠️ 以下 {len(fail_pubchem_names)} 条未成功补全 CAS（未写入缓存，可直接再次点击重试）："
                    + "、".join(fail_pubchem_names[:10])
                    + (" 等" if len(fail_pubchem_names) > 10 else "")
                )
            if all_diag:
                uniq_diag = sorted(set(all_diag))[:6]
                st.info("接口诊断提示：" + " ; ".join(uniq_diag))

        if auto_confirm_btn and st.session_state["data_ready"]:
            cnt = 0
            for idx, t in enumerate(st.session_state["targets"]):
                cands = st.session_state["candidates_by_target"].get(idx, [])
                scored = st.session_state["scored_peaks_by_target"].get(idx, [])
                cur = st.session_state["curations"][idx]
                if cur["status"] != "pending":
                    continue
                if len(cands) == 1 and not t.is_isomer_group and t.mass_check_ok and cands[0].max_bpi >= 800:
                    cur["status"] = "confirmed"
                    cnt += 1
                elif len(cands) > 1 and not t.is_isomer_group and scored and scored[0]["best_cosine"] >= 0.85:
                    # Multi-peak but public DB gives high-confidence unique match
                    if len(scored) < 2 or (scored[0]["best_cosine"] - scored[1]["best_cosine"]) >= 0.25:
                        cur["status"] = "confirmed"
                        cnt += 1
            st.success(f"已批量自动确认 {cnt} 条高置信度化合物，其余条目请到【2️⃣ 交互镜像复核工作台】逐一核对。")

        # Show uploaded file summary
        if st.session_state["mzml_files"]:
            st.subheader("已载入的 mzML 文件概览")
            f_rows = []
            for fn, mf in sorted(st.session_state["mzml_files"].items(), key=lambda x: x[1].dominant_ce):
                f_rows.append(
                    {
                        "文件名": fn,
                        "原始 LCD": mf.source_filename,
                        "仪器": mf.instrument,
                        "主极性": mf.dominant_polarity,
                        "碰撞能量 (eV)": mf.dominant_ce,
                        "通道数": len(mf.traces),
                        "总 MS2 扫描": mf.total_ms2_scans,
                        "非空有效扫描": mf.non_empty_ms2_scans,
                    }
                )
            st.dataframe(pd.DataFrame(f_rows), use_container_width=True, hide_index=True)

            # File mismatch warning
            if st.session_state["targets"]:
                matched_ev = sum(1 for idx in range(len(st.session_state["targets"])) if len(st.session_state["ce_traces_by_target"].get(idx, {})) > 0)
                total_ev = len(st.session_state["targets"])
                if matched_ev < total_ev:
                    st.warning(
                        f"⚠️ 注意：方法表共 {total_ev} 个事件，但仅有 {matched_ev} 个在当前 mzML 文件中找到匹配的前体离子通道。请核对方法表与 mzML 是否属于同一混标分法！"
                    )

        # Show editable panel if any new compounds (not in Master Table) were detected
        if st.session_state["data_ready"] and st.session_state["targets"]:
            new_indices = [i for i, t in enumerate(st.session_state["targets"]) if not t.master_matched]
            if new_indices:
                with st.expander(f"🆕 检测到 {len(new_indices)} 个总表外新增化合物（可先补充英文名/分子式，再一键联网补全与追加总表）", expanded=True):
                    st.caption("补充「英文名」（或 CAS号/分子式）并点击保存后，点击上方「🌐 一键联网补全 PubChem 并拉取公库 MS/MS」即可自动拉取 CAS、结构式与公库参考谱，并在 Tab 4 一键追加进固定总表。")
                    new_rows = []
                    for i in new_indices:
                        t = st.session_state["targets"][i]
                        new_rows.append(
                            {
                                "事件号": t.event_no,
                                "原始方法表名称": t.raw_method_name,
                                "方法前体 m/z": round(t.method_precursor_mz, 4),
                                "英文名": t.en_name,
                                "分子式": t.formula,
                                "CAS号": t.cas,
                                "分类": t.category,
                                "默认加合离子": t.adduct,
                            }
                        )
                    df_new_edit = st.data_editor(
                        pd.DataFrame(new_rows),
                        use_container_width=True,
                        hide_index=True,
                        disabled=["事件号", "原始方法表名称", "方法前体 m/z"],
                        key="new_compounds_editor",
                    )
                    if st.button("💾 保存新增化合物信息并重算理论质量", key="save_new_compounds_btn"):
                        for row_pos, t_i in enumerate(new_indices):
                            t = st.session_state["targets"][t_i]
                            ed = df_new_edit.iloc[row_pos]
                            t.en_name = str(ed["英文名"] or "").strip()
                            t.formula = str(ed["分子式"] or "").strip()
                            t.cas = str(ed["CAS号"] or "").strip()
                            t.category = str(ed["分类"] or "").strip()
                            t.adduct = str(ed["默认加合离子"] or t.adduct).strip()
                            if t.formula:
                                em = calc_exact_mass(t.formula)
                                pmz = calc_precursor_mz(t.formula, t.adduct)
                                t.exact_mass = em
                                t.theoretical_precursor_mz = pmz
                                if pmz is not None:
                                    t.mass_error_mda = (t.method_precursor_mz - pmz) * 1000.0
                                    t.mass_check_ok = abs(t.mass_error_mda) <= 10.0
                                    t.notes = "新增化合物(质量校验通过)" if t.mass_check_ok else f"新增化合物(偏差 {t.mass_error_mda:+.1f} mDa)"
                        st.success("新增化合物信息已保存！现在可点击上方「🌐 一键联网补全 PubChem 并拉取公库 MS/MS」。")
                        st.rerun()

    # ==========================================================
    # TAB 2: Interactive Mirror-Plot Curation Workbench
    # ==========================================================
    with tab_review:
        if not st.session_state["data_ready"] or not st.session_state["targets"]:
            st.info("请先在【1️⃣ 数据导入与公库检索】上传 mzML 文件并点击解析。")
        else:
            targets: List[TargetEvent] = st.session_state["targets"]

            # Filter bar
            f_col1, f_col2, f_col3 = st.columns([1.2, 2.2, 1.0])
            with f_col1:
                filter_mode = st.radio(
                    "筛选范围",
                    options=["全部", "仅待复核", "多峰/异构体", "已确认"],
                    horizontal=True,
                    label_visibility="collapsed",
                )

            filtered_indices: List[int] = []
            for i, t in enumerate(targets):
                st_flag = st.session_state["curations"][i]["status"]
                n_cands = len(st.session_state["candidates_by_target"].get(i, []))
                if filter_mode == "全部":
                    filtered_indices.append(i)
                elif filter_mode == "仅待复核" and st_flag == "pending":
                    filtered_indices.append(i)
                elif filter_mode == "多峰/异构体" and (n_cands > 1 or t.is_isomer_group):
                    filtered_indices.append(i)
                elif filter_mode == "已确认" and st_flag == "confirmed":
                    filtered_indices.append(i)

            if not filtered_indices:
                st.success(f"当前筛选条件「{filter_mode}」下没有条目！")
            else:
                if st.session_state["active_target_idx"] not in filtered_indices:
                    st.session_state["active_target_idx"] = filtered_indices[0]

                def _fmt_target_label(i: int) -> str:
                    t = targets[i]
                    st_icon = {"pending": "⏳", "confirmed": "✅", "skipped": "🚫"}[st.session_state["curations"][i]["status"]]
                    n_c = len(st.session_state["candidates_by_target"].get(i, []))
                    iso = " [异构体]" if t.is_isomer_group else ""
                    multi = f" [{n_c}峰]" if n_c > 1 else ""
                    n_ref = len(st.session_state["ref_spectra_by_target"].get(i, []))
                    db_tag = " 🌐" if n_ref > 0 else ""
                    return f"{st_icon} Ev{t.event_no:02d} | {t.raw_method_name} ({t.method_precursor_mz:.4f}){iso}{multi}{db_tag}"

                with f_col2:
                    cur_pos = filtered_indices.index(st.session_state["active_target_idx"])
                    chosen_idx = st.selectbox(
                        "选择化合物",
                        options=filtered_indices,
                        index=cur_pos,
                        format_func=_fmt_target_label,
                        label_visibility="collapsed",
                    )
                    st.session_state["active_target_idx"] = chosen_idx

                with f_col3:
                    nav_c1, nav_c2 = st.columns(2)
                    with nav_c1:
                        if st.button("◀ 上一个", use_container_width=True):
                            st.session_state["active_target_idx"] = filtered_indices[(cur_pos - 1) % len(filtered_indices)]
                            st.rerun()
                    with nav_c2:
                        if st.button("下一个 ▶", use_container_width=True):
                            st.session_state["active_target_idx"] = filtered_indices[(cur_pos + 1) % len(filtered_indices)]
                            st.rerun()

                t_idx = st.session_state["active_target_idx"]
                t = targets[t_idx]
                cur = st.session_state["curations"][t_idx]
                ce_traces: Dict[float, PrecursorTrace] = st.session_state["ce_traces_by_target"].get(t_idx, {})
                cands: List[CandidatePeak] = st.session_state["candidates_by_target"].get(t_idx, [])
                scored_peaks: List[Dict] = st.session_state["scored_peaks_by_target"].get(t_idx, [])
                ref_spectra: List[ReferenceSpectrum] = st.session_state["ref_spectra_by_target"].get(t_idx, [])

                # Header status card
                h_c1, h_c2, h_c3, h_c4 = st.columns([2.2, 1.4, 1.2, 1.0])
                with h_c1:
                    st.markdown(f"### {t.raw_method_name}  `{t.en_name or '未填英文名'}`")
                    meta_parts = [
                        f"分子式: **{t.formula or '缺失'}**",
                        f"加合: **{t.adduct}**",
                        f"理论前体: **{t.theoretical_precursor_mz:.4f}**" if t.theoretical_precursor_mz else f"方法前体: **{t.method_precursor_mz:.4f}**",
                        f"CAS: **{t.cas or '未补全'}**",
                    ]
                    if t.ref_rt is not None:
                        meta_parts.append(f"参考RT: **{t.ref_rt:.3f} min**")
                    st.caption(" | ".join(meta_parts))
                with h_c2:
                    if t.is_isomer_group:
                        st.warning(f"⚠️ 同分异构体组: {t.isomer_group_id}")
                    elif not t.mass_check_ok:
                        st.error(f"❌ 质量校验异常: {t.notes}")
                    else:
                        st.success("✅ 精确质量校验通过")
                with h_c3:
                    if st.button("🌐 单独刷新本条目公库", key=f"single_db_{t_idx}", use_container_width=True):
                        with st.spinner("正在查询 PubChem 与 MassBank/MoNA..."):
                            if t.en_name:
                                pc = cached_pubchem(t.en_name, t.exact_mass, force_refresh=True)
                                if pc.cid and (pc.mass_verified or t.exact_mass is None):
                                    t.cas = t.cas or pc.cas
                                    t.smiles = t.smiles or pc.smiles
                                    t.inchi = t.inchi or pc.inchi
                                    t.inchikey = t.inchikey or pc.inchikey
                            online_refs, _ = cached_public_ms2(
                                t.inchikey,
                                t.en_name,
                                t.polarity,
                                opts["use_massbank"],
                                opts["use_mona"],
                                skip_mona_if_massbank_hit=bool(opts.get("skip_mona_on_mb", True)),
                                force_refresh=True,
                            )
                            local_msp = st.session_state.get("local_msp", [])
                            local_refs = (
                                fetch_reference_spectra_combined(
                                    t.inchikey, t.en_name, t.polarity, local_msp, t.method_precursor_mz, False, False
                                )
                                if local_msp
                                else []
                            )
                            st.session_state["ref_spectra_by_target"][t_idx] = local_refs + online_refs
                            st.session_state["scored_peaks_by_target"][t_idx] = score_candidate_peaks(
                                cands,
                                st.session_state["ref_spectra_by_target"][t_idx],
                                t.theoretical_precursor_mz,
                                t.ref_rt,
                                t.mrm_q3_quant,
                                t.mrm_q3_qual,
                            )
                        st.rerun()
                with h_c4:
                    st.link_button("🔗 打开 mzCloud 速查", build_mzcloud_url(t.en_name, t.inchikey), use_container_width=True)

                if not ce_traces:
                    st.error("当前上传的 mzML 文件中未找到匹配该事件前体离子的扫描通道。")
                else:
                    sorted_ces = sorted(ce_traces.keys())

                    # Layout: Left = Multi-CE Chromatogram + Candidate Peaks; Right = Mirror Plot
                    left_col, right_col = st.columns([1.05, 1.35])

                    with left_col:
                        # Candidate peak selector (cross-CE synced!)
                        if scored_peaks:
                            pid_options = [sp["peak_id"] for sp in scored_peaks]
                            cur_pid = cur.get("selected_peak_id")
                            if cur_pid not in pid_options:
                                cur_pid = pid_options[0]
                                cur["selected_peak_id"] = cur_pid

                            def _fmt_peak_option(pid: int) -> str:
                                sp = next(x for x in scored_peaks if x["peak_id"] == pid)
                                star = "★推荐 " if pid == scored_peaks[0]["peak_id"] else ""
                                db_s = f" | Cos:{sp['best_cosine']:.2f}/Ent:{sp['best_entropy']:.2f}" if ref_spectra else ""
                                mrm_s = f" | MRM:{'+'.join(sp['mrm_hits'])}" if sp["mrm_hits"] else ""
                                rtd_s = f" | ΔRT:{sp['rt_diff']:.2f}m" if sp["rt_diff"] is not None else ""
                                return f"{star}Peak {pid}: RT {sp['apex_rt']:.3f}m (TIC {sp['max_tic']:,.0f}){db_s}{mrm_s}{rtd_s}"

                            new_pid = st.radio(
                                "候选色谱峰选择（选一次全 CE 自动联动）",
                                options=pid_options,
                                index=pid_options.index(cur_pid),
                                format_func=_fmt_peak_option,
                                key=f"peak_radio_{t_idx}",
                            )
                            if new_pid != cur["selected_peak_id"]:
                                cur["selected_peak_id"] = new_pid
                                cur["scan_overrides"] = {}  # reset scan micro-tuning when switching peaks
                                st.rerun()
                        else:
                            st.warning("该事件在采集窗口内未检测到显著色谱峰。")

                        # CE selector for right-hand mirror plot & scan stepping
                        active_ce = st.radio(
                            "查看/微调碰撞能量 (各 CE 独立建库不融合)",
                            options=sorted_ces,
                            format_func=lambda x: f"CE {x:g} eV",
                            horizontal=True,
                            key=f"active_ce_{t_idx}",
                        )

                        active_scan, all_ce_scans = get_active_scan_for_target_ce(t_idx, active_ce)

                        # Plot Multi-CE overlay chromatogram
                        chrom_fig = build_multice_chromatogram_fig(
                            ce_traces=ce_traces,
                            candidates=cands,
                            selected_peak_id=cur.get("selected_peak_id"),
                            active_scan_rt=active_scan.rt_min if active_scan else None,
                            ref_rt=t.ref_rt,
                            rt_start=t.rt_start,
                            rt_end=t.rt_end,
                        )
                        st.plotly_chart(chrom_fig, use_container_width=True)

                        # Scan micro-stepping controls
                        if all_ce_scans and active_scan is not None:
                            scan_nums = [s.scan_num for s in all_ce_scans]
                            pos_s = scan_nums.index(active_scan.scan_num) if active_scan.scan_num in scan_nums else 0
                            sc_c1, sc_c2, sc_c3, sc_c4 = st.columns([0.9, 1.8, 0.9, 1.0])
                            with sc_c1:
                                if st.button("◀ 上一Scan", key=f"prev_sc_{t_idx}_{active_ce}", use_container_width=True, disabled=(pos_s <= 0)):
                                    cur["scan_overrides"][active_ce] = all_ce_scans[pos_s - 1].scan_num
                                    st.rerun()
                            with sc_c2:
                                st.markdown(
                                    f"<div style='text-align:center;padding-top:6px;font-size:13px;'>"
                                    f"<b>Scan #{active_scan.scan_num}</b> | RT {active_scan.rt_min:.3f}m | TIC {active_scan.tic:,.0f}</div>",
                                    unsafe_allow_html=True,
                                )
                            with sc_c3:
                                if st.button("下一Scan ▶", key=f"next_sc_{t_idx}_{active_ce}", use_container_width=True, disabled=(pos_s >= len(all_ce_scans) - 1)):
                                    cur["scan_overrides"][active_ce] = all_ce_scans[pos_s + 1].scan_num
                                    st.rerun()
                            with sc_c4:
                                if st.button("复位峰顶", key=f"reset_sc_{t_idx}_{active_ce}", use_container_width=True):
                                    cur["scan_overrides"].pop(active_ce, None)
                                    st.rerun()

                    with right_col:
                        # Mirror plot controls
                        mc1, mc2, mc3 = st.columns([2.2, 1.0, 1.0])
                        ranked_refs = rank_reference_spectra_for_ce(active_scan, ref_spectra, active_ce) if active_scan else []

                        selected_sim = None
                        with mc1:
                            if ranked_refs:
                                ref_idx_opt = list(range(len(ranked_refs)))
                                saved_ri = cur.get("ref_idx_override", {}).get(active_ce, 0)
                                if saved_ri >= len(ranked_refs):
                                    saved_ri = 0
                                chosen_ri = st.selectbox(
                                    "选择对比的公共库标准谱（按相似度+能量自动排序）",
                                    options=ref_idx_opt,
                                    index=saved_ri,
                                    format_func=lambda k: (
                                        f"{ranked_refs[k].ref_spectrum.source} | {ranked_refs[k].ref_spectrum.accession} "
                                        f"| CE:{ranked_refs[k].ref_spectrum.collision_energy_str or '?'} "
                                        f"| Cos:{ranked_refs[k].cosine:.3f} / Ent:{ranked_refs[k].entropy:.3f} "
                                        f"({ranked_refs[k].matched_peaks}峰)"
                                    ),
                                    key=f"ref_sel_{t_idx}_{active_ce}",
                                )
                                cur.setdefault("ref_idx_override", {})[active_ce] = chosen_ri
                                selected_sim = ranked_refs[chosen_ri]
                            else:
                                st.info("暂无该化合物的公库标准谱（可点击上方「单独刷新本条目公库」或「打开 mzCloud 速查」）。")
                        with mc2:
                            show_dropped = st.checkbox("显示已剔除杂峰", value=True, key=f"show_drop_{t_idx}")
                        with mc3:
                            local_theo_replace = st.checkbox(
                                "替换理论 m/z",
                                value=cfg.replace_with_theoretical_mz,
                                key=f"theo_rep_{t_idx}_{active_ce}",
                            )

                        cleaned_rows, qc_msg, _ = get_cleaned_rows_for_target_ce(
                            t_idx, active_ce, cfg, override_replace_theo=local_theo_replace
                        )

                        if "弱信号" in qc_msg or "饱和" in qc_msg:
                            st.warning(f"SOP 3.4 质控提示：{qc_msg}")
                        else:
                            st.caption(f"SOP 3.4 质控：{qc_msg} | 保留入库峰数：**{sum(1 for r in cleaned_rows if r.keep)}** / {len(cleaned_rows)}")

                        mirror_fig = build_mirror_plot_fig(
                            cleaned_rows=cleaned_rows,
                            ref_spectrum=selected_sim.ref_spectrum if selected_sim else None,
                            cosine=selected_sim.cosine if selected_sim else 0.0,
                            entropy=selected_sim.entropy if selected_sim else 0.0,
                            show_dropped=show_dropped,
                            mrm_q3_quant=t.mrm_q3_quant,
                            mrm_q3_qual=t.mrm_q3_qual,
                            precursor_mz=t.theoretical_precursor_mz or t.method_precursor_mz,
                            ce=active_ce,
                        )
                        st.plotly_chart(mirror_fig, use_container_width=True)

                    # Section 3: Editable fragment list for manual fine-tuning
                    st.markdown(f"#### ③ CE {active_ce:g} eV 碎片清单人工微调（勾选/取消后自动重归一化至 10,000,000）")
                    if cleaned_rows and active_scan is not None:
                        df_peaks = cleaned_rows_to_dataframe(cleaned_rows)
                        edited_df = st.data_editor(
                            df_peaks,
                            use_container_width=True,
                            hide_index=True,
                            disabled=[c for c in df_peaks.columns if c != "入库"],
                            column_config={
                                "入库": st.column_config.CheckboxColumn("入库", width="small"),
                                "实测 m/z": st.column_config.NumberColumn(format="%.4f"),
                                "理论 m/z": st.column_config.NumberColumn(format="%.4f"),
                                "导出 m/z": st.column_config.NumberColumn(format="%.4f"),
                                "相对强度(%)": st.column_config.NumberColumn(format="%.2f%%"),
                            },
                            key=f"peak_editor_{t_idx}_{active_ce}_{active_scan.scan_num}_{local_theo_replace}",
                        )

                        # Detect if user toggled any checkbox
                        new_keep_flags = edited_df["入库"].tolist()
                        old_keep_flags = df_peaks["入库"].tolist()
                        if new_keep_flags != old_keep_flags:
                            manual_map = cur.setdefault("manual_keep_map", {}).setdefault((active_ce, active_scan.scan_num), {})
                            for mz_v, keep_v in zip(edited_df["实测 m/z"].tolist(), new_keep_flags):
                                manual_map[round(float(mz_v), 5)] = bool(keep_v)
                            st.rerun()

                    # Action bar at bottom
                    st.divider()
                    ac1, ac2, ac3, ac4 = st.columns([1.3, 1.6, 1.1, 1.0])
                    with ac1:
                        if st.button("✅ 确认本化合物全 CE 入库", type="primary", use_container_width=True):
                            cur["status"] = "confirmed"
                            st.rerun()
                    with ac2:
                        if st.button("⏭️ 确认并跳至下一个待复核", use_container_width=True):
                            cur["status"] = "confirmed"
                            pending_next = [i for i in range(t_idx + 1, len(targets)) if st.session_state["curations"][i]["status"] == "pending"]
                            if not pending_next:
                                pending_next = [i for i in range(0, t_idx) if st.session_state["curations"][i]["status"] == "pending"]
                            if pending_next:
                                st.session_state["active_target_idx"] = pending_next[0]
                            st.rerun()
                    with ac3:
                        if st.button("🚫 标记跳过 / 需重采", use_container_width=True):
                            cur["status"] = "skipped"
                            st.rerun()
                    with ac4:
                        if st.button("↩️ 重置为待复核", use_container_width=True):
                            cur["status"] = "pending"
                            cur["manual_keep_map"] = {}
                            cur["scan_overrides"] = {}
                            st.rerun()

    # ==========================================================
    # TAB 3: Batch Overview & QC Summary
    # ==========================================================
    with tab_overview:
        if not st.session_state["data_ready"] or not st.session_state["targets"]:
            st.info("请先完成数据导入与解析。")
        else:
            targets = st.session_state["targets"]
            n_total = len(targets)
            n_conf = sum(1 for i in range(n_total) if st.session_state["curations"][i]["status"] == "confirmed")
            n_skip = sum(1 for i in range(n_total) if st.session_state["curations"][i]["status"] == "skipped")
            n_pend = n_total - n_conf - n_skip
            n_multi = sum(1 for i in range(n_total) if len(st.session_state["candidates_by_target"].get(i, [])) > 1 or targets[i].is_isomer_group)

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("总事件数", n_total)
            m2.metric("✅ 已确认入库", n_conf)
            m3.metric("⏳ 待人工复核", n_pend)
            m4.metric("🚫 已跳过", n_skip)
            m5.metric("⚠️ 多峰/异构体", n_multi)

            summary_rows = []
            for idx, t in enumerate(targets):
                cur = st.session_state["curations"][idx]
                cands = st.session_state["candidates_by_target"].get(idx, [])
                scored = st.session_state["scored_peaks_by_target"].get(idx, [])
                sel_sp = next((s for s in scored if s["peak_id"] == cur.get("selected_peak_id")), scored[0] if scored else None)
                ce_traces = st.session_state["ce_traces_by_target"].get(idx, {})
                n_refs = len(st.session_state["ref_spectra_by_target"].get(idx, []))

                summary_rows.append(
                    {
                        "事件号": t.event_no,
                        "审核状态": {"pending": "⏳ 待复核", "confirmed": "✅ 已确认", "skipped": "🚫 跳过"}[cur["status"]],
                        "原始名称": t.raw_method_name,
                        "英文名": t.en_name,
                        "CAS号": t.cas,
                        "分子式": t.formula,
                        "理论前体 m/z": round(t.theoretical_precursor_mz, 4) if t.theoretical_precursor_mz else round(t.method_precursor_mz, 4),
                        "选中RT(min)": round(sel_sp["apex_rt"], 3) if sel_sp else None,
                        "参考RT(min)": round(t.ref_rt, 3) if t.ref_rt else None,
                        "候选峰数": len(cands),
                        "异构体": "是" if t.is_isomer_group else "",
                        "最大BPI": int(round(sel_sp["max_bpi"])) if sel_sp else 0,
                        "公库谱数": n_refs,
                        "最高Cosine": round(sel_sp["best_cosine"], 3) if (sel_sp and n_refs > 0) else None,
                        "覆盖CE数": len(ce_traces),
                        "备注": t.notes,
                    }
                )

            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True, height=520)

    # ==========================================================
    # TAB 4: Shimadzu CSV Export & Master Table Maintenance
    # ==========================================================
    with tab_export:
        st.subheader("📦 导出岛津高分辨数据库导入 CSV（默认自动关联固定 MOL 目录）")
        if not st.session_state["data_ready"] or not st.session_state["targets"]:
            st.info("请先完成数据解析（如需首次初始化总表全部 180 个 .mol 文件，可直接滚动到本页最下方「📚 固定标准品总表与 MOL 库初始化」操作）。")
        else:
            ec1, ec2, ec3 = st.columns([1.4, 1.2, 1.2])
            with ec1:
                export_scope = st.radio(
                    "导出条目范围",
                    options=["confirmed_only", "all_non_skipped"],
                    format_func=lambda x: "仅导出「✅ 已确认」条目" if x == "confirmed_only" else "导出全部非跳过条目（含待复核）",
                    horizontal=True,
                )
            with ec2:
                export_mode = st.radio(
                    "多 CE 文件组织方式",
                    options=["merged_csv", "per_ce_csv"],
                    format_func=lambda x: "合并为一份总 CSV（推荐）" if x == "merged_csv" else "按不同 CE 分别下载",
                    horizontal=True,
                )
            with ec3:
                export_order = st.selectbox(
                    "记录排序方式",
                    options=["by_event_ce", "by_ce_event"],
                    format_func=lambda x: "按化合物顺序 → CE 升序" if x == "by_event_ce" else "按 CE 升序 → 化合物顺序",
                )

            # ---- Fixed Local MOL Folder Configuration ----
            with st.container(border=True):
                st.markdown("#### 🧬 结构式（`.mol`）固定路径关联与增量管理")
                mc1, mc2, mc3 = st.columns([1.15, 1.65, 1.2])
                with mc1:
                    enable_mol = st.checkbox(
                        "自动写入固定 .mol 路径（日常只需导 1 个 CSV）",
                        value=True,
                        help="开启后，无需每次重新下载 .mol，CSV 会直接填入固定目录与标准 .mol 文件名，工作站导入 CSV 时自动读取该目录。",
                    )
                with mc2:
                    mol_folder_input = st.text_input(
                        "工作站固定结构式文件夹（写入 CSV「结构式文件夹」列）",
                        value=st.session_state.get("mol_folder_path", DEFAULT_MOL_FOLDER),
                        disabled=not enable_mol,
                        help="默认指向 D:\OneDrive - SHIMADZU\MOL；OneDrive 同步后所有工作站共用同一目录。",
                    )
                    st.session_state["mol_folder_path"] = mol_folder_input
                with mc3:
                    mol_name_style = st.selectbox(
                        ".mol 文件命名规则（与初始化包保持一致）",
                        options=["en_only", "cas_en"],
                        format_func=lambda x: "英文名.mol (如 Sulfamerazine.mol)" if x == "en_only" else "CAS_英文名.mol (如 127-79-7_Sulfamerazine.mol)",
                        disabled=not enable_mol,
                    )

                eligible_targets: List[Tuple[int, TargetEvent]] = []
                for idx, t in enumerate(st.session_state["targets"]):
                    cur = st.session_state["curations"][idx]
                    if cur["status"] == "skipped":
                        continue
                    if export_scope == "confirmed_only" and cur["status"] != "confirmed":
                        continue
                    eligible_targets.append((idx, t))

                new_in_batch = [(idx, t) for idx, t in eligible_targets if not t.master_matched]
                mol_cache: Dict[str, Dict[str, str]] = st.session_state["mol_cache"]

                def _mol_cache_key(t: TargetEvent) -> str:
                    return t.inchikey or t.en_name or t.cas or t.smiles or t.raw_method_name

                def _resolve_mol_filename(t: TargetEvent) -> str:
                    if t.mol_filename:
                        return t.mol_filename
                    return make_safe_mol_filename(
                        en_name=t.en_name,
                        cas=t.cas,
                        compound_id=t.compound_id,
                        event_no=t.event_no,
                        style=mol_name_style,
                    )

                # Incremental new-compound workflow banner
                if new_in_batch:
                    new_names_preview = "、".join(t.raw_method_name for _, t in new_in_batch[:6])
                    if len(new_in_batch) > 6:
                        new_names_preview += f" 等共 {len(new_in_batch)} 个"
                    st.warning(
                        f"🆕 **本次批次包含 {len(new_in_batch)} 个总表外新增化合物**：{new_names_preview}。"
                        f" 请点击下方按钮仅生成它们的 `.mol` 增量包放到 `{normalize_windows_folder(mol_folder_input)}`，并一键追加到固定总表。"
                    )
                    nc1, nc2, nc3 = st.columns([1.3, 1.3, 1.2])
                    with nc1:
                        if st.button(f"🧬 仅生成 {len(new_in_batch)} 个新增化合物的 .mol 增量包", use_container_width=True):
                            prog = st.progress(0.0, text="正在为新增化合物生成 .mol 增量包...")
                            inc_mols: Dict[str, str] = {}
                            inc_fail: List[str] = []
                            for pos_i, (_, t) in enumerate(new_in_batch):
                                prog.progress((pos_i + 0.2) / max(len(new_in_batch), 1), text=f"获取 {t.en_name or t.raw_method_name} ...")
                                ckey = _mol_cache_key(t)
                                m_txt = mol_cache.get(ckey, {}).get("mol_text", "")
                                if not m_txt:
                                    m_txt, m_src = fetch_mol_block(
                                        inchikey=t.inchikey,
                                        en_name=t.en_name,
                                        smiles=t.smiles,
                                        cas=t.cas,
                                        title=t.en_name or t.cas or t.raw_method_name,
                                    )
                                    if m_txt:
                                        mol_cache[ckey] = {"mol_text": m_txt, "source": m_src}
                                if m_txt:
                                    inc_mols[_resolve_mol_filename(t)] = m_txt
                                else:
                                    inc_fail.append(t.raw_method_name)
                            prog.empty()
                            if inc_mols:
                                st.session_state["inc_mol_zip_bytes"] = build_mol_only_zip(
                                    inc_mols,
                                    target_folder=mol_folder_input,
                                    pack_title="新增化合物 .mol 增量包",
                                )
                                msg = f"已生成 {len(inc_mols)} 个新增 .mol 文件！"
                                if inc_fail:
                                    msg += f"（未获取到：{'、'.join(inc_fail)}）"
                                st.session_state["inc_mol_msg"] = msg
                            else:
                                st.session_state["inc_mol_zip_bytes"] = None
                                st.session_state["inc_mol_msg"] = "未能获取到新增化合物的 .mol，请先在 Tab 1 补充英文名或联网补全 PubChem。"
                            st.rerun()
                    with nc2:
                        if st.session_state.get("inc_mol_zip_bytes"):
                            st.download_button(
                                label="⬇️ 下载新增化合物 .mol 增量包 (.zip)",
                                data=st.session_state["inc_mol_zip_bytes"],
                                file_name=f"Exposomics_MOL_New_{datetime.datetime.now().strftime('%Y%m%d')}.zip",
                                mime="application/zip",
                                type="primary",
                                use_container_width=True,
                            )
                        else:
                            st.caption("生成后此处出现增量包下载按钮，直接解压至固定 MOL 目录即可。")
                    with nc3:
                        if st.button("➕ 将新增化合物一键追加到总表", use_container_width=True):
                            mdf = st.session_state.get("master_df")
                            if mdf is not None:
                                existing_ids = [
                                    int(m.group(1))
                                    for s in mdf["化合物ID"].astype(str)
                                    for m in [re.search(r"(\d+)$", s)]
                                    if m
                                ]
                                next_num = (max(existing_ids) + 1) if existing_ids else (len(mdf) + 1)
                                appended_rows = []
                                for idx_n, t in new_in_batch:
                                    # Find selected RT if available
                                    scored_n = st.session_state["scored_peaks_by_target"].get(idx_n, [])
                                    cur_n = st.session_state["curations"][idx_n]
                                    sel_sp = next((s for s in scored_n if s["peak_id"] == cur_n.get("selected_peak_id")), scored_n[0] if scored_n else None)
                                    rt_val = round(sel_sp["apex_rt"], 3) if sel_sp else t.ref_rt
                                    new_cid = f"EXP{next_num:03d}"
                                    next_num += 1
                                    t.compound_id = new_cid
                                    t.mol_filename = _resolve_mol_filename(t)
                                    t.master_matched = True
                                    new_row = {col: "" for col in mdf.columns}
                                    new_row["化合物ID"] = new_cid
                                    new_row["原始方法表名称"] = t.raw_method_name
                                    new_row["标准中文名"] = t.cn_name or t.raw_method_name
                                    new_row["英文名"] = t.en_name
                                    new_row["分类"] = t.category
                                    if "原细分类" in new_row:
                                        new_row["原细分类"] = t.category
                                    if "是否内标" in new_row:
                                        new_row["是否内标"] = "否"
                                    new_row["极性"] = t.polarity
                                    new_row["分子式"] = t.formula
                                    new_row["理论单同位素分子量"] = round(t.exact_mass, 6) if t.exact_mass else pd.NA
                                    new_row["默认加合离子"] = t.adduct
                                    new_row["理论前体_m/z"] = round(t.theoretical_precursor_mz or t.method_precursor_mz, 6)
                                    new_row["参考RT(min)"] = rt_val if rt_val is not None else pd.NA
                                    new_row["CAS号"] = t.cas
                                    new_row["SMILES"] = t.smiles
                                    new_row["InChI"] = t.inchi
                                    new_row["InChIKey"] = t.inchikey
                                    new_row["结构式文件名"] = t.mol_filename
                                    if "校验状态" in new_row:
                                        new_row["校验状态"] = "本次新增"
                                    if "修订与核查备注" in new_row:
                                        new_row["修订与核查备注"] = f"由工作台于 {datetime.datetime.now().strftime('%Y-%m-%d')} 自动追加"
                                    appended_rows.append(new_row)
                                if appended_rows:
                                    st.session_state["master_df"] = pd.concat(
                                        [mdf, pd.DataFrame(appended_rows)], ignore_index=True
                                    )
                                    st.success(f"已将 {len(appended_rows)} 个新增化合物追加到总表（总计 {len(st.session_state['master_df'])} 条）！请滚动到页面最下方点击「💾 下载最新版标准化总表 (.xlsx)」替换仓库文件。")
                                    st.rerun()
                    if st.session_state.get("inc_mol_msg"):
                        st.info(st.session_state["inc_mol_msg"])
                elif enable_mol:
                    st.success(
                        f"✅ 本次全部 {len(eligible_targets)} 个化合物均已收录在固定总表中：导出 CSV 将自动写入 `{normalize_windows_folder(mol_folder_input)}` 路径，"
                        "**日常无需再单独下载 `.mol` 文件**（如尚未初始化本地目录，请在页面最下方一次性生成全套 180 个 `.mol` 解压到该目录即可）。"
                    )

                # Optional: still allow generating .mol bundle for just the current batch on demand
                with st.expander("（可选）仍需单独生成当前批次的 .mol + CSV 打包 ZIP？点此展开", expanded=False):
                    ready_mol_cnt = sum(
                        1 for _, t in eligible_targets if mol_cache.get(_mol_cache_key(t), {}).get("mol_text")
                    )
                    if st.button(
                        f"🧬 获取当前批次 {len(eligible_targets)} 个化合物的 .mol（当前缓存 {ready_mol_cnt} 个）",
                        disabled=(not enable_mol or len(eligible_targets) == 0),
                    ):
                        prog = st.progress(0.0, text="正在获取当前批次 .mol 文件...")
                        seen_keys = set()
                        ok_n = 0
                        for pos_i, (_, t) in enumerate(eligible_targets):
                            ckey = _mol_cache_key(t)
                            prog.progress((pos_i + 0.2) / max(len(eligible_targets), 1), text=f"[{pos_i+1}/{len(eligible_targets)}] {t.en_name or t.cn_name}")
                            if ckey in seen_keys or mol_cache.get(ckey, {}).get("mol_text"):
                                seen_keys.add(ckey)
                                if mol_cache.get(ckey, {}).get("mol_text"):
                                    ok_n += 1
                                continue
                            seen_keys.add(ckey)
                            mol_txt, mol_src = fetch_mol_block(
                                inchikey=t.inchikey,
                                en_name=t.en_name,
                                smiles=t.smiles,
                                cas=t.cas,
                                title=t.en_name or t.cas or t.compound_id,
                            )
                            if mol_txt:
                                mol_cache[ckey] = {"mol_text": mol_txt, "source": mol_src}
                                ok_n += 1
                        prog.empty()
                        st.session_state["mol_fetch_summary"] = f"当前批次已缓存 {ok_n}/{len(eligible_targets)} 个 .mol 文件。"
                        st.rerun()
                    if st.session_state.get("mol_fetch_summary"):
                        st.info(st.session_state["mol_fetch_summary"])

            # Build ExportRecord list (Fixed local folder mode ALWAYS writes structure_folder + deterministic filename!)
            export_records: List[ExportRecord] = []
            mol_files_for_zip: Dict[str, str] = {}
            mzml_files: Dict[str, MzMLFileData] = st.session_state["mzml_files"]
            ce_to_mf: Dict[float, MzMLFileData] = {round(mf.dominant_ce, 2): mf for mf in mzml_files.values()}
            norm_mol_folder = normalize_windows_folder(mol_folder_input) if enable_mol else ""

            for idx, t in eligible_targets:
                ce_traces = st.session_state["ce_traces_by_target"].get(idx, {})
                mol_fname = _resolve_mol_filename(t) if enable_mol else ""
                ckey = _mol_cache_key(t)
                mol_text = mol_cache.get(ckey, {}).get("mol_text", "") if enable_mol else ""
                if enable_mol and mol_text and mol_fname:
                    mol_files_for_zip[mol_fname] = mol_text

                for ce in sorted(ce_traces.keys()):
                    rows, _, scan = get_cleaned_rows_for_target_ce(idx, ce, cfg)
                    kept_peaks = [(r.output_mz, r.norm_intensity_1e7) for r in rows if r.keep and r.norm_intensity_1e7 > 0]
                    if not kept_peaks or scan is None:
                        continue
                    mf = ce_to_mf.get(round(ce, 2))
                    if mf is None and mzml_files:
                        mf = next(iter(mzml_files.values()))

                    cat_str = f"{opts['default_type']}, {t.category}" if (opts["default_type"] and t.category) else (t.category or opts["default_type"])
                    comp_name = format_compound_name(t.en_name, t.raw_method_name, ce, style=opts["name_style"])
                    prec_out = t.theoretical_precursor_mz if (cfg.replace_with_theoretical_mz and t.theoretical_precursor_mz) else (t.theoretical_precursor_mz or t.method_precursor_mz)

                    export_records.append(
                        ExportRecord(
                            cas=t.cas,
                            compound_name=comp_name,
                            synonym="",
                            exact_mass=t.exact_mass,
                            formula=t.formula,
                            category_type=cat_str,
                            url=f"https://pubchem.ncbi.nlm.nih.gov/#query={t.cas or t.en_name}" if (t.cas or t.en_name) else "",
                            description="",
                            column=opts["column_name"],
                            rt_min=scan.rt_min,
                            chromatogram_desc="",
                            adduct=t.adduct,
                            precursor_mz=prec_out,
                            ms_stage=2,
                            spectrum_desc="",
                            ionization=opts["ionization"],
                            ce=ce,
                            cid_gas_flow=opts["cid_gas_flow"],
                            polarity=t.polarity,
                            instrument=mf.instrument if mf else "LCMS-9050",
                            data_folder=mf.source_folder if mf else "",
                            data_filename=mf.source_filename if mf else "",
                            analyst=opts["analyst"],
                            analysis_datetime=opts["analysis_dt"],
                            sample_info=f"CE{int(round(ce))}",
                            smiles=t.smiles,
                            inchi=t.inchi,
                            provider=opts["provider"],
                            cid_gas_type=opts["cid_gas_type"],
                            data_desc="",
                            peaks=kept_peaks,
                            structure_folder=norm_mol_folder if mol_fname else "",
                            structure_filename=mol_fname,
                        )
                    )

            if export_order == "by_ce_event":
                export_records.sort(key=lambda r: (r.ce, r.compound_name))

            missing_cas_targets = [(idx_m, tm) for idx_m, tm in eligible_targets if not (tm.cas or "").strip()]
            if missing_cas_targets:
                miss_preview = "、".join(tm.cn_name or tm.en_name or tm.raw_method_name for _, tm in missing_cas_targets[:8])
                if len(missing_cas_targets) > 8:
                    miss_preview += f" 等共 {len(missing_cas_targets)} 个"
                st.warning(
                    f"⚠️ **导出前检查：当前有 {len(missing_cas_targets)} 个化合物缺失 CAS 号**（{miss_preview}）。"
                    " 通常是 PubChem 瞬时限流或尚未点击 Tab 1 联网补全所致，建议先点击下方按钮补齐后再导出 CSV。"
                )
                if st.button(
                    f"🔁 一键补全这 {len(missing_cas_targets)} 个缺失的 CAS / SMILES / InChI",
                    key="retry_missing_cas_tab4",
                    type="secondary",
                ):
                    prog_r = st.progress(0.0, text="正在定向重试补全缺失的 CAS / SMILES...")
                    fixed_n = 0
                    still_miss: List[str] = []
                    mdf_cur = st.session_state.get("master_df")
                    for pos_r, (_, tm) in enumerate(missing_cas_targets):
                        q_n = tm.en_name or tm.cn_name
                        prog_r.progress((pos_r + 0.3) / max(len(missing_cas_targets), 1), text=f"[{pos_r+1}/{len(missing_cas_targets)}] 补全 {q_n} ...")
                        if q_n:
                            pc = cached_pubchem(q_n, tm.exact_mass, force_refresh=True)
                            if pc.cid is not None and (pc.mass_verified or tm.exact_mass is None):
                                if pc.cas:
                                    tm.cas = pc.cas
                                if pc.smiles and not tm.smiles:
                                    tm.smiles = pc.smiles
                                if pc.inchi and not tm.inchi:
                                    tm.inchi = pc.inchi
                                if pc.inchikey and not tm.inchikey:
                                    tm.inchikey = pc.inchikey
                                if mdf_cur is not None and tm.compound_id:
                                    msk = mdf_cur["化合物ID"] == tm.compound_id
                                    if msk.any():
                                        if tm.cas:
                                            mdf_cur.loc[msk, "CAS号"] = tm.cas
                                        if tm.smiles:
                                            mdf_cur.loc[msk, "SMILES"] = tm.smiles
                                        if tm.inchi:
                                            mdf_cur.loc[msk, "InChI"] = tm.inchi
                                        if tm.inchikey:
                                            mdf_cur.loc[msk, "InChIKey"] = tm.inchikey
                                if tm.cas:
                                    fixed_n += 1
                                else:
                                    still_miss.append(f"{q_n}(无CAS)")
                            else:
                                still_miss.append(f"{q_n}({pc.status_msg})")
                        else:
                            still_miss.append(f"{tm.raw_method_name}(无英文名)")
                    prog_r.empty()
                    if fixed_n > 0:
                        st.success(f"成功补齐 {fixed_n}/{len(missing_cas_targets)} 个化合物的 CAS 号！")
                    if still_miss:
                        st.warning("仍未补齐：" + "、".join(still_miss[:8]))
                    st.rerun()

            st.info(
                f"当前满足导出条件的数据库记录数：**{len(export_records)} 条**（独立 CE 记录，未融合）"
                + (f" | 结构式目录：`{norm_mol_folder}`" if enable_mol else "")
            )

            if export_records:
                ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
                csv_bundle: Dict[str, bytes] = {}
                if export_mode == "merged_csv":
                    csv_name = f"shimadzu_hram_library_{ts_str}.csv"
                    csv_bundle[csv_name] = build_shimadzu_csv_bytes(
                        export_records,
                        include_smiles_inchi=opts["include_smiles"],
                        trailing_comma=opts["trailing_comma"],
                    )
                else:
                    for ce_val in sorted({r.ce for r in export_records}):
                        sub_recs = [r for r in export_records if r.ce == ce_val]
                        csv_bundle[f"shimadzu_hram_CE{ce_val:g}_{ts_str}.csv"] = build_shimadzu_csv_bytes(
                            sub_recs,
                            include_smiles_inchi=opts["include_smiles"],
                            trailing_comma=opts["trailing_comma"],
                        )

                dl_bar1, dl_bar2 = st.columns([1.4, 1.4])
                with dl_bar1:
                    if export_mode == "merged_csv":
                        only_name, only_bytes = next(iter(csv_bundle.items()))
                        st.download_button(
                            label=f"⬇️ 直接下载岛津高分辨库总 CSV（共 {len(export_records)} 条，已关联固定 MOL 目录）",
                            data=only_bytes,
                            file_name=only_name,
                            mime="text/csv",
                            type="primary",
                            use_container_width=True,
                        )
                with dl_bar2:
                    if enable_mol and mol_files_for_zip:
                        zip_bytes = build_library_bundle_zip(
                            csv_files=csv_bundle,
                            mol_files=mol_files_for_zip,
                            structure_folder_configured=norm_mol_folder,
                        )
                        st.download_button(
                            label=f"📦 打包下载：CSV + 本批次 {len(mol_files_for_zip)} 个 .mol (.zip)",
                            data=zip_bytes,
                            file_name=f"shimadzu_hram_bundle_{ts_str}.zip",
                            mime="application/zip",
                            use_container_width=True,
                        )

                if export_mode == "per_ce_csv":
                    dl_cols = st.columns(min(len(csv_bundle), 4))
                    for i, (fn, fbytes) in enumerate(csv_bundle.items()):
                        with dl_cols[i % len(dl_cols)]:
                            st.download_button(
                                label=f"⬇️ 下载 {fn}",
                                data=fbytes,
                                file_name=fn,
                                mime="text/csv",
                                use_container_width=True,
                            )

                # Preview exported table
                prev_rows = [
                    {
                        "#": i + 1,
                        "CAS #": r.cas,
                        "化合物名称": r.compound_name,
                        "理论分子量": f"{r.exact_mass:.6f}" if r.exact_mass else "",
                        "分子式": r.formula,
                        "结构式 (.mol)": r.structure_filename or "—",
                        "结构式文件夹": r.structure_folder or "—",
                        "保留时间": f"{r.rt_min:.3f}",
                        "前体离子": r.adduct,
                        "前体 m/z": f"{r.precursor_mz:.6f}",
                        "碰撞能量": f"{r.ce:.1f}",
                        "极性": "正" if r.polarity == "+" else "负",
                        "峰数": len(r.peaks),
                        "数据文件名": r.data_filename,
                    }
                    for i, r in enumerate(export_records)
                ]
                st.dataframe(pd.DataFrame(prev_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("📚 固定标准品总表与本地 MOL 库初始化（一次性操作）")
        master_df = st.session_state.get("master_df")
        if master_df is not None:
            if "结构式文件名" not in master_df.columns:
                master_df["结构式文件名"] = ""
            # Populate deterministic 结构式文件名 for any empty rows in master_df
            for idx_m, row_m in master_df.iterrows():
                if not str(row_m.get("结构式文件名", "")).strip():
                    master_df.at[idx_m, "结构式文件名"] = make_safe_mol_filename(
                        en_name=str(row_m.get("英文名", "")).strip(),
                        cas=str(row_m.get("CAS号", "")).strip(),
                        compound_id=str(row_m.get("化合物ID", "")).strip(),
                        style="en_only",
                    )

            missing_cas = int((master_df["CAS号"].astype(str).str.strip() == "").sum())
            missing_ik = int((master_df["InChIKey"].astype(str).str.strip() == "").sum())
            init_mol_folder = st.session_state.get("mol_folder_path", DEFAULT_MOL_FOLDER)
            st.caption(
                f"当前总表共 **{len(master_df)}** 条 | 缺失 CAS：{missing_cas} 条 | 缺失 InChIKey：{missing_ik} 条 | "
                f"默认固定结构式目录：`{normalize_windows_folder(init_mol_folder)}`"
            )

            mc_1, mc_2, mc_3 = st.columns([1.2, 1.3, 1.1])
            with mc_1:
                if st.button("🔍 ① 批量补全总表 CAS / SMILES / InChIKey", use_container_width=True):
                    prog = st.progress(0.0, text="正在通过 PubChem 批量补全总表...")
                    ok_cnt = 0
                    for idx_m, row_m in master_df.iterrows():
                        en = str(row_m.get("英文名", "")).strip()
                        has_cas = bool(str(row_m.get("CAS号", "")).strip())
                        has_ik = bool(str(row_m.get("InChIKey", "")).strip())
                        if en and (not has_cas or not has_ik):
                            em_val = float(row_m["理论单同位素分子量"]) if pd.notna(row_m.get("理论单同位素分子量")) else None
                            pc = cached_pubchem(en, em_val)
                            if pc.cid and pc.mass_verified:
                                ok_cnt += 1
                                if pc.cas and not has_cas:
                                    master_df.at[idx_m, "CAS号"] = pc.cas
                                if pc.smiles:
                                    master_df.at[idx_m, "SMILES"] = pc.smiles
                                if pc.inchi:
                                    master_df.at[idx_m, "InChI"] = pc.inchi
                                if pc.inchikey:
                                    master_df.at[idx_m, "InChIKey"] = pc.inchikey
                        prog.progress((idx_m + 1) / len(master_df), text=f"已处理 {idx_m+1}/{len(master_df)} ({en})")
                    prog.empty()
                    st.session_state["master_df"] = master_df
                    st.success(f"总表补全完成！本次通过精确质量核验并成功补齐 {ok_cnt} 条记录，请点击右侧下载保存新版总表。")

            with mc_2:
                if st.button(f"🧬 ② 一次性生成总表全部 {len(master_df)} 种 .mol 大包（约需 1-2 分钟）", use_container_width=True):
                    prog = st.progress(0.0, text="正在批量生成总表全部 .mol 二维结构式文件...")
                    mol_cache_all: Dict[str, Dict[str, str]] = st.session_state["mol_cache"]
                    all_mols: Dict[str, str] = {}
                    failed_list: List[str] = []
                    for idx_m, row_m in master_df.iterrows():
                        en = str(row_m.get("英文名", "")).strip()
                        cas_v = str(row_m.get("CAS号", "")).strip()
                        ik_v = str(row_m.get("InChIKey", "")).strip()
                        sm_v = str(row_m.get("SMILES", "")).strip()
                        cid_v = str(row_m.get("化合物ID", "")).strip()
                        raw_v = str(row_m.get("原始方法表名称", "")).strip()
                        mol_fn = str(row_m.get("结构式文件名", "")).strip() or make_safe_mol_filename(en, cas_v, cid_v, style="en_only")

                        prog.progress((idx_m + 0.3) / len(master_df), text=f"[{idx_m+1}/{len(master_df)}] 生成 {mol_fn} ...")
                        if mol_fn in all_mols:
                            continue
                        ckey = ik_v or en or cas_v or sm_v or raw_v
                        m_txt = mol_cache_all.get(ckey, {}).get("mol_text", "")
                        if not m_txt:
                            m_txt, m_src = fetch_mol_block(
                                inchikey=ik_v,
                                en_name=en,
                                smiles=sm_v,
                                cas=cas_v,
                                title=en or cas_v or cid_v,
                            )
                            if m_txt:
                                mol_cache_all[ckey] = {"mol_text": m_txt, "source": m_src}
                        if m_txt:
                            all_mols[mol_fn] = m_txt
                        else:
                            failed_list.append(f"{cid_v} {raw_v}")
                    prog.empty()
                    if all_mols:
                        st.session_state["master_mol_zip_bytes"] = build_mol_only_zip(
                            all_mols,
                            target_folder=init_mol_folder,
                            pack_title=f"暴露组学总表全套 .mol 初始化大包（共 {len(all_mols)} 个）",
                        )
                        msg = f"已成功生成 {len(all_mols)} 个独立 .mol 文件！请点击下方下载，直接全部解压到 `{normalize_windows_folder(init_mol_folder)}`。"
                        if failed_list:
                            msg += f"（另有 {len(failed_list)} 条未自动获取，多为氘代内标：{'、'.join(failed_list[:8])}）"
                        st.session_state["master_mol_msg"] = msg
                    else:
                        st.session_state["master_mol_msg"] = "未能生成 .mol 文件，请检查网络连接。"
                    st.rerun()

            with mc_3:
                out_bio = io.BytesIO()
                with pd.ExcelWriter(out_bio, engine="openpyxl") as writer:
                    master_df.to_excel(writer, sheet_name="标准品总表_Master", index=False)
                st.download_button(
                    label="💾 ③ 下载最新版总表 (.xlsx)",
                    data=out_bio.getvalue(),
                    file_name=f"暴露组学标准品总表_标准化版_{datetime.datetime.now().strftime('%Y%m%d')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

            if st.session_state.get("master_mol_msg"):
                if "另有" in st.session_state["master_mol_msg"]:
                    st.warning(st.session_state["master_mol_msg"])
                else:
                    st.success(st.session_state["master_mol_msg"])
            if st.session_state.get("master_mol_zip_bytes"):
                st.download_button(
                    label="📦 下载总表全套 .mol 初始化大包 (.zip) → 直接解压至 D:\OneDrive - SHIMADZU\MOL",
                    data=st.session_state["master_mol_zip_bytes"],
                    file_name=f"Exposomics_MOL_All_{datetime.datetime.now().strftime('%Y%m%d')}.zip",
                    mime="application/zip",
                    type="primary",
                )

if __name__ == "__main__":
    main()
