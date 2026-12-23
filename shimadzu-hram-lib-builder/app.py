"""
Shimadzu LC/Q-TOF HRAM MS/MS Library Builder v3.2
Desktop-grade Single-Screen Four-Quadrant Workstation (Scheme B, tuned for 1920x1200 @ 125%).
- Pure callback-driven state transitions (ZERO st.rerun() in the workstation -> mathematically impossible to enter rerun loops)
- Pixel-locked 34px/36px unified button, popover, link_button, selectbox, and segmented_control alignment
Deployable on GitHub + Streamlit Community Cloud.
"""

from __future__ import annotations

import datetime
import io
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from core.chemistry import calc_exact_mass, calc_precursor_mz, infer_adduct
from core.method_master import (
    TargetEvent,
    align_method_with_master,
    build_blank_master_template_xlsx,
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
    ChineseResolutionResult,
    PubChemInfo,
    ReferenceSpectrum,
    build_mzcloud_url,
    contains_chinese,
    fetch_mol_block,
    fetch_pubchem_metadata,
    fetch_reference_spectra_combined,
    load_bundled_msp_folder,
    make_safe_mol_filename,
    parse_msp_bytes,
    resolve_chinese_compound_name,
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
    cleaned_rows_to_compact_dataframe,
    cleaned_rows_to_dataframe,
    rank_reference_spectra_for_ce,
    renormalize_cleaned_rows,
    score_candidate_peaks,
)

st.set_page_config(
    page_title="岛津高分辨 MS/MS 建库工作台 v3.2",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_MOL_FOLDER = r"C:\LabSolutions\MSLibrary"


# ==============================================================================
# Workstation CSS (Pixel-locked control heights & crisp alignment)
# ==============================================================================
def inject_workstation_css(workstation_mode: bool = False) -> None:
    gap_css = "gap: 0.38rem !important;" if workstation_mode else "gap: 0.72rem !important;"
    pad_lr = "0.75rem" if workstation_mode else "2.0rem"
    max_w = "100%" if workstation_mode else "1180px"
    pad_top = "2.95rem" if workstation_mode else "3.30rem"
    ctrl_h = "32px" if workstation_mode else "38px"
    ctrl_fs = "12.5px" if workstation_mode else "13.5px"

    st.markdown(
        f"""
        <style>
        /* Unified clean scientific font stack */
        html, body, .stApp, [class*="css"] {{
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif !important;
        }}

        /* Hide unused sidebar & footer, keep Streamlit Cloud header intact without overlap */
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {{
            display: none !important;
        }}
        footer {{
            display: none !important;
        }}
        header[data-testid="stHeader"] {{
            background: rgba(248, 250, 252, 0.94) !important;
            border-bottom: 1px solid #E2E8F0 !important;
        }}

        /* Global canvas background & safe clearance below Cloud header */
        .stApp {{
            background-color: #F4F7FA !important;
        }}
        .block-container {{
            padding-top: {pad_top} !important;
            padding-bottom: 0.35rem !important;
            padding-left: {pad_lr} !important;
            padding-right: {pad_lr} !important;
            max-width: {max_w} !important;
            margin: 0 auto !important;
        }}

        /* Tight, even grid spacing */
        div[data-testid="stVerticalBlock"] {{
            {gap_css}
        }}
        div[data-testid="stHorizontalBlock"] {{
            gap: 0.48rem !important;
        }}

        /* Scientific card containers (strict border-box so fixed-height rows align to 0px!) */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            box-sizing: border-box !important;
            padding: {"0.42rem 0.56rem" if workstation_mode else "1.05rem 1.25rem"} !important;
            border-radius: 8px !important;
            background-color: #FFFFFF !important;
            border: 1px solid #D4DEE9 !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
        }}

        /* ------------------------------------------------------------------
           CRITICAL FIX: Neutralize Streamlit's default `margin-bottom: -1rem`
           on stMarkdownContainer which shifts inline markdown readouts DOWN ~8px
           and causes the element below (.ws-meta-bar -> table) to overlap/clip!
           ------------------------------------------------------------------ */
        div[data-testid="stMarkdown"],
        div[data-testid="stMarkdownContainer"] {{
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1.2 !important;
        }}
        div[data-testid="stMarkdownContainer"] > p {{
            margin: 0 !important;
        }}
        div[data-testid="stElementContainer"] {{
            margin: 0 !important;
        }}

        /* ------------------------------------------------------------------
           FIX: Prevent Streamlit tooltip & popover wrappers from collapsing width!
           (Buttons with help=... get wrapped in stTooltipHoverTarget which shrinks to fit-content)
           ------------------------------------------------------------------ */
        /* Safe full-width wrappers: NEVER override `display` on inner tooltip divs,
           otherwise Streamlit BaseButtonTooltip's hidden clone becomes visible! */
        div[data-testid="stButton"],
        div[data-testid="stDownloadButton"],
        div[data-testid="stLinkButton"],
        div[data-testid="stPopover"] {{
            width: 100% !important;
            margin: 0 !important;
            padding: 0 !important;
        }}
        div[data-testid="stButton"] [data-testid="stTooltipHoverTarget"],
        div[data-testid="stDownloadButton"] [data-testid="stTooltipHoverTarget"],
        div[data-testid="stLinkButton"] [data-testid="stTooltipHoverTarget"],
        div[data-testid="stPopover"] [data-testid="stTooltipHoverTarget"],
        div[data-testid="stButton"] > div:has([data-testid="stTooltipHoverTarget"]),
        div[data-testid="stDownloadButton"] > div:has([data-testid="stTooltipHoverTarget"]),
        div[data-testid="stLinkButton"] > div:has([data-testid="stTooltipHoverTarget"]),
        div[data-testid="stPopover"] > div:has(button) {{
            width: 100% !important;
            margin: 0 !important;
        }}

        /* PIXEL-LOCKED unified height, border, typography across ALL buttons, popovers, links */
        div[data-testid="stButton"] button,
        div[data-testid="stDownloadButton"] button,
        div[data-testid="stLinkButton"] a,
        div[data-testid="stPopover"] button {{
            height: {ctrl_h} !important;
            min-height: {ctrl_h} !important;
            max-height: {ctrl_h} !important;
            width: 100% !important;
            box-sizing: border-box !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 4px !important;
            padding: 0 10px !important;
            margin: 0 !important;
            font-size: {ctrl_fs} !important;
            font-weight: 500 !important;
            line-height: 1 !important;
            border-radius: 6px !important;
            border: 1px solid #CBD5E1 !important;
            background-color: #FFFFFF !important;
            color: #1E293B !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            text-decoration: none !important;
            transition: background-color 0.12s ease, border-color 0.12s ease !important;
        }}
        div[data-testid="stButton"] button:hover:not(:disabled),
        div[data-testid="stDownloadButton"] button:hover:not(:disabled),
        div[data-testid="stLinkButton"] a:hover,
        div[data-testid="stPopover"] button:hover:not(:disabled) {{
            background-color: #F1F5F9 !important;
            border-color: #94A3B8 !important;
            color: #0F172A !important;
        }}
        div[data-testid="stButton"] button:disabled,
        div[data-testid="stDownloadButton"] button:disabled {{
            background-color: #F8FAFC !important;
            border-color: #E2E8F0 !important;
            color: #94A3B8 !important;
        }}

        /* Enforce cohesive Shimadzu Navy primary button */
        div[data-testid="stButton"] button[kind="primary"],
        div[data-testid="stButton"] button[data-testid="stBaseButton-primary"],
        div[data-testid="stDownloadButton"] button[kind="primary"],
        div[data-testid="stDownloadButton"] button[data-testid="stBaseButton-primary"] {{
            background-color: #1F4E78 !important;
            border-color: #1F4E78 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stButton"] button[kind="primary"]:hover:not(:disabled),
        div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
        div[data-testid="stDownloadButton"] button[kind="primary"]:hover:not(:disabled),
        div[data-testid="stDownloadButton"] button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {{
            background-color: #163A59 !important;
            border-color: #163A59 !important;
            color: #FFFFFF !important;
        }}

        div[data-testid="stButton"] p,
        div[data-testid="stDownloadButton"] p,
        div[data-testid="stLinkButton"] p,
        div[data-testid="stPopover"] button p {{
            font-size: {ctrl_fs} !important;
            line-height: 1 !important;
            margin: 0 !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 4px !important;
        }}

        /* Crisp uniform Material Symbols vector icons */
        span[data-testid="stIconMaterial"] {{
            font-size: 15px !important;
            line-height: 1 !important;
            vertical-align: middle !important;
        }}

        /* ------------------------------------------------------------------
           UNIFY Segmented Control (Pills) to Shimadzu Navy (override default red!)
           ------------------------------------------------------------------ */
        div[data-testid="stButtonGroup"] {{
            margin: 0 !important;
            display: flex !important;
            align-items: center !important;
        }}
        div[data-testid="stButtonGroup"] button {{
            height: {ctrl_h} !important;
            min-height: {ctrl_h} !important;
            max-height: {ctrl_h} !important;
            padding: 0 10px !important;
            font-size: 12px !important;
            font-weight: 500 !important;
            line-height: 1 !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            white-space: nowrap !important;
            color: #334155 !important;
            border-color: #CBD5E1 !important;
            background-color: #FFFFFF !important;
        }}
        div[data-testid="stButtonGroup"] button:hover {{
            background-color: #F1F5F9 !important;
            color: #1F4E78 !important;
        }}
        div[data-testid="stButtonGroup"] button[aria-pressed="true"],
        div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
        div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"] {{
            background-color: #E8F1FA !important;
            border-color: #1F4E78 !important;
            color: #1F4E78 !important;
            font-weight: 600 !important;
            z-index: 1 !important;
        }}
        div[data-testid="stButtonGroup"] button p {{
            font-size: 12px !important;
            line-height: 1 !important;
            margin: 0 !important;
        }}

        /* ------------------------------------------------------------------
           UNIFY Selectbox & Checkbox accent to Shimadzu Navy (override default red!)
           ------------------------------------------------------------------ */
        div[data-baseweb="select"] > div {{
            min-height: {ctrl_h} !important;
            height: {ctrl_h} !important;
            box-sizing: border-box !important;
            font-size: 12px !important;
            border-radius: 6px !important;
            border-color: #CBD5E1 !important;
        }}
        div[data-testid="stCheckbox"] {{
            margin: 0 !important;
            padding: 0 !important;
            min-height: {ctrl_h} !important;
            display: flex !important;
            align-items: center !important;
        }}
        div[data-testid="stCheckbox"] label {{
            margin: 0 !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 4px !important;
        }}
        div[data-testid="stCheckbox"] label p {{
            font-size: 12px !important;
            color: #334155 !important;
            line-height: 1.1 !important;
            margin: 0 !important;
        }}
        /* Override Streamlit BaseWeb checked checkbox fill from red (#FF4B4B) to Shimadzu Navy
           Note: In BaseWeb DOM, visual box <span> precedes <input type="checkbox">, so :has(input:checked) is required! */
        div[data-testid="stCheckbox"] [data-baseweb="checkbox"] > span:first-of-type {{
            border-color: #94A3B8 !important;
            border-radius: 4px !important;
        }}
        div[data-testid="stCheckbox"]:has(input:checked) label > span:first-child,
        div[data-testid="stCheckbox"] [data-baseweb="checkbox"]:has(input:checked) > span:first-of-type,
        div[data-testid="stCheckbox"] [data-baseweb="checkbox"] input:checked + span,
        div[data-testid="stCheckbox"] [aria-checked="true"] {{
            background-color: #1F4E78 !important;
            border-color: #1F4E78 !important;
        }}

        /* Brand, Pills, Meta Bar, Panel Titles, Readouts */
        .ws-brand {{
            display: inline-flex;
            align-items: center;
            height: {ctrl_h};
            gap: 7px;
            font-weight: 700;
            font-size: 0.92rem;
            color: #1F4E78;
            letter-spacing: -0.01em;
            white-space: nowrap;
        }}
        .ws-pill {{
            display: inline-flex;
            align-items: center;
            padding: 2px 7px;
            border-radius: 10px;
            font-size: 11.5px;
            font-weight: 600;
            line-height: 1.2;
        }}
        .ws-pill-blue {{ background: #E0F2FE; color: #0369A1; }}
        .ws-pill-green {{ background: #DCFCE7; color: #15803D; }}
        .ws-pill-amber {{ background: #FEF3C7; color: #B45309; }}
        .ws-pill-red {{ background: #FEE2E2; color: #B91C1C; }}
        .ws-pill-slate {{ background: #F1F5F9; color: #475569; }}
        .ws-pill-purple {{ background: #F3E8FF; color: #6D28D9; }}

        .ws-meta-bar {{
            display: flex;
            flex-wrap: nowrap;
            align-items: center;
            gap: 5px;
            height: 30px;
            box-sizing: border-box;
            padding: 0 8px;
            margin: 1px 0 2px 0;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            font-size: 12px;
            color: #334155;
            white-space: nowrap;
            overflow: hidden;
        }}
        .ws-meta-name {{
            font-weight: 700;
            color: #0F172A;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            max-width: 125px;
            flex-shrink: 1;
        }}
        .ws-panel-title {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            height: {ctrl_h};
            font-weight: 700;
            font-size: 12.5px;
            color: #1F4E78;
            white-space: nowrap;
        }}
        .ws-scan-readout {{
            display: flex;
            align-items: center;
            justify-content: center;
            height: {ctrl_h};
            box-sizing: border-box;
            font-size: 12px;
            color: #334155;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 0 10px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .ws-info-chip {{
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 8px 12px;
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 6px;
            font-size: 0.82rem;
            color: #1E40AF;
            margin: 4px 0 6px 0;
        }}
        .ws-hero {{
            background: linear-gradient(135deg, #1F4E78 0%, #2B6CB0 100%);
            color: #FFFFFF;
            border-radius: 10px;
            padding: 18px 24px;
            margin-bottom: 2px;
            box-shadow: 0 2px 6px rgba(31, 78, 120, 0.14);
        }}
        .ws-hero-title {{
            font-size: 1.20rem;
            font-weight: 700;
            margin-bottom: 5px;
        }}
        .ws-hero-sub {{
            font-size: 0.85rem;
            color: #E2E8F0;
            line-height: 1.45;
        }}
        .ws-step-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 10px;
            margin-top: 4px;
        }}
        .ws-step-card {{
            background: #FFFFFF;
            border: 1px solid #DCE3EC;
            border-radius: 8px;
            padding: 12px 14px;
        }}
        .ws-step-num {{
            font-size: 0.74rem;
            font-weight: 700;
            color: #1F4E78;
            background: #E0F2FE;
            display: inline-block;
            padding: 1px 7px;
            border-radius: 10px;
            margin-bottom: 6px;
        }}
        .ws-step-t {{
            font-size: 0.86rem;
            font-weight: 700;
            color: #1E293B;
            margin-bottom: 4px;
        }}
        .ws-step-d {{
            font-size: 0.77rem;
            color: #64748B;
            line-height: 1.4;
        }}
        /* v3.2 Stepper indicator & collapsible 28px guidance banner */
        .ws-step-chip {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            height: {ctrl_h};
            width: 100%;
            box-sizing: border-box;
            padding: 0 8px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .ws-step-active {{
            background: #E8F1FA;
            color: #1F4E78;
            border: 1px solid #93C5FD;
        }}
        .ws-step-done {{
            background: #ECFDF5;
            color: #15803D;
            border: 1px solid #86EFAC;
        }}
        .ws-step-idle {{
            background: #F8FAFC;
            color: #64748B;
            border: 1px dashed #CBD5E1;
        }}
        .ws-vdiv {{
            display: flex;
            align-items: center;
            justify-content: center;
            height: {ctrl_h};
            color: #CBD5E1;
            font-size: 14px;
            font-weight: 300;
            user-select: none;
        }}
        .ws-guide-bar {{
            display: flex;
            align-items: center;
            gap: 8px;
            height: 32px;
            box-sizing: border-box;
            padding: 0 12px;
            border-radius: 6px;
            font-size: 12px;
            line-height: 1.2;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .ws-guide-info {{
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            color: #1E40AF;
        }}
        .ws-guide-warn {{
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            color: #92400E;
        }}
        .ws-guide-done {{
            background: #F0FDF4;
            border: 1px solid #BBF7D0;
            color: #166534;
        }}
        .ws-status-badge-right {{
            display: flex;
            align-items: center;
            justify-content: flex-end;
            height: {ctrl_h};
            white-space: nowrap;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# Safe Callback-Driven Segmented Control (zero st.rerun(), zero default/key clash)
# ==============================================================================
def _segmented_cb(
    label: str,
    options: List[Any],
    current_val: Any,
    format_func: Callable[[Any], str],
    key: str,
    on_change: Callable,
    args: tuple = (),
) -> None:
    """
    Render segmented_control (or radio fallback) backed strictly by session_state[key]
    and an on_change callback so it NEVER triggers a secondary st.rerun().
    """
    if key not in st.session_state or st.session_state[key] not in options:
        st.session_state[key] = current_val if current_val in options else options[0]

    if hasattr(st, "segmented_control"):
        st.segmented_control(
            label,
            options=options,
            format_func=format_func,
            selection_mode="single",
            label_visibility="collapsed",
            key=key,
            on_change=on_change,
            args=args,
        )
    else:
        st.radio(
            label,
            options=options,
            format_func=format_func,
            horizontal=True,
            label_visibility="collapsed",
            key=key,
            on_change=on_change,
            args=args,
        )


# ==============================================================================
# Cached loaders & API helpers (failure-safe caching)
# ==============================================================================
@st.cache_data(show_spinner=False)
def cached_parse_mzml(file_bytes: bytes, filename: str) -> MzMLFileData:
    return parse_mzml_bytes(file_bytes, filename)


@st.cache_data(show_spinner=False)
def cached_parse_msp(msp_bytes: bytes) -> List[ReferenceSpectrum]:
    return parse_msp_bytes(msp_bytes)


@st.cache_data(show_spinner=False)
def cached_bundled_msp(data_dir: str) -> Tuple[List[ReferenceSpectrum], List[str]]:
    return load_bundled_msp_folder(data_dir)


@st.cache_data(show_spinner=False)
def cached_blank_template_xlsx() -> bytes:
    return build_blank_master_template_xlsx()


def cached_pubchem(en_name: str, expected_mass: Optional[float], force_refresh: bool = False):
    cache = st.session_state.setdefault("pubchem_ok_cache", {})
    key = (str(en_name or "").strip().lower(), round(expected_mass, 3) if expected_mass is not None else None)
    if not force_refresh and key in cache:
        return cache[key]
    pc = fetch_pubchem_metadata(en_name, expected_exact_mass=expected_mass)
    if pc.cid is not None and not pc.transient_error:
        cache[key] = pc
    return pc


def cached_cn_resolve(
    raw_name: str,
    cn_name: str,
    method_precursor_mz: Optional[float],
    polarity: str,
    force_refresh: bool = False,
) -> ChineseResolutionResult:
    """Resolve Chinese compound name -> verified English name + PubChemInfo; cache verified hits only."""
    cache = st.session_state.setdefault("cn_resolve_ok_cache", {})
    key = (
        str(raw_name or "").strip().lower(),
        str(cn_name or "").strip().lower(),
        round(method_precursor_mz, 4) if method_precursor_mz is not None else None,
        polarity,
    )
    if not force_refresh and key in cache:
        return cache[key]
    res = resolve_chinese_compound_name(
        raw_name=raw_name,
        cn_name=cn_name,
        method_precursor_mz=method_precursor_mz,
        polarity=polarity,
        mass_tol_da=0.015,
    )
    if res.matched and res.pubchem is not None and not res.pubchem.transient_error:
        cache[key] = res
    return res


def cached_public_ms2(
    inchikey: str,
    en_name: str,
    polarity: str,
    use_massbank: bool,
    use_mona: bool,
    skip_mona_if_massbank_hit: bool = True,
    force_refresh: bool = False,
) -> Tuple[List[ReferenceSpectrum], List[str]]:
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


# ==============================================================================
# Session State Initialization
# ==============================================================================
def init_state() -> None:
    defaults: Dict[str, Any] = {
        "master_df": None,
        "mzml_files": {},
        "method_df": None,
        "method_filename": "",
        "local_msp": [],
        "targets": [],
        "ce_traces_by_target": {},
        "candidates_by_target": {},
        "scored_peaks_by_target": {},
        "ref_spectra_by_target": {},
        "curations": {},
        "active_target_idx": 0,
        "data_ready": False,
        "queue_filter": "all",
        "queue_table_ver": 0,
        "editor_ver": 0,
        "last_status_toast": "",
        "show_guide_banner": True,
        "master_filename": "",
        "db_batch_summary": "",
        "db_batch_warn": "",
        "db_batch_diag": "",
        # Caches
        "mol_cache": {},
        "mol_fetch_summary": "",
        "master_mol_zip_bytes": None,
        "master_mol_msg": "",
        "inc_mol_zip_bytes": None,
        "inc_mol_msg": "",
        "pubchem_ok_cache": {},
        "cn_resolve_ok_cache": {},
        "ms2_ok_cache": {},
        "cleaned_rows_cache": {},
        # Cleaning & Search Config
        "cfg_main_rel_pct": 5.0,
        "cfg_rescue_rel_pct": 0.5,
        "cfg_min_peaks_floor": 4,
        "cfg_min_abs_int": 100,
        "cfg_ppm_tol": 10.0,
        "cfg_min_da_tol": 0.005,
        "cfg_mrm_tol": 0.15,
        "cfg_prec_margin": 0.05,
        "cfg_protect_prec": True,
        "cfg_auto_drop_unassigned": True,
        "cfg_replace_theo": False,
        "opt_use_massbank": True,
        "opt_use_mona": True,
        "opt_skip_mona_on_mb": True,
        "opt_auto_pubchem": True,
        "opt_auto_cn_to_en": True,
        # Export Metadata Presets
        "exp_name_style": "en_cn_ce",
        "exp_ionization": "",
        "exp_cid_gas_flow": "17.0000",
        "exp_cid_gas_type": "",
        "exp_column_name": "",
        "exp_analyst": "System Administrator",
        "exp_analysis_dt": datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S"),
        "exp_provider": "",
        "exp_default_type": "各种天然物质",
        "exp_append_subcat": False,
        "exp_include_smiles": True,
        "exp_trailing_comma": True,
        "mol_folder_path": DEFAULT_MOL_FOLDER,
        "mol_name_style": "en_only",
        "exp_enable_mol": True,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # v3.2 Clean Self-Service Mode: Users upload their own local Master Table per session (isolated in RAM).
    if "bundled_msp_loaded" not in st.session_state:
        b_sps, b_names = cached_bundled_msp(DATA_DIR)
        st.session_state["bundled_msp"] = b_sps
        st.session_state["bundled_msp_names"] = b_names
        if b_sps and not st.session_state["local_msp"]:
            st.session_state["local_msp"] = list(b_sps)
        st.session_state["bundled_msp_loaded"] = True


def get_cleaning_config() -> CleaningConfig:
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


# ==============================================================================
# Core Pipeline Functions
# ==============================================================================
def get_active_scan_for_target_ce(
    t_idx: int,
    ce: float,
) -> Tuple[Optional[ScanRecord], List[ScanRecord]]:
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
    target: TargetEvent = st.session_state["targets"][t_idx]
    scan, _ = get_active_scan_for_target_ce(t_idx, ce)
    if scan is None:
        return [], "该 CE 在此保留时间处无有效二级谱图", None

    refs: List[ReferenceSpectrum] = st.session_state["ref_spectra_by_target"].get(t_idx, [])
    use_cfg = CleaningConfig(**cfg.__dict__)
    if override_replace_theo is not None:
        use_cfg.replace_with_theoretical_mz = override_replace_theo

    # Fast in-session cache for the heavy subformula enumeration step
    cache = st.session_state.setdefault("cleaned_rows_cache", {})
    base_key = (
        t_idx,
        ce,
        scan.scan_num,
        target.formula,
        target.adduct,
        len(refs),
        use_cfg.ppm_tol,
        use_cfg.min_da_tol,
        use_cfg.min_abs_intensity,
        use_cfg.main_rel_threshold_pct,
        use_cfg.rescue_min_rel_pct,
        use_cfg.min_peaks_floor,
        use_cfg.protect_precursor,
        use_cfg.auto_drop_unassigned_high,
        use_cfg.replace_with_theoretical_mz,
    )
    if base_key in cache:
        base_rows, qc_msg = cache[base_key]
        rows = [CleanedPeakRow(**r.__dict__) for r in base_rows]
    else:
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
        if len(cache) > 400:
            cache.clear()
        cache[base_key] = ([CleanedPeakRow(**r.__dict__) for r in rows], qc_msg)

    cur = st.session_state["curations"].get(t_idx, {})
    manual_map: Dict[float, bool] = cur.get("manual_keep_map", {}).get((ce, scan.scan_num), {})
    if manual_map:
        for r in rows:
            k = round(r.measured_mz, 5)
            if k in manual_map and r.keep != manual_map[k]:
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

    for idx, t in enumerate(targets):
        ce_traces: Dict[float, PrecursorTrace] = {}
        for mf in sorted(mzml_map.values(), key=lambda x: x.dominant_ce):
            tr = find_matching_trace(mf, t.method_precursor_mz, t.polarity, tol_da=mz_tol_da)
            if tr is not None:
                ce_val = round(tr.ce if tr.ce > 0 else mf.dominant_ce, 2)
                if ce_val not in ce_traces or float(np.max(tr.tic_array)) > float(np.max(ce_traces[ce_val].tic_array)):
                    ce_traces[ce_val] = tr

        ce_traces_by_target[idx] = ce_traces
        cands = detect_multice_candidate_peaks(ce_traces, rt_start=t.rt_start, rt_end=t.rt_end, max_candidates=5)
        candidates_by_target[idx] = cands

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

        curations[idx] = {
            "selected_peak_id": scored[0]["peak_id"] if scored else None,
            "scan_overrides": {},
            "manual_keep_map": {},
            "ref_idx_override": {},
            "status": "pending",
        }

    isomer_groups: Dict[str, List[int]] = {}
    for idx, t in enumerate(targets):
        if t.is_isomer_group and t.isomer_group_id:
            isomer_groups.setdefault(t.isomer_group_id, []).append(idx)
    for _, idxs in isomer_groups.items():
        used_pids = set()
        idxs_sorted = sorted(idxs, key=lambda i: targets[i].ref_rt if targets[i].ref_rt is not None else 999.0)
        for i in idxs_sorted:
            for item in scored_peaks_by_target[i]:
                if item["peak_id"] not in used_pids:
                    curations[i]["selected_peak_id"] = item["peak_id"]
                    used_pids.add(item["peak_id"])
                    break

    st.session_state["targets"] = targets
    st.session_state["ce_traces_by_target"] = ce_traces_by_target
    st.session_state["candidates_by_target"] = candidates_by_target
    st.session_state["scored_peaks_by_target"] = scored_peaks_by_target
    st.session_state["ref_spectra_by_target"] = ref_spectra_by_target
    st.session_state["curations"] = curations
    st.session_state["active_target_idx"] = 0
    st.session_state["queue_filter"] = "all"
    st.session_state["q1_filter_seg"] = "all"
    st.session_state["queue_table_ver"] += 1
    st.session_state["editor_ver"] += 1
    st.session_state["cleaned_rows_cache"] = {}
    st.session_state["data_ready"] = True


def _apply_pubchem_and_recheck_mass(
    t: TargetEvent,
    pc: PubChemInfo,
    en_name_override: str = "",
    source_note: str = "",
    master_df: Optional[pd.DataFrame] = None,
) -> bool:
    """
    Apply PubChem metadata to TargetEvent and recalculate exact mass / adduct / mass_check_ok
    so newly resolved compounds automatically clear the red '质量偏' warning once verified!
    """
    if en_name_override and not t.en_name:
        t.en_name = en_name_override
    elif pc.title and not t.en_name:
        t.en_name = pc.title

    if pc.cas and not t.cas:
        t.cas = pc.cas
    if pc.smiles and not t.smiles:
        t.smiles = pc.smiles
    if pc.inchi and not t.inchi:
        t.inchi = pc.inchi
    if pc.inchikey and not t.inchikey:
        t.inchikey = pc.inchikey

    if pc.formula and not t.formula:
        t.formula = pc.formula
        t.exact_mass = calc_exact_mass(pc.formula)

    # Recalculate adduct & mass_check_ok whenever formula is known and previously unverified
    if t.formula and (t.theoretical_precursor_mz is None or not t.mass_check_ok):
        em = calc_exact_mass(t.formula)
        if em is not None:
            t.exact_mass = em
        add_inf, theo_mz = infer_adduct(t.formula, t.method_precursor_mz, t.polarity, tol_da=0.015)
        if theo_mz is not None:
            err_mda = (t.method_precursor_mz - theo_mz) * 1000.0
            if abs(err_mda) <= 15.0:
                t.adduct = add_inf
                t.theoretical_precursor_mz = theo_mz
                t.mass_error_mda = err_mda
                t.mass_check_ok = abs(err_mda) <= 10.0
                if source_note:
                    t.notes = f"{source_note} ({err_mda:+.1f} mDa)"
                elif "待联网匹配" in (t.notes or "") or "未在标准品总表命中" in (t.notes or ""):
                    t.notes = f"PubChem质量校验通过 ({err_mda:+.1f} mDa)"
            elif em is not None and abs(t.method_precursor_mz - em) <= 0.015:
                # Permanent cation/anion [M]+ / [M]-
                err_perm = (t.method_precursor_mz - em) * 1000.0
                t.adduct = "[M]+" if t.polarity == "+" else "[M]-"
                t.theoretical_precursor_mz = em
                t.mass_error_mda = err_perm
                t.mass_check_ok = abs(err_perm) <= 10.0
                if source_note:
                    t.notes = f"{source_note} ({err_perm:+.1f} mDa)"
            else:
                t.theoretical_precursor_mz = theo_mz
                t.mass_error_mda = err_mda
                t.mass_check_ok = False

    if master_df is not None and t.compound_id:
        mask = master_df["化合物ID"] == t.compound_id
        if mask.any():
            if t.en_name and str(master_df.loc[mask, "英文名"].iloc[0]).strip() == "":
                master_df.loc[mask, "英文名"] = t.en_name
            if t.formula and str(master_df.loc[mask, "分子式"].iloc[0]).strip() == "":
                master_df.loc[mask, "分子式"] = t.formula
            if t.cas:
                master_df.loc[mask, "CAS号"] = t.cas
            if t.smiles:
                master_df.loc[mask, "SMILES"] = t.smiles
            if t.inchi:
                master_df.loc[mask, "InChI"] = t.inchi
            if t.inchikey:
                master_df.loc[mask, "InChIKey"] = t.inchikey
    return True


def execute_batch_online_enrichment() -> Tuple[str, str, str]:
    targets: List[TargetEvent] = st.session_state["targets"]
    local_msp = st.session_state.get("local_msp", [])
    master_df = st.session_state.get("master_df")
    use_mb = bool(st.session_state.get("opt_use_massbank", True))
    use_mona = bool(st.session_state.get("opt_use_mona", True))
    skip_mona = bool(st.session_state.get("opt_skip_mona_on_mb", True))
    auto_pc = bool(st.session_state.get("opt_auto_pubchem", True))
    auto_cn = bool(st.session_state.get("opt_auto_cn_to_en", True))

    prog = st.progress(0.0, text="阶段 1/2：正在执行中文→英文自动匹配与 PubChem 元数据补全...")
    n_tot = max(len(targets), 1)
    hit_cn_en = 0
    hit_pubchem = 0
    fail_pubchem_names: List[str] = []
    hit_ms2 = 0
    hit_mb = 0
    hit_mona = 0
    hit_local = 0
    all_diag: List[str] = []

    for idx, t in enumerate(targets):
        prog.progress((idx + 0.5) / (n_tot * 2), text=f"[1/2 | {idx+1}/{n_tot}] 匹配与补全 {t.cn_name or t.raw_method_name}...")

        # Step 1A: Automatic Chinese -> English chemical resolution with Q-TOF exact-mass hard lock
        if auto_cn and not t.en_name and contains_chinese(t.cn_name or t.raw_method_name):
            cn_res = cached_cn_resolve(t.raw_method_name, t.cn_name, t.method_precursor_mz, t.polarity)
            if cn_res.matched and cn_res.pubchem is not None:
                hit_cn_en += 1
                hit_pubchem += 1
                _apply_pubchem_and_recheck_mass(
                    t,
                    cn_res.pubchem,
                    en_name_override=cn_res.en_name,
                    source_note=f"中文自动匹配({cn_res.source})",
                    master_df=master_df,
                )
                if not t.cas:
                    fail_pubchem_names.append(f"{t.cn_name or t.en_name}(无CAS)")
                continue
            else:
                t.notes = cn_res.status_msg
                fail_pubchem_names.append(f"{t.cn_name or t.raw_method_name}(中文未匹配)")
                continue

        # Step 1B: Standard PubChem lookup by English name (or CAS if provided)
        query_name = t.en_name or t.cas
        if auto_pc and query_name and (not t.cas or not t.inchikey or not t.smiles or not t.formula):
            pc = cached_pubchem(query_name, t.exact_mass)
            if pc.cid is not None:
                if pc.mass_verified or t.exact_mass is None:
                    # Extra exact-mass guard if exact_mass was unknown (e.g. English method name without master table)
                    if t.exact_mass is None and pc.formula:
                        _, theo_try = infer_adduct(pc.formula, t.method_precursor_mz, t.polarity, tol_da=0.015)
                        em_try = calc_exact_mass(pc.formula)
                        mass_ok_try = (
                            (theo_try is not None and abs(t.method_precursor_mz - theo_try) <= 0.015)
                            or (em_try is not None and abs(t.method_precursor_mz - em_try) <= 0.015)
                        )
                        if not mass_ok_try:
                            t.notes = f"PubChem({query_name})质量偏差过大，已拦截"
                            fail_pubchem_names.append(f"{t.cn_name or query_name}(质量未过)")
                            continue
                    hit_pubchem += 1
                    _apply_pubchem_and_recheck_mass(t, pc, master_df=master_df)
                    if not t.cas:
                        fail_pubchem_names.append(f"{t.cn_name or t.en_name}(无CAS)")
                else:
                    t.notes = (t.notes + " | " if t.notes else "") + pc.status_msg
                    fail_pubchem_names.append(f"{t.cn_name or t.en_name}(质量未过)")
            else:
                fail_pubchem_names.append(f"{t.cn_name or t.en_name}({pc.status_msg})")
                all_diag.append(f"PubChem: {pc.status_msg}")

    ms2_cache = st.session_state.setdefault("ms2_ok_cache", {})

    def _fetch_one_ms2(idx_t: int):
        t_obj = targets[idx_t]
        if not t_obj.inchikey and not t_obj.en_name:
            return idx_t, [], [], None
        cache_k = (
            str(t_obj.inchikey or "").strip().upper(),
            str(t_obj.en_name or "").strip().lower(),
            t_obj.polarity,
            use_mb,
            use_mona,
            skip_mona,
        )
        if cache_k in ms2_cache:
            return idx_t, ms2_cache[cache_k], [], cache_k
        d_msgs: List[str] = []
        sps = fetch_reference_spectra_combined(
            inchikey=t_obj.inchikey,
            en_name=t_obj.en_name,
            polarity=t_obj.polarity,
            local_msp=None,
            use_massbank=use_mb,
            use_mona=use_mona,
            skip_mona_if_massbank_hit=skip_mona,
            diagnostics=d_msgs,
        )
        return idx_t, sps, d_msgs, cache_k

    online_results_map: Dict[int, List[ReferenceSpectrum]] = {}
    done_ms2 = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_fetch_one_ms2, i) for i in range(len(targets))]
        for fut in as_completed(futs):
            idx_r, sps_r, d_r, ck_r = fut.result()
            if sps_r and ck_r is not None:
                ms2_cache[ck_r] = sps_r
            online_results_map[idx_r] = sps_r
            if d_r:
                all_diag.extend(d_r)
            done_ms2 += 1
            prog.progress(0.5 + 0.5 * (done_ms2 / n_tot), text=f"[2/2 | {done_ms2}/{n_tot}] 并发拉取公库 MS/MS 标准谱...")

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

    isomer_groups: Dict[str, List[int]] = {}
    for idx, t in enumerate(targets):
        if t.is_isomer_group and t.isomer_group_id:
            isomer_groups.setdefault(t.isomer_group_id, []).append(idx)
    for _, idxs in isomer_groups.items():
        used_pids = set()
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
    st.session_state["cleaned_rows_cache"] = {}
    st.session_state["editor_ver"] += 1
    cn_part = f"中文自动匹配 {hit_cn_en} 条，" if hit_cn_en > 0 else ""
    summary = (
        f"联网完成：{cn_part}PubChem 补全 {hit_pubchem} 条，公库 MS/MS 命中 {hit_ms2}/{len(targets)} 条"
        f"（MassBank {hit_mb} / MoNA {hit_mona} / 本地MSP {hit_local}）"
    )
    warn = (
        f"未完整补全（{len(fail_pubchem_names)}条，可在「① 导入」补填英文名或重试）：" + "、".join(fail_pubchem_names[:8])
        if fail_pubchem_names
        else ""
    )
    diag_str = " ; ".join(sorted(set(all_diag))[:5]) if all_diag else ""
    st.session_state["db_batch_summary"] = summary
    st.session_state["db_batch_warn"] = warn
    st.session_state["db_batch_diag"] = diag_str
    return summary, warn, diag_str


def run_auto_confirm_high_confidence() -> int:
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
            if len(scored) < 2 or (scored[0]["best_cosine"] - scored[1]["best_cosine"]) >= 0.25:
                cur["status"] = "confirmed"
                cnt += 1
    st.session_state["queue_table_ver"] += 1
    return cnt


def jump_to_next_pending(current_idx: int) -> None:
    targets = st.session_state["targets"]
    if not targets:
        return
    pending_next = [i for i in range(current_idx + 1, len(targets)) if st.session_state["curations"][i]["status"] == "pending"]
    if not pending_next:
        pending_next = [i for i in range(0, current_idx) if st.session_state["curations"][i]["status"] == "pending"]
    if pending_next:
        st.session_state["active_target_idx"] = pending_next[0]
    else:
        st.session_state["active_target_idx"] = (current_idx + 1) % len(targets)
    st.session_state["queue_table_ver"] += 1


def get_filtered_indices() -> List[int]:
    targets: List[TargetEvent] = st.session_state["targets"]
    mode = st.session_state.get("queue_filter", "all")
    out: List[int] = []
    for i, t in enumerate(targets):
        st_flag = st.session_state["curations"][i]["status"]
        n_cands = len(st.session_state["candidates_by_target"].get(i, []))
        if mode == "all":
            out.append(i)
        elif mode == "pending" and st_flag == "pending":
            out.append(i)
        elif mode == "multi" and (n_cands > 1 or t.is_isomer_group):
            out.append(i)
        elif mode == "confirmed" and st_flag == "confirmed":
            out.append(i)
    return out


# ==============================================================================
# Pure Callbacks for Workstation Controls (ZERO st.rerun() needed!)
# ==============================================================================
def _cb_nav_step(delta: int) -> None:
    filtered = get_filtered_indices()
    if len(filtered) <= 1:
        return
    cur_idx = st.session_state["active_target_idx"]
    pos = filtered.index(cur_idx) if cur_idx in filtered else 0
    st.session_state["active_target_idx"] = filtered[(pos + delta) % len(filtered)]
    st.session_state["queue_table_ver"] += 1


def _cb_confirm_and_next() -> None:
    cur_idx = st.session_state["active_target_idx"]
    if cur_idx in st.session_state["curations"]:
        st.session_state["curations"][cur_idx]["status"] = "confirmed"
    jump_to_next_pending(cur_idx)


def _cb_skip_and_next() -> None:
    cur_idx = st.session_state["active_target_idx"]
    if cur_idx in st.session_state["curations"]:
        st.session_state["curations"][cur_idx]["status"] = "skipped"
    jump_to_next_pending(cur_idx)


def _cb_reset_current() -> None:
    cur_idx = st.session_state["active_target_idx"]
    if cur_idx in st.session_state["curations"]:
        cur = st.session_state["curations"][cur_idx]
        cur["status"] = "pending"
        cur["manual_keep_map"] = {}
        cur["scan_overrides"] = {}
    st.session_state["queue_table_ver"] += 1
    st.session_state["editor_ver"] += 1


def _cb_filter_change() -> None:
    val = st.session_state.get("q1_filter_seg")
    if val in ("all", "pending", "multi", "confirmed"):
        st.session_state["queue_filter"] = val
        st.session_state["queue_table_ver"] += 1
    else:
        st.session_state["q1_filter_seg"] = st.session_state["queue_filter"]


def count_auto_confirmable() -> int:
    cnt = 0
    for idx, t in enumerate(st.session_state["targets"]):
        cands = st.session_state["candidates_by_target"].get(idx, [])
        scored = st.session_state["scored_peaks_by_target"].get(idx, [])
        cur = st.session_state["curations"][idx]
        if cur["status"] != "pending":
            continue
        if len(cands) == 1 and not t.is_isomer_group and t.mass_check_ok and cands[0].max_bpi >= 800:
            cnt += 1
        elif len(cands) > 1 and not t.is_isomer_group and scored and scored[0]["best_cosine"] >= 0.85:
            if len(scored) < 2 or (scored[0]["best_cosine"] - scored[1]["best_cosine"]) >= 0.25:
                cnt += 1
    return cnt


def _cb_hide_guide() -> None:
    st.session_state["show_guide_banner"] = False


def _cb_auto_confirm() -> None:
    n_ac = run_auto_confirm_high_confidence()
    st.session_state["last_status_toast"] = f"已自动确认 {n_ac} 条高置信度单峰条目"


def _cb_queue_select(df_key: str, filtered_snapshot: List[int]) -> None:
    state = st.session_state.get(df_key)
    rows = state.get("selection", {}).get("rows", []) if isinstance(state, dict) else []
    if rows:
        row_pos = int(rows[0])
        if 0 <= row_pos < len(filtered_snapshot):
            st.session_state["active_target_idx"] = filtered_snapshot[row_pos]


def _cb_peak_change(t_idx: int, seg_key: str) -> None:
    val = st.session_state.get(seg_key)
    if val is not None and t_idx in st.session_state["curations"]:
        st.session_state["curations"][t_idx]["selected_peak_id"] = val
        st.session_state["curations"][t_idx]["scan_overrides"] = {}
        st.session_state["editor_ver"] += 1
    elif t_idx in st.session_state["curations"]:
        # Re-lock if user clicked the already-active pill
        st.session_state[seg_key] = st.session_state["curations"][t_idx]["selected_peak_id"]


def _cb_ce_change(t_idx: int, seg_key: str, ce_key: str) -> None:
    val = st.session_state.get(seg_key)
    if val is not None:
        st.session_state[ce_key] = val
        st.session_state["editor_ver"] += 1
    else:
        st.session_state[seg_key] = st.session_state.get(ce_key)


def _cb_step_scan(t_idx: int, ce: float, target_scan_num: Optional[int]) -> None:
    if t_idx not in st.session_state["curations"]:
        return
    if target_scan_num is None:
        st.session_state["curations"][t_idx]["scan_overrides"].pop(ce, None)
    else:
        st.session_state["curations"][t_idx]["scan_overrides"][ce] = target_scan_num
    st.session_state["editor_ver"] += 1


def _cb_theo_toggle(cb_key: str, state_key: str) -> None:
    st.session_state[state_key] = bool(st.session_state.get(cb_key, False))
    st.session_state["editor_ver"] += 1


def _cb_peaks_edited(ed_key: str, t_idx: int, ce: float, scan_num: int, measured_mzs: List[float]) -> None:
    ed_state = st.session_state.get(ed_key)
    if not isinstance(ed_state, dict):
        return
    edited_rows = ed_state.get("edited_rows", {})
    if not edited_rows:
        return
    cur = st.session_state["curations"].get(t_idx)
    if cur is None:
        return
    manual_map = cur.setdefault("manual_keep_map", {}).setdefault((ce, scan_num), {})
    for row_idx_raw, changes in edited_rows.items():
        if "入库" in changes:
            r_i = int(row_idx_raw)
            if 0 <= r_i < len(measured_mzs):
                manual_map[round(float(measured_mzs[r_i]), 5)] = bool(changes["入库"])
    # Bump editor_ver so next render receives freshly renormalized df_peaks with clean edit state
    st.session_state["editor_ver"] += 1


def _cb_refresh_single_db(t_idx: int) -> None:
    targets: List[TargetEvent] = st.session_state["targets"]
    if not (0 <= t_idx < len(targets)):
        return
    t = targets[t_idx]
    cands = st.session_state["candidates_by_target"].get(t_idx, [])
    mdf = st.session_state.get("master_df")
    if not t.en_name and bool(st.session_state.get("opt_auto_cn_to_en", True)) and contains_chinese(t.cn_name or t.raw_method_name):
        cn_res = cached_cn_resolve(t.raw_method_name, t.cn_name, t.method_precursor_mz, t.polarity, force_refresh=True)
        if cn_res.matched and cn_res.pubchem is not None:
            _apply_pubchem_and_recheck_mass(
                t, cn_res.pubchem, en_name_override=cn_res.en_name, source_note=f"中文自动匹配({cn_res.source})", master_df=mdf
            )
    elif t.en_name or t.cas:
        pc = cached_pubchem(t.en_name or t.cas, t.exact_mass, force_refresh=True)
        if pc.cid and (pc.mass_verified or t.exact_mass is None):
            _apply_pubchem_and_recheck_mass(t, pc, master_df=mdf)
    online_refs, _ = cached_public_ms2(
        t.inchikey,
        t.en_name,
        t.polarity,
        bool(st.session_state["opt_use_massbank"]),
        bool(st.session_state["opt_use_mona"]),
        skip_mona_if_massbank_hit=bool(st.session_state["opt_skip_mona_on_mb"]),
        force_refresh=True,
    )
    local_msp = st.session_state.get("local_msp", [])
    local_refs = (
        fetch_reference_spectra_combined(t.inchikey, t.en_name, t.polarity, local_msp, t.method_precursor_mz, False, False)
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
    st.session_state["cleaned_rows_cache"] = {}
    st.session_state["editor_ver"] += 1
    st.session_state["last_status_toast"] = f"已刷新 {t.cn_name or t.raw_method_name}：命中 {len(local_refs) + len(online_refs)} 张公库谱"


# ==============================================================================
# Shared Import / Onboarding Form
# ==============================================================================
def render_import_panel(in_dialog: bool = False) -> None:
    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        st.markdown("**① 上传采集数据与方法表（必填）**")
        mzml_uploads = st.file_uploader(
            "上传同一混标的多 CE `.mzML` / `.mzML.gz` 文件（支持一次多选）",
            type=["mzml", "gz"],
            accept_multiple_files=True,
            key="dlg_mzml_up" if in_dialog else "wel_mzml_up",
            help="建议本地 gzip 压缩为 .mzML.gz 后上传，体积缩小约 85%。",
        )
        method_upload = st.file_uploader(
            "上传对应 LabSolutions 方法参数表（`.xlsx` / `.csv`）",
            type=["xlsx", "xls", "csv"],
            key="dlg_method_up" if in_dialog else "wel_method_up",
            help="同一混标多个 CE 文件只需传一份方法表，程序自动以 mzML 内部真实 CE 为准。",
        )

    with c2:
        st.markdown("**② 本地标准品总表与参考谱（可选）**")
        master_upload = st.file_uploader(
            "上传您的本地标准品总表（`.xlsx` / `.csv`，兼容中英文表头与 GBK/UTF-8；留空自动中文→英文匹配）",
            type=["xlsx", "xls", "csv"],
            key="dlg_master_up" if in_dialog else "wel_master_up",
            help="您上传的总表仅存在当前浏览器临时会话内存中，关闭页面即自动销毁，不会保存在服务器或与他人共享。",
        )
        if master_upload is not None:
            try:
                st.session_state["master_df"] = load_master_table(master_upload)
                st.session_state["master_filename"] = master_upload.name
                st.markdown(
                    f"<div class='ws-info-chip' style='background:#ECFDF5;border-color:#A7F3D0;color:#065F46;'>✅ <span>已载入本地总表（{master_upload.name}）：<b>{len(st.session_state['master_df'])}</b> 条（仅当前会话有效）</span></div>",
                    unsafe_allow_html=True,
                )
            except Exception as e:
                st.error(f"总表解析失败：{e}")
        elif st.session_state.get("master_df") is not None:
            mfn = st.session_state.get("master_filename") or "当前会话总表"
            st.markdown(
                f"<div class='ws-info-chip' style='background:#ECFDF5;border-color:#A7F3D0;color:#065F46;'>✅ <span>已载入本地总表（{mfn}）：<b>{len(st.session_state['master_df'])}</b> 条（仅当前会话有效）</span></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='ws-info-chip' style='background:#F8FAFC;border-color:#E2E8F0;color:#475569;'>🌐 <span>未上传总表：解析时将自动按中文名匹配英文名并通过 Q-TOF 精确质量核验</span></div>",
                unsafe_allow_html=True,
            )
            st.download_button(
                ":material/description: 下载标准总表空白模板 (.xlsx，含 2 条示例)",
                data=cached_blank_template_xlsx(),
                file_name="标准品总表模板_MasterTemplate.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="dlg_dl_tpl" if in_dialog else "wel_dl_tpl",
            )

        msp_uploads = st.file_uploader(
            "（可选）上传本地 `.msp` 参考谱库（如 HMDB.msp / MassBank.msp）",
            type=["msp"],
            accept_multiple_files=True,
            key="dlg_msp_up" if in_dialog else "wel_msp_up",
        )
        if msp_uploads:
            merged_sp = list(st.session_state.get("bundled_msp", []))
            for mf_up in msp_uploads:
                merged_sp.extend(cached_parse_msp(mf_up.getvalue()))
            st.session_state["local_msp"] = merged_sp
            st.success(f"已加载本地/内置 MSP：共 {len(merged_sp)} 张参考谱")
        elif st.session_state.get("bundled_msp_names"):
            st.info("已自动加载仓库内置 MSP：" + "、".join(st.session_state["bundled_msp_names"]))

    auto_enrich_after_parse = st.checkbox(
        "解析完成后自动联网补全（中文→英文匹配 + PubChem CAS/结构 + MassBank/MoNA 公库 MS/MS，推荐保持勾选）",
        value=True,
        key="dlg_auto_enrich" if in_dialog else "wel_auto_enrich",
    )

    # Clear single primary CTA — NO duplicate buttons with top bar or Q1!
    do_enrich_only = False
    if not in_dialog:
        # Welcome screen: ONLY ONE clear primary CTA button
        a1, a2 = st.columns([1.6, 2.4], vertical_alignment="center")
        with a1:
            do_parse = st.button(
                ":material/rocket_launch: 开始解析并自动联网进入工作台",
                type="primary",
                use_container_width=True,
                key="wel_btn_parse",
            )
        with a2:
            st.caption("👉 上传完 `.mzML` 与方法表后**只需点这一个按钮**，解析与联网补全完成后自动进入四宫格审核界面。")
    else:
        # Import dialog: primary button for parsing new uploads; secondary button ONLY shown if batch already loaded
        if st.session_state["data_ready"]:
            a1, a2 = st.columns([1.45, 1.45], vertical_alignment="center")
            with a1:
                do_parse = st.button(
                    ":material/rocket_launch: 解析新上传文件（替换当前批次）",
                    type="primary",
                    use_container_width=True,
                    key="dlg_btn_parse",
                )
            with a2:
                do_enrich_only = st.button(
                    ":material/public: 仅重新联网补全当前批次公库",
                    use_container_width=True,
                    key="dlg_btn_enrich",
                    help="仅在刚才有条目联网超时或你刚补充了新增化合物英文名时点击",
                )
        else:
            do_parse = st.button(
                ":material/rocket_launch: 开始解析并自动联网进入工作台",
                type="primary",
                use_container_width=True,
                key="dlg_btn_parse",
            )

    if do_parse:
        if not mzml_uploads:
            st.warning("请先上传至少一个 `.mzML` 或 `.mzML.gz` 文件。")
        else:
            mzml_map: Dict[str, MzMLFileData] = {}
            prog = st.progress(0.0, text="正在流式解析 mzML 文件...")
            for i, uf in enumerate(mzml_uploads):
                prog.progress((i + 0.3) / len(mzml_uploads), text=f"正在解析 {uf.name}...")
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
                    return

            st.session_state["mzml_files"] = mzml_map
            st.session_state["method_df"] = method_df
            with st.spinner("正在执行方法对齐、异构体识别与多 CE 跨针寻峰..."):
                run_alignment_and_peak_detection(mzml_map, method_df, st.session_state["master_df"])

            if auto_enrich_after_parse:
                summary, _, _ = execute_batch_online_enrichment()
                st.session_state["last_status_toast"] = f"解析并{summary}"
            else:
                st.session_state["last_status_toast"] = (
                    f"解析完成：{len(mzml_map)} 个 mzML，对齐 {len(st.session_state['targets'])} 个事件"
                )
            st.rerun()

    if do_enrich_only and st.session_state["data_ready"]:
        summary, _, _ = execute_batch_online_enrichment()
        st.session_state["last_status_toast"] = summary
        st.rerun()

    if st.session_state["data_ready"]:
        if st.session_state.get("db_batch_summary"):
            st.success(st.session_state["db_batch_summary"])
        if st.session_state.get("db_batch_warn"):
            st.warning(st.session_state["db_batch_warn"])
        if st.session_state.get("db_batch_diag"):
            st.info("接口诊断：" + st.session_state["db_batch_diag"])

        if st.session_state["mzml_files"]:
            f_rows = [
                {
                    "文件名": fn,
                    "原始 LCD": mf.source_filename,
                    "极性": mf.dominant_polarity,
                    "CE(eV)": mf.dominant_ce,
                    "通道": len(mf.traces),
                    "有效MS2": mf.non_empty_ms2_scans,
                }
                for fn, mf in sorted(st.session_state["mzml_files"].items(), key=lambda x: x[1].dominant_ce)
            ]
            st.dataframe(pd.DataFrame(f_rows), use_container_width=True, hide_index=True, height=115)
            matched_ev = sum(
                1 for idx in range(len(st.session_state["targets"]))
                if len(st.session_state["ce_traces_by_target"].get(idx, {})) > 0
            )
            total_ev = len(st.session_state["targets"])
            if matched_ev < total_ev:
                st.warning(f"⚠️ 方法表共 {total_ev} 个事件，但仅有 {matched_ev} 个在当前 mzML 找到匹配通道，请核对文件是否配对。")

        new_indices = [i for i, t in enumerate(st.session_state["targets"]) if not t.master_matched]
        if new_indices:
            st.markdown(f"**🆕 检测到 {len(new_indices)} 个总表外新增化合物（补充英文名后点击保存，再点上方「仅重新联网补全」）**")
            new_rows = [
                {
                    "事件号": st.session_state["targets"][i].event_no,
                    "原始方法表名称": st.session_state["targets"][i].raw_method_name,
                    "前体 m/z": round(st.session_state["targets"][i].method_precursor_mz, 4),
                    "英文名": st.session_state["targets"][i].en_name,
                    "分子式": st.session_state["targets"][i].formula,
                    "CAS号": st.session_state["targets"][i].cas,
                    "分类": st.session_state["targets"][i].category,
                    "加合离子": st.session_state["targets"][i].adduct,
                }
                for i in new_indices
            ]
            df_new_edit = st.data_editor(
                pd.DataFrame(new_rows),
                use_container_width=True,
                hide_index=True,
                disabled=["事件号", "原始方法表名称", "前体 m/z"],
                key="dlg_new_comp_editor",
            )
            if st.button(":material/save: 保存新增化合物信息并重算理论质量", key="dlg_save_new_comp"):
                for row_pos, t_i in enumerate(new_indices):
                    t = st.session_state["targets"][t_i]
                    ed = df_new_edit.iloc[row_pos]
                    t.en_name = str(ed["英文名"] or "").strip()
                    t.formula = str(ed["分子式"] or "").strip()
                    t.cas = str(ed["CAS号"] or "").strip()
                    t.category = str(ed["分类"] or "").strip()
                    t.adduct = str(ed["加合离子"] or t.adduct).strip()
                    if t.formula:
                        t.exact_mass = calc_exact_mass(t.formula)
                        t.theoretical_precursor_mz = calc_precursor_mz(t.formula, t.adduct)
                        if t.theoretical_precursor_mz is not None:
                            t.mass_error_mda = (t.method_precursor_mz - t.theoretical_precursor_mz) * 1000.0
                            t.mass_check_ok = abs(t.mass_error_mda) <= 10.0
                            t.notes = "新增化合物(质量校验通过)" if t.mass_check_ok else f"新增化合物(偏差 {t.mass_error_mda:+.1f} mDa)"
                st.session_state["cleaned_rows_cache"] = {}
                st.success("已保存！可点击上方「仅重新联网补全当前批次公库」拉取 CAS 与公库参考谱。")




# ==============================================================================
# Modal Dialogs (@st.dialog)
# ==============================================================================
@st.dialog("📂 数据导入、对齐与公库联网检索", width="large")
def open_import_dialog() -> None:
    render_import_panel(in_dialog=True)


@st.dialog("📊 全批次质控总览与快速跳转", width="large")
def open_overview_dialog() -> None:
    targets: List[TargetEvent] = st.session_state["targets"]
    if not targets:
        st.info("暂无数据。")
        return

    n_total = len(targets)
    n_conf = sum(1 for i in range(n_total) if st.session_state["curations"][i]["status"] == "confirmed")
    n_skip = sum(1 for i in range(n_total) if st.session_state["curations"][i]["status"] == "skipped")
    n_pend = n_total - n_conf - n_skip
    n_multi = sum(
        1 for i in range(n_total)
        if len(st.session_state["candidates_by_target"].get(i, [])) > 1 or targets[i].is_isomer_group
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("总事件", n_total)
    m2.metric("✅ 已确认", n_conf)
    m3.metric("⏳ 待复核", n_pend)
    m4.metric("🚫 已跳过", n_skip)
    m5.metric("⚠️ 多峰/异构", n_multi)

    rows = []
    for idx, t in enumerate(targets):
        cur = st.session_state["curations"][idx]
        cands = st.session_state["candidates_by_target"].get(idx, [])
        scored = st.session_state["scored_peaks_by_target"].get(idx, [])
        sel_sp = next((s for s in scored if s["peak_id"] == cur.get("selected_peak_id")), scored[0] if scored else None)
        ce_traces = st.session_state["ce_traces_by_target"].get(idx, {})
        n_refs = len(st.session_state["ref_spectra_by_target"].get(idx, []))
        rows.append(
            {
                "Ev": t.event_no,
                "状态": {"pending": "⏳", "confirmed": "✅", "skipped": "🚫"}[cur["status"]],
                "原始名称": t.raw_method_name,
                "英文名": t.en_name,
                "CAS号": t.cas,
                "分子式": t.formula,
                "前体 m/z": round(t.theoretical_precursor_mz or t.method_precursor_mz, 4),
                "选中RT": round(sel_sp["apex_rt"], 3) if sel_sp else None,
                "参考RT": round(t.ref_rt, 3) if t.ref_rt else None,
                "峰数": len(cands),
                "异构": "⚠️" if t.is_isomer_group else "",
                "最大BPI": int(round(sel_sp["max_bpi"])) if sel_sp else 0,
                "公库谱": n_refs,
                "Cosine": round(sel_sp["best_cosine"], 3) if (sel_sp and n_refs > 0) else None,
                "CE数": len(ce_traces),
            }
        )

    ev_sel = st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
        height=390,
        on_select="rerun",
        selection_mode="single-row",
        key="overview_jump_df",
    )
    sel_rows = ev_sel.selection.rows if hasattr(ev_sel, "selection") else []
    c_j1, c_j2 = st.columns([1.4, 2.6], vertical_alignment="center")
    with c_j1:
        if st.button("🎯 跳转到选中化合物", type="primary", disabled=(len(sel_rows) == 0), use_container_width=True):
            st.session_state["active_target_idx"] = int(sel_rows[0])
            st.session_state["queue_filter"] = "all"
            st.session_state["q1_filter_seg"] = "all"
            st.session_state["queue_table_ver"] += 1
            st.rerun()
    with c_j2:
        st.caption("点击表格中任意一行，再点左侧「🎯 跳转到选中化合物」即可定位至该条目。")


@st.dialog("📦 岛津 CSV 导出、固定 MOL 与总表维护", width="large")
def open_export_dialog() -> None:
    cfg = get_cleaning_config()
    dt_export, dt_presets, dt_master = st.tabs(
        ["📦 导出岛津 CSV 与 MOL 增量", "📋 导出元数据预设", "📚 总表与 MOL 管理"]
    )

    with dt_export:
        if not st.session_state["data_ready"] or not st.session_state["targets"]:
            st.info("尚未解析 mzML 数据。如需下载标准空白模板、补全本地总表 CAS 或批量生成 .mol，请切换到右侧「📚 总表与 MOL 管理」标签。")
        else:
            ec1, ec2, ec3 = st.columns([1.3, 1.2, 1.1])
            with ec1:
                export_scope = st.radio(
                    "导出范围",
                    options=["confirmed_only", "all_non_skipped"],
                    format_func=lambda x: "仅「✅ 已确认」" if x == "confirmed_only" else "全部非跳过条目",
                    horizontal=True,
                )
            with ec2:
                export_mode = st.radio(
                    "多 CE 组织",
                    options=["merged_csv", "per_ce_csv"],
                    format_func=lambda x: "合并总 CSV（推荐）" if x == "merged_csv" else "按 CE 分开下载",
                    horizontal=True,
                )
            with ec3:
                export_order = st.selectbox(
                    "排序",
                    options=["by_event_ce", "by_ce_event"],
                    format_func=lambda x: "化合物 → CE 升序" if x == "by_event_ce" else "CE 升序 → 化合物",
                )

            mc1, mc2, mc3 = st.columns([1.0, 1.7, 1.1], vertical_alignment="bottom")
            with mc1:
                enable_mol = st.checkbox("写入固定 .mol 路径", value=bool(st.session_state.get("exp_enable_mol", True)))
                st.session_state["exp_enable_mol"] = enable_mol
            with mc2:
                mol_folder_input = st.text_input(
                    "固定结构式文件夹（写入 CSV「结构式文件夹」列）",
                    value=st.session_state.get("mol_folder_path", DEFAULT_MOL_FOLDER),
                    disabled=not enable_mol,
                )
                st.session_state["mol_folder_path"] = mol_folder_input
            with mc3:
                mol_name_style = st.selectbox(
                    ".mol 命名规则",
                    options=["en_only", "cas_en"],
                    index=0 if st.session_state.get("mol_name_style", "en_only") == "en_only" else 1,
                    format_func=lambda x: "英文名.mol" if x == "en_only" else "CAS_英文名.mol",
                    disabled=not enable_mol,
                )
                st.session_state["mol_name_style"] = mol_name_style

            eligible_targets: List[Tuple[int, TargetEvent]] = []
            for idx, t in enumerate(st.session_state["targets"]):
                cur = st.session_state["curations"][idx]
                if cur["status"] == "skipped":
                    continue
                if export_scope == "confirmed_only" and cur["status"] != "confirmed":
                    continue
                eligible_targets.append((idx, t))

            mol_cache: Dict[str, Dict[str, str]] = st.session_state["mol_cache"]

            def _mol_cache_key(t: TargetEvent) -> str:
                return t.inchikey or t.en_name or t.cas or t.smiles or t.raw_method_name

            def _resolve_mol_filename(t: TargetEvent) -> str:
                if t.mol_filename:
                    return t.mol_filename
                return make_safe_mol_filename(
                    en_name=t.en_name, cas=t.cas, compound_id=t.compound_id, event_no=t.event_no, style=mol_name_style
                )

            missing_cas_targets = [(idx_m, tm) for idx_m, tm in eligible_targets if not (tm.cas or "").strip()]
            if missing_cas_targets:
                miss_preview = "、".join(tm.cn_name or tm.en_name or tm.raw_method_name for _, tm in missing_cas_targets[:6])
                if len(missing_cas_targets) > 6:
                    miss_preview += f" 等共 {len(missing_cas_targets)} 个"
                st.warning(f"⚠️ 导出前检查：有 **{len(missing_cas_targets)}** 个化合物缺失 CAS（{miss_preview}），建议先一键补全。")
                if st.button(f"🔁 一键补全这 {len(missing_cas_targets)} 个缺失的 CAS / SMILES / InChI", key="dlg_retry_cas"):
                    prog_r = st.progress(0.0, text="正在定向补全缺失 CAS...")
                    fixed_n = 0
                    mdf_cur = st.session_state.get("master_df")
                    for pos_r, (_, tm) in enumerate(missing_cas_targets):
                        q_disp = tm.en_name or tm.cn_name or tm.raw_method_name
                        prog_r.progress((pos_r + 0.3) / max(len(missing_cas_targets), 1), text=f"[{pos_r+1}/{len(missing_cas_targets)}] {q_disp}...")
                        if not tm.en_name and contains_chinese(tm.cn_name or tm.raw_method_name):
                            cn_r = cached_cn_resolve(tm.raw_method_name, tm.cn_name, tm.method_precursor_mz, tm.polarity, force_refresh=True)
                            if cn_r.matched and cn_r.pubchem is not None:
                                _apply_pubchem_and_recheck_mass(tm, cn_r.pubchem, en_name_override=cn_r.en_name, source_note=f"中文自动匹配({cn_r.source})", master_df=mdf_cur)
                                if tm.cas:
                                    fixed_n += 1
                                continue
                        if tm.en_name:
                            pc = cached_pubchem(tm.en_name, tm.exact_mass, force_refresh=True)
                            if pc.cid is not None and (pc.mass_verified or tm.exact_mass is None):
                                _apply_pubchem_and_recheck_mass(tm, pc, master_df=mdf_cur)
                                if tm.cas:
                                    fixed_n += 1
                    prog_r.empty()
                    st.success(f"补全完成：成功补齐 {fixed_n}/{len(missing_cas_targets)} 条 CAS（下方 CSV 已同步更新）。")

            new_in_batch = [(idx, t) for idx, t in eligible_targets if not t.master_matched]
            if new_in_batch and enable_mol:
                st.info(f"🆕 含 {len(new_in_batch)} 个总表外新增化合物，可单独生成它们的 `.mol` 增量包并追加到总表：")
                nc1, nc2, nc3 = st.columns(3, vertical_alignment="center")
                with nc1:
                    if st.button(f"🧬 生成 {len(new_in_batch)} 个新增 .mol", use_container_width=True, key="dlg_inc_mol"):
                        prog = st.progress(0.0, text="正在获取新增化合物 .mol...")
                        inc_mols: Dict[str, str] = {}
                        for pos_i, (_, t) in enumerate(new_in_batch):
                            prog.progress((pos_i + 0.3) / max(len(new_in_batch), 1), text=f"获取 {t.en_name or t.raw_method_name}...")
                            ckey = _mol_cache_key(t)
                            m_txt = mol_cache.get(ckey, {}).get("mol_text", "")
                            if not m_txt:
                                m_txt, m_src = fetch_mol_block(t.inchikey, t.en_name, t.smiles, t.cas, title=t.en_name or t.cas or t.raw_method_name)
                                if m_txt:
                                    mol_cache[ckey] = {"mol_text": m_txt, "source": m_src}
                            if m_txt:
                                inc_mols[_resolve_mol_filename(t)] = m_txt
                        prog.empty()
                        if inc_mols:
                            st.session_state["inc_mol_zip_bytes"] = build_mol_only_zip(inc_mols, target_folder=mol_folder_input, pack_title="新增化合物 .mol 增量包")
                            st.success(f"已生成 {len(inc_mols)} 个新增 .mol！")
                        else:
                            st.warning("未能获取到新增 .mol，请检查英文名或先补全 PubChem。")
                with nc2:
                    if st.session_state.get("inc_mol_zip_bytes"):
                        st.download_button(
                            "⬇️ 下载新增 .mol 增量包",
                            data=st.session_state["inc_mol_zip_bytes"],
                            file_name=f"Exposomics_MOL_New_{datetime.datetime.now().strftime('%Y%m%d')}.zip",
                            mime="application/zip",
                            use_container_width=True,
                        )
                with nc3:
                    btn_app_lbl = "➕ 追加新增化合物到总表" if st.session_state.get("master_df") is not None else "➕ 以本批次新建个人总表"
                    if st.button(btn_app_lbl, use_container_width=True, key="dlg_append_master"):
                        mdf = st.session_state.get("master_df")
                        if mdf is None:
                            mdf = pd.DataFrame(
                                columns=[
                                    "化合物ID", "原始方法表名称", "标准中文名", "英文名", "分类", "极性",
                                    "分子式", "理论单同位素分子量", "默认加合离子", "理论前体_m/z",
                                    "参考RT(min)", "原MRM_定量Q3", "原MRM_定性Q3",
                                    "CAS号", "SMILES", "InChI", "InChIKey", "结构式文件名",
                                ]
                            )
                            st.session_state["master_filename"] = "新建个人总表.xlsx"
                        if mdf is not None:
                            existing_ids = [int(m.group(1)) for s in mdf["化合物ID"].astype(str) for m in [re.search(r"(\d+)$", s)] if m]
                            next_num = (max(existing_ids) + 1) if existing_ids else (len(mdf) + 1)
                            appended_rows = []
                            for idx_n, t in new_in_batch:
                                scored_n = st.session_state["scored_peaks_by_target"].get(idx_n, [])
                                cur_n = st.session_state["curations"][idx_n]
                                sel_sp = next((s for s in scored_n if s["peak_id"] == cur_n.get("selected_peak_id")), scored_n[0] if scored_n else None)
                                rt_val = round(sel_sp["apex_rt"], 3) if sel_sp else t.ref_rt
                                new_cid = f"EXP{next_num:03d}"
                                next_num += 1
                                t.compound_id = new_cid
                                t.mol_filename = _resolve_mol_filename(t)
                                t.master_matched = True
                                nr = {col: "" for col in mdf.columns}
                                nr.update(
                                    {
                                        "化合物ID": new_cid,
                                        "原始方法表名称": t.raw_method_name,
                                        "标准中文名": t.cn_name or t.raw_method_name,
                                        "英文名": t.en_name,
                                        "分类": t.category,
                                        "极性": t.polarity,
                                        "分子式": t.formula,
                                        "理论单同位素分子量": round(t.exact_mass, 6) if t.exact_mass else pd.NA,
                                        "默认加合离子": t.adduct,
                                        "理论前体_m/z": round(t.theoretical_precursor_mz or t.method_precursor_mz, 6),
                                        "参考RT(min)": rt_val if rt_val is not None else pd.NA,
                                        "CAS号": t.cas,
                                        "SMILES": t.smiles,
                                        "InChI": t.inchi,
                                        "InChIKey": t.inchikey,
                                        "结构式文件名": t.mol_filename,
                                    }
                                )
                                appended_rows.append(nr)
                            if appended_rows:
                                st.session_state["master_df"] = pd.concat([mdf, pd.DataFrame(appended_rows)], ignore_index=True)
                                st.success(f"已写入 {len(appended_rows)} 条至当前会话总表，请到右侧「📚 总表与 MOL 管理」下载最新版 Excel 保存到本地！")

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
                    mf = ce_to_mf.get(round(ce, 2)) or (next(iter(mzml_files.values())) if mzml_files else None)
                    def_type = str(st.session_state.get("exp_default_type", "各种天然物质") or "").replace(",", "、").strip()
                    if st.session_state.get("exp_append_subcat", False) and t.category:
                        sub_cat = str(t.category).replace(",", "、").strip()
                        cat_str = f"{def_type}-{sub_cat}" if def_type else sub_cat
                    else:
                        cat_str = def_type
                    comp_name = format_compound_name(t.en_name, t.raw_method_name, ce, style=st.session_state["exp_name_style"])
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
                            column=st.session_state["exp_column_name"],
                            rt_min=scan.rt_min,
                            chromatogram_desc="",
                            adduct=t.adduct,
                            precursor_mz=prec_out,
                            ms_stage=2,
                            spectrum_desc="",
                            ionization=st.session_state["exp_ionization"],
                            ce=ce,
                            cid_gas_flow=st.session_state["exp_cid_gas_flow"],
                            polarity=t.polarity,
                            instrument=mf.instrument if mf else "LCMS-9050",
                            data_folder=mf.source_folder if mf else "",
                            data_filename=mf.source_filename if mf else "",
                            analyst=st.session_state["exp_analyst"],
                            analysis_datetime=st.session_state["exp_analysis_dt"],
                            sample_info=f"CE{int(round(ce))}",
                            smiles=t.smiles,
                            inchi=t.inchi,
                            provider=st.session_state["exp_provider"],
                            cid_gas_type=st.session_state["exp_cid_gas_type"],
                            data_desc="",
                            peaks=kept_peaks,
                            structure_folder=norm_mol_folder if mol_fname else "",
                            structure_filename=mol_fname,
                        )
                    )

            if export_order == "by_ce_event":
                export_records.sort(key=lambda r: (r.ce, r.compound_name))

            if export_records:
                ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
                csv_bundle: Dict[str, bytes] = {}
                inc_sm = bool(st.session_state["exp_include_smiles"])
                tr_cm = bool(st.session_state["exp_trailing_comma"])
                if export_mode == "merged_csv":
                    csv_bundle[f"shimadzu_hram_library_{ts_str}.csv"] = build_shimadzu_csv_bytes(export_records, inc_sm, tr_cm)
                else:
                    for ce_val in sorted({r.ce for r in export_records}):
                        sub = [r for r in export_records if r.ce == ce_val]
                        csv_bundle[f"shimadzu_hram_CE{ce_val:g}_{ts_str}.csv"] = build_shimadzu_csv_bytes(sub, inc_sm, tr_cm)

                if export_mode == "merged_csv":
                    fn, fb = next(iter(csv_bundle.items()))
                    st.download_button(
                        f":material/download: 直接下载岛津高分辨库总 CSV（{len(export_records)} 条）",
                        data=fb,
                        file_name=fn,
                        mime="text/csv",
                        type="primary",
                        use_container_width=True,
                    )
                else:
                    cols_ce = st.columns(min(len(csv_bundle), 4), vertical_alignment="center")
                    for i, (fn, fb) in enumerate(csv_bundle.items()):
                        with cols_ce[i % len(cols_ce)]:
                            st.download_button(f":material/download: {fn}", data=fb, file_name=fn, mime="text/csv", type="primary", use_container_width=True)

                if enable_mol:
                    with st.expander("（可选）首次未初始化本地 MOL 目录？点此打包本批次 CSV + .mol (.zip)", expanded=bool(mol_files_for_zip)):
                        if len(mol_files_for_zip) < len(eligible_targets):
                            if st.button(f":material/archive: 拉取并打包本批次 {len(eligible_targets)} 个化合物的 .mol + CSV", use_container_width=True, key="dlg_pack_batch_mol"):
                                prog = st.progress(0.0, text="正在拉取本批次 .mol...")
                                for pos_i, (_, t) in enumerate(eligible_targets):
                                    ckey = _mol_cache_key(t)
                                    m_fn = _resolve_mol_filename(t)
                                    prog.progress((pos_i + 0.3) / max(len(eligible_targets), 1), text=f"[{pos_i+1}/{len(eligible_targets)}] {m_fn}")
                                    m_txt = mol_cache.get(ckey, {}).get("mol_text", "")
                                    if not m_txt:
                                        m_txt, m_src = fetch_mol_block(t.inchikey, t.en_name, t.smiles, t.cas, title=t.en_name or t.cas or t.compound_id)
                                        if m_txt:
                                            mol_cache[ckey] = {"mol_text": m_txt, "source": m_src}
                                    if m_txt:
                                        mol_files_for_zip[m_fn] = m_txt
                                prog.empty()
                        if mol_files_for_zip:
                            z_b = build_library_bundle_zip(csv_bundle, mol_files_for_zip, norm_mol_folder)
                            st.download_button(
                                f":material/folder_zip: 下载本批次打包 ZIP（CSV + {len(mol_files_for_zip)} 个 .mol）",
                                data=z_b,
                                file_name=f"shimadzu_hram_bundle_{ts_str}.zip",
                                mime="application/zip",
                                use_container_width=True,
                            )

                prev_df = pd.DataFrame(
                    [
                        {
                            "#": i + 1,
                            "CAS #": r.cas,
                            "化合物名称": r.compound_name,
                            "分子式": r.formula,
                            "结构式": r.structure_filename or "—",
                            "RT": f"{r.rt_min:.3f}",
                            "前体 m/z": f"{r.precursor_mz:.4f}",
                            "CE": f"{r.ce:g}",
                            "峰数": len(r.peaks),
                        }
                        for i, r in enumerate(export_records)
                    ]
                )
                st.dataframe(prev_df, use_container_width=True, hide_index=True, height=220)
            else:
                st.warning("当前筛选条件下没有可导出的记录（请先确认至少一个化合物或切到「全部非跳过条目」）。")

    with dt_presets:
        p1, p2 = st.columns(2)
        style_opts = ["en_cn_ce", "en_space_cn_ce", "raw_ce"]
        cur_style = st.session_state.get("exp_name_style", "en_cn_ce")
        with p1:
            st.session_state["exp_name_style"] = st.selectbox(
                "化合物命名格式",
                options=style_opts,
                index=style_opts.index(cur_style) if cur_style in style_opts else 0,
                format_func=lambda x: {
                    "en_cn_ce": "英文名-原始中文名-CExx",
                    "en_space_cn_ce": "英文名 原始中文名-CExx",
                    "raw_ce": "原始中文名-CExx",
                }[x],
                key="_w_exp_name_style",
            )
            st.session_state["exp_ionization"] = st.text_input("电离方法（默认留空，与 Insight 导出一致）", value=st.session_state.get("exp_ionization", ""), key="_w_exp_ionization")
            st.session_state["exp_cid_gas_flow"] = st.text_input("碰撞气流量", value=st.session_state.get("exp_cid_gas_flow", "17.0000"), key="_w_exp_cid_gas_flow")
            st.session_state["exp_cid_gas_type"] = st.text_input("碰撞气类型（默认留空）", value=st.session_state.get("exp_cid_gas_type", ""), key="_w_exp_cid_gas_type")
            st.session_state["exp_column_name"] = st.text_input("色谱柱", value=st.session_state.get("exp_column_name", ""), key="_w_exp_column_name")
        with p2:
            st.session_state["exp_analyst"] = st.text_input("分析者", value=st.session_state.get("exp_analyst", "System Administrator"), key="_w_exp_analyst")
            st.session_state["exp_analysis_dt"] = st.text_input("分析日期和时间", value=st.session_state.get("exp_analysis_dt", ""), key="_w_exp_analysis_dt")
            st.session_state["exp_provider"] = st.text_input("提供方（默认留空）", value=st.session_state.get("exp_provider", ""), key="_w_exp_provider")
            st.session_state["exp_default_type"] = st.text_input("默认类型（建议保持「各种天然物质」，禁止含英文逗号）", value=st.session_state.get("exp_default_type", "各种天然物质"), key="_w_exp_default_type")
            st.session_state["exp_append_subcat"] = st.checkbox("类型后附加总表子分类（用短横线连接，不含逗号）", value=bool(st.session_state.get("exp_append_subcat", False)), key="_w_exp_append_subcat")
            st.session_state["exp_include_smiles"] = st.checkbox("CSV 中写入 SMILES 与 InChI", value=bool(st.session_state.get("exp_include_smiles", True)), key="_w_exp_include_smiles")
            st.session_state["exp_trailing_comma"] = st.checkbox("严格复刻岛津行尾逗号格式", value=bool(st.session_state.get("exp_trailing_comma", True)), key="_w_exp_trailing_comma")

    with dt_master:
        master_df = st.session_state.get("master_df")

        if master_df is None:
            st.info(
                "尚未上传本地标准品总表。您可以：\n"
                "1. 下载下方标准空白模板，在本地整理好自己的化合物清单后于「① 导入」中上传；\n"
                "2. 或直接上传含中文名的方法表与 mzML，由程序自动完成「中文→英文匹配 + 精确质量核验」后，在左侧导出页一键生成个人总表下载保存。"
            )
            st.download_button(
                ":material/description: 下载标准总表空白模板 (.xlsx，含 2 条示例)",
                data=cached_blank_template_xlsx(),
                file_name="标准品总表模板_MasterTemplate.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="dlg_exp_dl_tpl",
            )
        else:
            if "结构式文件名" not in master_df.columns:
                master_df["结构式文件名"] = ""
            for idx_m, row_m in master_df.iterrows():
                if not str(row_m.get("结构式文件名", "")).strip():
                    master_df.at[idx_m, "结构式文件名"] = make_safe_mol_filename(
                        str(row_m.get("英文名", "")).strip(),
                        str(row_m.get("CAS号", "")).strip(),
                        str(row_m.get("化合物ID", "")).strip(),
                        style="en_only",
                    )

            missing_en = int((master_df["英文名"].astype(str).str.strip() == "").sum())
            missing_cas = int((master_df["CAS号"].astype(str).str.strip() == "").sum())
            missing_ik = int((master_df["InChIKey"].astype(str).str.strip() == "").sum())
            init_folder = st.session_state.get("mol_folder_path", DEFAULT_MOL_FOLDER)
            mfn = st.session_state.get("master_filename") or "当前会话总表"
            st.info(
                f"📄 本地总表（{mfn}）| 共 **{len(master_df)}** 条 | 缺英文名：{missing_en} | 缺 CAS：{missing_cas} | 缺 InChIKey：{missing_ik} | "
                f"固定 MOL 目录：`{normalize_windows_folder(init_folder)}`"
            )

            mc1, mc2, mc3 = st.columns(3, vertical_alignment="center")
            with mc1:
                if st.button(":material/search: ① 批量补全英文名 / CAS / SMILES", use_container_width=True, key="dlg_fill_master"):
                    prog = st.progress(0.0, text="正在通过中文解析与 PubChem 批量补全总表...")
                    ok_cnt = 0
                    for idx_m, row_m in master_df.iterrows():
                        en = str(row_m.get("英文名", "")).strip()
                        cn = str(row_m.get("标准中文名", "")).strip()
                        raw = str(row_m.get("原始方法表名称", "")).strip()
                        has_cas = bool(str(row_m.get("CAS号", "")).strip())
                        has_ik = bool(str(row_m.get("InChIKey", "")).strip())
                        em_val = float(row_m["理论单同位素分子量"]) if pd.notna(row_m.get("理论单同位素分子量")) else None
                        pmz_val = float(row_m["理论前体_m/z"]) if pd.notna(row_m.get("理论前体_m/z")) else None
                        pol_val = str(row_m.get("极性", "+") or "+").strip()

                        if not en and contains_chinese(cn or raw):
                            cn_r = cached_cn_resolve(raw, cn, pmz_val, pol_val)
                            if cn_r.matched and cn_r.pubchem is not None:
                                pc = cn_r.pubchem
                                en = cn_r.en_name or pc.title
                                master_df.at[idx_m, "英文名"] = en
                                if pc.formula and not str(row_m.get("分子式", "")).strip():
                                    master_df.at[idx_m, "分子式"] = pc.formula
                                    em_new = calc_exact_mass(pc.formula)
                                    if em_new is not None:
                                        master_df.at[idx_m, "理论单同位素分子量"] = round(em_new, 6)
                                if pc.cas and not has_cas:
                                    master_df.at[idx_m, "CAS号"] = pc.cas
                                if pc.smiles:
                                    master_df.at[idx_m, "SMILES"] = pc.smiles
                                if pc.inchi:
                                    master_df.at[idx_m, "InChI"] = pc.inchi
                                if pc.inchikey:
                                    master_df.at[idx_m, "InChIKey"] = pc.inchikey
                                master_df.at[idx_m, "结构式文件名"] = make_safe_mol_filename(en, pc.cas, str(row_m.get("化合物ID", "")), style="en_only")
                                ok_cnt += 1
                        elif en and (not has_cas or not has_ik):
                            pc = cached_pubchem(en, em_val)
                            if pc.cid and (pc.mass_verified or em_val is None):
                                ok_cnt += 1
                                if pc.cas and not has_cas:
                                    master_df.at[idx_m, "CAS号"] = pc.cas
                                if pc.smiles:
                                    master_df.at[idx_m, "SMILES"] = pc.smiles
                                if pc.inchi:
                                    master_df.at[idx_m, "InChI"] = pc.inchi
                                if pc.inchikey:
                                    master_df.at[idx_m, "InChIKey"] = pc.inchikey
                        prog.progress((idx_m + 1) / max(len(master_df), 1), text=f"[{idx_m+1}/{len(master_df)}] {en or cn or raw}")
                    prog.empty()
                    st.session_state["master_df"] = master_df
                    st.success(f"总表补全完成！本次补齐 {ok_cnt} 条，请点击右侧「③ 下载最新版总表」保存到本地电脑。")
            with mc2:
                if st.button(f":material/science: ② 生成全套 {len(master_df)} 种 .mol", use_container_width=True, key="dlg_gen_all_mol"):
                    prog = st.progress(0.0, text="正在生成全套 .mol 二维结构式...")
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
                        prog.progress((idx_m + 0.3) / max(len(master_df), 1), text=f"[{idx_m+1}/{len(master_df)}] {mol_fn}")
                        if mol_fn in all_mols:
                            continue
                        ckey = ik_v or en or cas_v or sm_v or raw_v
                        m_txt = mol_cache_all.get(ckey, {}).get("mol_text", "")
                        if not m_txt:
                            m_txt, m_src = fetch_mol_block(ik_v, en, sm_v, cas_v, title=en or cas_v or cid_v)
                            if m_txt:
                                mol_cache_all[ckey] = {"mol_text": m_txt, "source": m_src}
                        if m_txt:
                            all_mols[mol_fn] = m_txt
                        else:
                            failed_list.append(f"{cid_v} {raw_v}")
                    prog.empty()
                    if all_mols:
                        st.session_state["master_mol_zip_bytes"] = build_mol_only_zip(
                            all_mols, target_folder=init_folder, pack_title=f"标准品总表全套 .mol 初始化包（{len(all_mols)} 个）"
                        )
                        msg = f"已生成 {len(all_mols)} 个独立 .mol 文件！"
                        if failed_list:
                            msg += f"（另有 {len(failed_list)} 条未自动获取：{'、'.join(failed_list[:6])}）"
                        st.session_state["master_mol_msg"] = msg
            with mc3:
                out_bio = io.BytesIO()
                with pd.ExcelWriter(out_bio, engine="openpyxl") as writer:
                    master_df.to_excel(writer, sheet_name="标准品总表_Master", index=False)
                st.download_button(
                    ":material/download: ③ 下载最新版总表 (.xlsx)",
                    data=out_bio.getvalue(),
                    file_name=f"标准品总表_补全版_{datetime.datetime.now().strftime('%Y%m%d')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

            if st.session_state.get("master_mol_msg"):
                st.success(st.session_state["master_mol_msg"])
            if st.session_state.get("master_mol_zip_bytes"):
                st.download_button(
                    f":material/folder_zip: 下载全套 .mol 初始化包 (.zip) → 直接解压至 {normalize_windows_folder(init_folder)}",
                    data=st.session_state["master_mol_zip_bytes"],
                    file_name=f"HRAM_MOL_All_{datetime.datetime.now().strftime('%Y%m%d')}.zip",
                    mime="application/zip",
                    type="primary",
                    use_container_width=True,
                )


# ==============================================================================
# Top Fixed Software Menu Bar (Pixel-locked height & uniform widths)
# ==============================================================================
def _render_settings_popover_body() -> None:
    st.markdown("**🧹 岛津 SOP 四层除杂规则**")
    st.slider("SOP 响应主阈值 (%)", 0.5, 20.0, step=0.5, key="cfg_main_rel_pct", help="SOP 4.2 默认 5%")
    st.slider("公库/MRM 捞回下限 (%)", 0.0, 5.0, step=0.1, key="cfg_rescue_rel_pct", help="命中公库/MRM 低峰优先保留")
    st.number_input("少峰保底数 (SOP 4.2)", 1, 15, step=1, key="cfg_min_peaks_floor")
    st.number_input("底噪下限 (counts)", 0, 5000, step=50, key="cfg_min_abs_int")
    st.number_input("质量容差 (ppm)", 2.0, 50.0, step=1.0, key="cfg_ppm_tol")
    st.number_input("最小质量容差 (Da)", 0.001, 0.050, step=0.001, format="%.3f", key="cfg_min_da_tol")
    st.checkbox("保护残留母离子 (SOP 4.2)", key="cfg_protect_prec")
    st.checkbox("自动剔除无合法子式高响应杂峰", key="cfg_auto_drop_unassigned")
    st.checkbox("全局默认替换为理论精确 m/z", key="cfg_replace_theo", help="对所有未单独设置的化合物生效；左下「本谱理论m/z」可针对当前化合物单独覆写")
    st.divider()
    st.markdown("**🌐 公库检索源**")
    st.checkbox("启用 MassBank Europe", key="opt_use_massbank")
    st.checkbox("启用 MoNA REST API", key="opt_use_mona")
    st.checkbox("MassBank 命中后跳过 MoNA（提速 5 倍）", key="opt_skip_mona_on_mb")
    st.checkbox("自动用 PubChem 补全 CAS/SMILES", key="opt_auto_pubchem")
    st.checkbox(
        "未命中总表时自动中文→英文匹配（精确质量核验）",
        key="opt_auto_cn_to_en",
        help="仅传中文方法表时，自动经维基/Wikidata/翻译解析英文名，并按实测前体 m/z（±15 mDa）防错核验。",
    )


def _render_guide_popover_body() -> None:
    st.markdown("**🧭 三步完成岛津高分辨建库**")
    st.markdown(
        """
- **步骤 ① 导入数据**：上传同一混标的多 CE `.mzML` 与 1 份方法表，点一次解析自动联网补全。
- **步骤 ② 复核谱图（四宫格顺时针核对）**：
  - 先点左上 **`⚡ 快审`** 批量放行干净单峰；
  - 切到 **`待核 / 多峰`**，按 **`① 队列 → ② 定峰 → ③ 镜像对比 → ④ 碎片微调`** 逐条核查；
  - 核对无误点右上 **`确认并下一个`**（不入库点 **`跳过`**）。
- **步骤 ③ 导出建库**：全部审完后顶部 **`③ 导出建库`** 自动亮起深蓝，一键补齐缺失 CAS 并下载岛津 CSV。
        """
    )
    st.divider()
    st.checkbox("在工作台顶部显示「动态下一步指引条」", key="show_guide_banner")


def render_top_toolbar() -> None:
    targets: List[TargetEvent] = st.session_state["targets"]
    ready = bool(st.session_state["data_ready"] and targets)

    n_total = len(targets)
    n_conf = sum(1 for i in range(n_total) if st.session_state["curations"][i]["status"] == "confirmed") if ready else 0
    n_skip = sum(1 for i in range(n_total) if st.session_state["curations"][i]["status"] == "skipped") if ready else 0
    n_pend = (n_total - n_conf - n_skip) if ready else 0
    n_new = sum(1 for t in targets if not t.master_matched) if ready else 0

    with st.container(border=True):
        if not ready:
            # Welcome toolbar: 3-step visual roadmap + secondary tools ONLY (no duplicate mzCloud or welcome button)
            c0, c1, c2, c3, c4, c5 = st.columns([2.25, 1.15, 1.15, 1.15, 1.05, 1.15], vertical_alignment="center")
            with c0:
                st.markdown(
                    "<div class='ws-brand'>岛津 HRAM 建库 <span class='ws-pill ws-pill-blue'>v3.2</span></div>",
                    unsafe_allow_html=True,
                )
            with c1:
                st.markdown("<div class='ws-step-chip ws-step-active'>① 导入数据</div>", unsafe_allow_html=True)
            with c2:
                st.markdown("<div class='ws-step-chip ws-step-idle'>② 复核谱图</div>", unsafe_allow_html=True)
            with c3:
                st.markdown("<div class='ws-step-chip ws-step-idle'>③ 导出建库</div>", unsafe_allow_html=True)
            with c4:
                with st.popover(":material/tune: 参数", use_container_width=True):
                    _render_settings_popover_body()
            with c5:
                if st.button(":material/library_books: 总表/模板", use_container_width=True, key="tb_wel_export", help="下载标准空白总表模板、补全已上传本地总表或批量生成 .mol"):
                    open_export_dialog()
            return

        # Active Workstation Toolbar:
        # [Brand] | [① 导入数据] [② 复核 X/Y] [③ 导出建库] | [⚙️参数] [📊总览] [?指引] | [⏮] [⏭] [✅ 确认并下一个] [🚫跳过] [↺重置]
        all_done = (n_pend == 0 and n_total > 0)
        cols = st.columns(
            [0.88, 0.92, 0.96, 0.96, 0.14, 0.72, 0.72, 0.68, 0.14, 0.40, 0.40, 1.28, 0.68, 0.68],
            vertical_alignment="center",
        )

        with cols[0]:
            new_badge = f" <span class='ws-pill ws-pill-amber'>+{n_new}新</span>" if n_new > 0 else ""
            st.markdown(f"<div class='ws-brand'>HRAM{new_badge}</div>", unsafe_allow_html=True)

        # Zone 1: 3-Step Main Workflow
        with cols[1]:
            if st.button(":material/check_circle: ① 导入", use_container_width=True, key="tb_import", help="步骤①：重新导入文件、补全新增化合物或重刷公库"):
                open_import_dialog()
        with cols[2]:
            step2_cls = "ws-step-done" if all_done else "ws-step-active"
            step2_txt = f"② 已审 {n_conf}/{n_total}" if all_done else f"② 复核 {n_conf}/{n_total}"
            st.markdown(f"<div class='ws-step-chip {step2_cls}' title='已确认 {n_conf} / 待核 {n_pend} / 跳过 {n_skip}'>{step2_txt}</div>", unsafe_allow_html=True)
        with cols[3]:
            if st.button(
                ":material/download: ③ 导出建库",
                type="primary" if all_done else "secondary",
                use_container_width=True,
                key="tb_export",
                help="步骤③：审核完成后点此导出岛津高分辨 CSV（自动检查缺失 CAS 与固定 MOL 路径）",
            ):
                open_export_dialog()

        with cols[4]:
            st.markdown("<div class='ws-vdiv'>|</div>", unsafe_allow_html=True)

        # Zone 2: Secondary Tools (on-demand)
        with cols[5]:
            with st.popover(":material/tune: 参数", use_container_width=True):
                _render_settings_popover_body()
        with cols[6]:
            if st.button(":material/analytics: 总览", use_container_width=True, key="tb_overview", help="查看全批次质控指标表并快速跳转"):
                open_overview_dialog()
        with cols[7]:
            with st.popover(":material/help_outline: 指引", use_container_width=True):
                _render_guide_popover_body()

        with cols[8]:
            st.markdown("<div class='ws-vdiv'>|</div>", unsafe_allow_html=True)

        # Zone 3: Pinned Compound Review Controls (distinct skip_previous / skip_next icons vs Q2 Scan chevrons!)
        filtered = get_filtered_indices()
        with cols[9]:
            st.button(
                ":material/skip_previous:",
                disabled=(len(filtered) <= 1),
                use_container_width=True,
                help="上一个化合物",
                key="tb_prev",
                on_click=_cb_nav_step,
                args=(-1,),
            )
        with cols[10]:
            st.button(
                ":material/skip_next:",
                disabled=(len(filtered) <= 1),
                use_container_width=True,
                help="下一个化合物",
                key="tb_next",
                on_click=_cb_nav_step,
                args=(1,),
            )
        with cols[11]:
            st.button(
                ":material/check_circle: 确认并下一个",
                type="secondary" if all_done else "primary",
                use_container_width=True,
                key="tb_confirm_next",
                on_click=_cb_confirm_and_next,
            )
        with cols[12]:
            st.button(
                ":material/block: 跳过",
                use_container_width=True,
                help="标记跳过/需重采，并跳转下一条",
                key="tb_skip",
                on_click=_cb_skip_and_next,
            )
        with cols[13]:
            st.button(
                ":material/restart_alt: 重置",
                use_container_width=True,
                help="重置本化合物手动微调与状态",
                key="tb_reset",
                on_click=_cb_reset_current,
            )


def render_dynamic_guidance_bar(
    t: TargetEvent,
    n_cands: int,
    n_refs: int,
) -> None:
    """Compact 28px context-aware next-step prompt bar (zero st.rerun(), 1-click hide)."""
    if not st.session_state.get("show_guide_banner", True):
        return

    targets = st.session_state["targets"]
    n_total = len(targets)
    n_conf = sum(1 for i in range(n_total) if st.session_state["curations"][i]["status"] == "confirmed")
    n_skip = sum(1 for i in range(n_total) if st.session_state["curations"][i]["status"] == "skipped")
    n_pend = n_total - n_conf - n_skip
    auto_ok = count_auto_confirmable()
    cn_name = t.cn_name or t.raw_method_name

    if n_pend == 0 and n_total > 0:
        bar_cls = "ws-guide-done"
        msg = f"🎉 全部 {n_total} 条化合物已复核完毕（已确认 {n_conf} / 跳过 {n_skip}）！请点击顶部蓝色「③ 导出建库」下载岛津 CSV。"
    elif n_conf == 0 and auto_ok > 0:
        bar_cls = "ws-guide-info"
        msg = f"💡 起步建议：检出 {auto_ok} 条高置信干净单峰，可先点左上「⚡ 快审」一键确认，再切「待核 / 多峰」集中人工复核。"
    elif t.is_isomer_group:
        bar_cls = "ws-guide-warn"
        msg = f"⚠️ 同分异构体（{cn_name}）：请先在右上「② 定峰」切换候选峰，对照右下「③ 镜像对比」与参考 RT 锁定目标峰，再点「确认并下一个」。"
    elif n_cands > 1:
        bar_cls = "ws-guide-warn"
        msg = f"⚠️ 多峰化合物（{cn_name}，{n_cands} 个候选峰）：请在右上「② 定峰」切换峰位并比对右下「③ 镜像对比」分数，锁定后再点「确认并下一个」。"
    elif n_refs == 0:
        bar_cls = "ws-guide-info"
        msg = f"🔎 暂无公库谱（{cn_name}）：请对照右下橙色 MRM 特征子离子或点「mzCloud」核验，核对左下「④ 碎片微调」后点「确认并下一个」。"
    else:
        bar_cls = "ws-guide-info"
        msg = f"👉 单峰化合物（{cn_name}）：核对右下「③ 镜像对比」与左下「④ 碎片微调」无误后，点右上「确认并下一个」（已确认 {n_conf}/{n_total}）。"

    g1, g2 = st.columns([0.965, 0.035], vertical_alignment="center")
    with g1:
        st.markdown(f"<div class='ws-guide-bar {bar_cls}'>{msg}</div>", unsafe_allow_html=True)
    with g2:
        st.button(
            ":material/close:",
            key="guide_close_btn",
            use_container_width=True,
            help="隐藏流程指引条（随时可在顶部「? 指引」重新开启）",
            on_click=_cb_hide_guide,
        )


# ==============================================================================
# Main Four-Quadrant Workstation (ZERO st.rerun() anywhere in this function!)
# ==============================================================================
def render_four_quadrant_workstation() -> None:
    cfg = get_cleaning_config()
    targets: List[TargetEvent] = st.session_state["targets"]

    if st.session_state.get("last_status_toast"):
        st.toast(st.session_state["last_status_toast"], icon="✅")
        st.session_state["last_status_toast"] = ""

    filtered_indices = get_filtered_indices()
    if filtered_indices and st.session_state["active_target_idx"] not in filtered_indices:
        st.session_state["active_target_idx"] = filtered_indices[0]
    t_idx = st.session_state["active_target_idx"]
    t = targets[t_idx]
    cur = st.session_state["curations"][t_idx]
    ce_traces: Dict[float, PrecursorTrace] = st.session_state["ce_traces_by_target"].get(t_idx, {})
    cands: List[CandidatePeak] = st.session_state["candidates_by_target"].get(t_idx, [])
    scored_peaks: List[Dict] = st.session_state["scored_peaks_by_target"].get(t_idx, [])
    ref_spectra: List[ReferenceSpectrum] = st.session_state["ref_spectra_by_target"].get(t_idx, [])
    sorted_ces = sorted(ce_traces.keys())

    ce_key = f"active_ce_val_{t_idx}"
    if sorted_ces:
        if ce_key not in st.session_state or st.session_state[ce_key] not in sorted_ces:
            st.session_state[ce_key] = sorted_ces[0]
        active_ce = st.session_state[ce_key]
    else:
        active_ce = None

    active_scan, all_ce_scans = get_active_scan_for_target_ce(t_idx, active_ce) if active_ce is not None else (None, [])

    local_theo_key = f"q3_theo_{t_idx}_{active_ce}"
    local_theo_val = bool(st.session_state.get(local_theo_key, cfg.replace_with_theoretical_mz))
    if active_ce is not None:
        cleaned_rows, qc_msg, _ = get_cleaned_rows_for_target_ce(
            t_idx, active_ce, cfg, override_replace_theo=local_theo_val
        )
    else:
        cleaned_rows, qc_msg = [], "无通道数据"

    # Collapsible 28px next-step guidance banner (dynamically adapts row heights so total stays <= 770px!)
    guide_on = bool(st.session_state.get("show_guide_banner", True))
    if guide_on:
        render_dynamic_guidance_bar(t, len(cands), len(ref_spectra))
        row1_h, q1_tbl_h, q2_fig_h = 278, 204, 178
        row2_h, q3_tbl_h, q4_fig_h = 342, 240, 266
    else:
        row1_h, q1_tbl_h, q2_fig_h = 294, 220, 192
        row2_h, q3_tbl_h, q4_fig_h = 360, 258, 284

    # ==================================================================
    # TOP ROW (pixel-locked equal height on BOTH Q1 and Q2 -> razor-sharp center crosshair!)
    # ==================================================================
    top_left, top_right = st.columns([0.395, 0.605])

    # ---- QUADRANT ①: Compound Queue (Top-Left) ----
    with top_left:
        with st.container(border=True, height=row1_h):
            n_all = len(targets)
            n_pend = sum(1 for i in range(n_all) if st.session_state["curations"][i]["status"] == "pending")
            n_multi = sum(1 for i in range(n_all) if len(st.session_state["candidates_by_target"].get(i, [])) > 1 or targets[i].is_isomer_group)
            n_conf = sum(1 for i in range(n_all) if st.session_state["curations"][i]["status"] == "confirmed")

            qf0, qf1, qf2 = st.columns([0.16, 0.62, 0.22], vertical_alignment="center")
            with qf0:
                st.markdown("<div class='ws-panel-title'>① 队列</div>", unsafe_allow_html=True)
            with qf1:
                _segmented_cb(
                    "筛选",
                    options=["all", "pending", "multi", "confirmed"],
                    current_val=st.session_state.get("queue_filter", "all"),
                    format_func=lambda m: {"all": "全部", "pending": "待核", "multi": "多峰", "confirmed": "已审"}[m],
                    key="q1_filter_seg",
                    on_change=_cb_filter_change,
                )
            with qf2:
                st.button(
                    ":material/bolt: 快审",
                    use_container_width=True,
                    help=f"一键确认高置信单峰（待核:{n_pend} | 多峰:{n_multi} | 已审:{n_conf}）",
                    key="q1_autoconf",
                    on_click=_cb_auto_confirm,
                )

            if not filtered_indices:
                st.success("当前筛选条件下已无待处理条目！")
            else:
                q_rows = []
                for i in filtered_indices:
                    ti = targets[i]
                    ci = st.session_state["curations"][i]
                    cands_i = st.session_state["candidates_by_target"].get(i, [])
                    scored_i = st.session_state["scored_peaks_by_target"].get(i, [])
                    sel_sp = next((s for s in scored_i if s["peak_id"] == ci.get("selected_peak_id")), scored_i[0] if scored_i else None)
                    n_ref_i = len(st.session_state["ref_spectra_by_target"].get(i, []))
                    cur_mark = "▶" if i == t_idx else ""
                    st_ic = {"pending": "⏳", "confirmed": "✅", "skipped": "🚫"}[ci["status"]]
                    name_disp = ("⚠️" if ti.is_isomer_group else "") + ti.raw_method_name
                    q_rows.append(
                        {
                            "状态": f"{cur_mark}{st_ic}{ti.event_no:02d}",
                            "化合物": name_disp,
                            "RT": f"{sel_sp['apex_rt']:.2f}" if sel_sp else "—",
                            "峰": str(len(cands_i)),
                            "Cos": f"{sel_sp['best_cosine']:.2f}" if (sel_sp and n_ref_i > 0) else "—",
                        }
                    )

                df_q = pd.DataFrame(q_rows)
                df_key = f"q1_queue_df_v{st.session_state['queue_table_ver']}_{st.session_state['queue_filter']}"
                _snap_filtered = list(filtered_indices)
                st.dataframe(
                    df_q,
                    use_container_width=True,
                    hide_index=True,
                    height=q1_tbl_h,
                    on_select=lambda _k=df_key, _f=_snap_filtered: _cb_queue_select(_k, _f),
                    selection_mode="single-row",
                    column_config={
                        "状态": st.column_config.TextColumn("状态", width="small"),
                        "化合物": st.column_config.TextColumn("化合物", width="medium"),
                        "RT": st.column_config.TextColumn("RT", width="small"),
                        "峰": st.column_config.TextColumn("峰", width="small"),
                        "Cos": st.column_config.TextColumn("Cos", width="small"),
                    },
                    key=df_key,
                )

    # ---- QUADRANT ②: Multi-CE Overlay Chromatogram (Top-Right) ----
    with top_right:
        with st.container(border=True, height=row1_h):
            if not ce_traces:
                st.error("当前上传的 mzML 文件中未找到匹配该事件前体离子的扫描通道。")
            else:
                if scored_peaks:
                    pid_options = [sp["peak_id"] for sp in scored_peaks]
                    cur_pid = cur.get("selected_peak_id")
                    if cur_pid not in pid_options:
                        cur_pid = pid_options[0]
                        cur["selected_peak_id"] = cur_pid

                    def _fmt_peak_pill(pid: int) -> str:
                        sp = next(x for x in scored_peaks if x["peak_id"] == pid)
                        star = "★" if pid == scored_peaks[0]["peak_id"] else ""
                        db_s = f" Cos:{sp['best_cosine']:.2f}" if ref_spectra else ""
                        mrm_s = " MRM" if sp["mrm_hits"] else ""
                        return f"{star}P{pid} {sp['apex_rt']:.2f}m{db_s}{mrm_s}"

                    pk_bar_l, pk_bar_m, pk_bar_r = st.columns([0.10, 0.72, 0.18], vertical_alignment="center")
                    with pk_bar_l:
                        st.markdown("<div class='ws-panel-title'>② 定峰</div>", unsafe_allow_html=True)
                    with pk_bar_m:
                        pk_seg_key = f"q2_peak_seg_{t_idx}"
                        st.session_state[pk_seg_key] = cur_pid
                        _segmented_cb(
                            "候选峰",
                            options=pid_options,
                            current_val=cur_pid,
                            format_func=_fmt_peak_pill,
                            key=pk_seg_key,
                            on_change=_cb_peak_change,
                            args=(t_idx, pk_seg_key),
                        )
                    with pk_bar_r:
                        if t.is_isomer_group:
                            st.markdown("<div class='ws-status-badge-right'><span class='ws-pill ws-pill-amber'>⚠ 异构体请核对</span></div>", unsafe_allow_html=True)
                        elif len(cands) > 1:
                            st.markdown(f"<div class='ws-status-badge-right'><span class='ws-pill ws-pill-amber'>⚠ {len(cands)}峰请核对</span></div>", unsafe_allow_html=True)
                        else:
                            st.markdown("<div class='ws-status-badge-right'><span class='ws-pill ws-pill-green'>单峰已锁</span></div>", unsafe_allow_html=True)

                r2_c0, r2_c1, r2_c2, r2_c3, r2_c4, r2_c5 = st.columns(
                    [0.10, 0.32, 0.055, 0.365, 0.055, 0.105], vertical_alignment="center"
                )
                with r2_c0:
                    st.markdown("<div class='ws-panel-title'>能量</div>", unsafe_allow_html=True)
                with r2_c1:
                    ce_seg_key = f"q2_ce_seg_{t_idx}"
                    st.session_state[ce_seg_key] = active_ce
                    _segmented_cb(
                        "碰撞能量",
                        options=sorted_ces,
                        current_val=active_ce,
                        format_func=lambda x: f"CE {x:g}",
                        key=ce_seg_key,
                        on_change=_cb_ce_change,
                        args=(t_idx, ce_seg_key, ce_key),
                    )

                scan_nums = [s.scan_num for s in all_ce_scans]
                pos_s = scan_nums.index(active_scan.scan_num) if (active_scan and active_scan.scan_num in scan_nums) else 0
                prev_sc_num = all_ce_scans[pos_s - 1].scan_num if (all_ce_scans and pos_s > 0) else None
                next_sc_num = all_ce_scans[pos_s + 1].scan_num if (all_ce_scans and pos_s < len(all_ce_scans) - 1) else None

                with r2_c2:
                    st.button(
                        ":material/chevron_left:",
                        key=f"q2_prev_sc_{t_idx}_{active_ce}",
                        disabled=(prev_sc_num is None),
                        use_container_width=True,
                        help="微调：前一张 Scan",
                        on_click=_cb_step_scan,
                        args=(t_idx, active_ce, prev_sc_num),
                    )
                with r2_c3:
                    if active_scan is not None:
                        st.markdown(
                            f"<div class='ws-scan-readout'><b>Scan #{active_scan.scan_num}</b> · {active_scan.rt_min:.3f}m · TIC {active_scan.tic:,.0f}</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown("<div class='ws-scan-readout'>无有效 Scan</div>", unsafe_allow_html=True)
                with r2_c4:
                    st.button(
                        ":material/chevron_right:",
                        key=f"q2_next_sc_{t_idx}_{active_ce}",
                        disabled=(next_sc_num is None),
                        use_container_width=True,
                        help="微调：后一张 Scan",
                        on_click=_cb_step_scan,
                        args=(t_idx, active_ce, next_sc_num),
                    )
                with r2_c5:
                    st.button(
                        ":material/vertical_align_top: 峰顶",
                        key=f"q2_reset_sc_{t_idx}_{active_ce}",
                        disabled=(active_ce not in cur["scan_overrides"]),
                        use_container_width=True,
                        help="复位至峰顶 Scan",
                        on_click=_cb_step_scan,
                        args=(t_idx, active_ce, None),
                    )

                chrom_fig = build_multice_chromatogram_fig(
                    ce_traces=ce_traces,
                    candidates=cands,
                    selected_peak_id=cur.get("selected_peak_id"),
                    active_scan_rt=active_scan.rt_min if active_scan else None,
                    ref_rt=t.ref_rt,
                    rt_start=t.rt_start,
                    rt_end=t.rt_end,
                    height=q2_fig_h,
                )
                st.plotly_chart(chrom_fig, use_container_width=True, config={"displayModeBar": False})

    # ==================================================================
    # BOTTOM ROW (pixel-locked equal height on BOTH Q3 and Q4 -> flush bottom border!)
    # ==================================================================
    bot_left, bot_right = st.columns([0.395, 0.605])

    # ---- QUADRANT ④: Compact 6-Column Fragment Editor (Bottom-Left) ----
    with bot_left:
        with st.container(border=True, height=row2_h):
            kept_cnt = sum(1 for r in cleaned_rows if r.keep)
            qh1, qh2, qh3 = st.columns([0.44, 0.30, 0.26], vertical_alignment="center")
            with qh1:
                st.markdown(
                    f"<div class='ws-panel-title'>④ 碎片微调 <span class='ws-pill ws-pill-blue'>{kept_cnt}/{len(cleaned_rows)} 峰</span></div>",
                    unsafe_allow_html=True,
                )
            with qh2:
                theo_cb_key = f"q3_theo_cb_{t_idx}_{active_ce}"
                if theo_cb_key not in st.session_state:
                    st.session_state[theo_cb_key] = local_theo_val
                st.checkbox(
                    "本谱理论m/z",
                    key=theo_cb_key,
                    on_change=_cb_theo_toggle,
                    args=(theo_cb_key, local_theo_key),
                    help="SOP 4.2：仅针对当前谱图将通过子式验证的碎片与母离子替换为理论精确 m/z",
                )
            with qh3:
                full_cols = st.checkbox("完整列", value=False, key="q3_full_cols", help="切换精简 6 列 / 完整 14 列诊断视图")

            prec_disp = t.theoretical_precursor_mz or t.method_precursor_mz
            qc_cls = "ws-pill-amber" if ("弱信号" in qc_msg or "饱和" in qc_msg) else "ws-pill-green"
            qc_short = f"BPI {active_scan.bpi:,.0f}" if active_scan is not None else "无信号"
            iso_chip = "<span class='ws-pill ws-pill-amber'>异构</span>" if t.is_isomer_group else ""
            mass_chip = "<span class='ws-pill ws-pill-red'>质量偏</span>" if not t.mass_check_ok else ""
            cas_chip = f"<span class='ws-pill ws-pill-slate'>CAS:{t.cas}</span>" if t.cas else "<span class='ws-pill ws-pill-amber'>无CAS</span>"
            cn_disp = t.cn_name or t.raw_method_name
            st.markdown(
                f"<div class='ws-meta-bar' title='{cn_disp} | {t.formula} | {prec_disp:.4f} {t.adduct}'>"
                f"<span class='ws-meta-name'>{cn_disp}</span>"
                f"<span class='ws-pill ws-pill-purple'>{t.formula or '无分子式'}</span>"
                f"<span class='ws-pill ws-pill-slate'>{prec_disp:.4f} {t.adduct}</span>"
                f"{cas_chip}"
                f"<span class='ws-pill {qc_cls}'>{qc_short}</span>"
                f"{iso_chip}{mass_chip}"
                f"</div>",
                unsafe_allow_html=True,
            )

            if cleaned_rows and active_scan is not None:
                if full_cols:
                    df_peaks = cleaned_rows_to_dataframe(cleaned_rows)
                    col_cfg = {
                        "入库": st.column_config.CheckboxColumn("入库", width="small"),
                        "实测 m/z": st.column_config.NumberColumn(format="%.4f"),
                        "理论 m/z": st.column_config.NumberColumn(format="%.4f"),
                        "导出 m/z": st.column_config.NumberColumn(format="%.4f"),
                        "相对强度(%)": st.column_config.NumberColumn(format="%.1f%%"),
                    }
                else:
                    df_peaks = cleaned_rows_to_compact_dataframe(cleaned_rows)
                    col_cfg = {
                        "入库": st.column_config.CheckboxColumn("入库", width="small"),
                        "m/z": st.column_config.NumberColumn("m/z", width="small", format="%.4f"),
                        "强度%": st.column_config.NumberColumn("强度%", width="small", format="%.1f"),
                        "库/M": st.column_config.TextColumn("库", width="small"),
                        "子分子式": st.column_config.TextColumn("子分子式", width="small"),
                        "标签": st.column_config.TextColumn("标签", width="small"),
                    }

                ed_key = f"q3_ed_{t_idx}_{active_ce}_{active_scan.scan_num}_{local_theo_val}_{full_cols}_v{st.session_state['editor_ver']}"
                measured_mzs_snap = [r.measured_mz for r in cleaned_rows]
                st.data_editor(
                    df_peaks,
                    use_container_width=True,
                    hide_index=True,
                    height=q3_tbl_h,
                    disabled=[c for c in df_peaks.columns if c != "入库"],
                    column_config=col_cfg,
                    key=ed_key,
                    on_change=_cb_peaks_edited,
                    args=(ed_key, t_idx, active_ce, active_scan.scan_num, measured_mzs_snap),
                )
            else:
                st.caption("当前 CE 选定位置无有效碎片峰。")

    # ---- QUADRANT ③: Measured vs Public DB Mirror Plot (Bottom-Right) ----
    with bot_right:
        with st.container(border=True, height=row2_h):
            mc0, mc1, mc2, mc3, mc4 = st.columns([0.10, 0.48, 0.14, 0.14, 0.14], vertical_alignment="center")
            with mc0:
                st.markdown("<div class='ws-panel-title'>③ 镜像</div>", unsafe_allow_html=True)
            ranked_refs = rank_reference_spectra_for_ce(active_scan, ref_spectra, active_ce) if (active_scan and active_ce is not None) else []
            selected_sim = None

            with mc1:
                if ranked_refs:
                    ref_idx_opt = list(range(len(ranked_refs)))
                    saved_ri = cur.get("ref_idx_override", {}).get(active_ce, 0)
                    if saved_ri >= len(ranked_refs):
                        saved_ri = 0
                    chosen_ri = st.selectbox(
                        "参考谱",
                        options=ref_idx_opt,
                        index=saved_ri,
                        format_func=lambda k: (
                            f"{ranked_refs[k].ref_spectrum.source} | {ranked_refs[k].ref_spectrum.accession} "
                            f"| CE:{ranked_refs[k].ref_spectrum.collision_energy_str or '?'} "
                            f"| Cos:{ranked_refs[k].cosine:.3f}/Ent:{ranked_refs[k].entropy:.3f} ({ranked_refs[k].matched_peaks}峰)"
                        ),
                        label_visibility="collapsed",
                        key=f"q4_ref_sel_{t_idx}_{active_ce}",
                    )
                    cur.setdefault("ref_idx_override", {})[active_ce] = chosen_ri
                    selected_sim = ranked_refs[chosen_ri]
                else:
                    st.markdown(
                        "<div class='ws-scan-readout' style='justify-content:flex-start;color:#64748B;'>暂无公库参考谱 · 已启用子分子式与 MRM 辅助校验</div>",
                        unsafe_allow_html=True,
                    )

            with mc2:
                show_dropped = st.checkbox("显示杂峰", value=True, key=f"q4_drop_{t_idx}")

            with mc3:
                st.button(
                    ":material/refresh: 刷新公库",
                    key=f"q4_refresh_{t_idx}",
                    use_container_width=True,
                    help="强制重新联网查询本化合物 PubChem 与 MassBank/MoNA",
                    on_click=_cb_refresh_single_db,
                    args=(t_idx,),
                )

            with mc4:
                st.link_button(":material/open_in_new: mzCloud", build_mzcloud_url(t.en_name, t.inchikey), use_container_width=True)

            mirror_fig = build_mirror_plot_fig(
                cleaned_rows=cleaned_rows,
                ref_spectrum=selected_sim.ref_spectrum if selected_sim else None,
                cosine=selected_sim.cosine if selected_sim else 0.0,
                entropy=selected_sim.entropy if selected_sim else 0.0,
                show_dropped=show_dropped,
                mrm_q3_quant=t.mrm_q3_quant,
                mrm_q3_qual=t.mrm_q3_qual,
                precursor_mz=t.theoretical_precursor_mz or t.method_precursor_mz,
                ce=active_ce or 0.0,
                height=q4_fig_h,
            )
            st.plotly_chart(mirror_fig, use_container_width=True, config={"displayModeBar": "hover"})


# ==============================================================================
# Entrypoint
# ==============================================================================
def main() -> None:
    init_state()
    workstation_mode = bool(st.session_state["data_ready"] and st.session_state["targets"])
    inject_workstation_css(workstation_mode=workstation_mode)
    render_top_toolbar()

    if not workstation_mode:
        st.markdown(
            """
            <div class="ws-hero">
                <div class="ws-hero-title">岛津 LC/Q-TOF 高分辨 MS/MS 自动建库工作台</div>
                <div class="ws-hero-sub">
                    上传同一混标的多碰撞能量（多 CE）<code>.mzML / .mzML.gz</code> 与 LabSolutions 方法表，一键完成跨针 RT 锚定、PubChem 元数据补全、MassBank/MoNA 镜像对比与岛津 SOP 四层除杂，解析后自动进入仿 LabSolutions Insight 单屏四宫格工作台。
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            render_import_panel(in_dialog=False)

        st.markdown(
            """
            <div class="ws-step-grid">
                <div class="ws-step-card">
                    <span class="ws-step-num">STEP 1</span>
                    <div class="ws-step-t">多 CE 批量流式解析</div>
                    <div class="ws-step-d">支持一次拖入 CE10/20/35/45 多个 <code>.mzML.gz</code>，共享 1 份方法表，各 CE 独立建库不融合。</div>
                </div>
                <div class="ws-step-card">
                    <span class="ws-step-num">STEP 2</span>
                    <div class="ws-step-t">公库镜像对比定峰</div>
                    <div class="ws-step-d">4 线程并发拉取 MassBank / MoNA 标准谱，余弦 + 谱熵打分自动区分多峰与同分异构体。</div>
                </div>
                <div class="ws-step-card">
                    <span class="ws-step-num">STEP 3</span>
                    <div class="ws-step-t">SOP 除杂 + 白名单捞回</div>
                    <div class="ws-step-d">内置岛津 SOP 5% 响应阈值与子分子式验证，命中公库或原 MRM 子离子的弱峰自动优先捞回。</div>
                </div>
                <div class="ws-step-card">
                    <span class="ws-step-num">STEP 4</span>
                    <div class="ws-step-t">一键导出岛津库 CSV</div>
                    <div class="ws-step-d">严格复刻 37 列固定表头与 10⁷ 归一化格式，自动关联固定 <code>.mol</code> 路径或打包 ZIP 导入工作站。</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        render_four_quadrant_workstation()


if __name__ == "__main__":
    main()
