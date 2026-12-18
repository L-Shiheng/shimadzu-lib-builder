"""MS/MS spectral similarity, multi-CE peak ranking, and 4-layer SOP + Public-DB whitelist cleaner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.chemistry import find_valid_subformulas
from core.mzml_parser import CandidatePeak, ScanRecord
from core.public_db import ReferenceSpectrum


@dataclass
class CleaningConfig:
    ppm_tol: float = 10.0
    min_da_tol: float = 0.005
    mrm_q3_tol_da: float = 0.15
    precursor_upper_margin_da: float = 0.05
    min_abs_intensity: float = 100.0
    main_rel_threshold_pct: float = 5.0  # Shimadzu SOP 4.2 default: 5% (>= 500,000 / 10,000,000)
    rescue_min_rel_pct: float = 0.5  # Lower floor for Public-DB / MRM whitelist rescue
    min_peaks_floor: int = 4  # SOP fallback if <4 peaks pass 5%
    protect_precursor: bool = True
    auto_drop_unassigned_high: bool = True  # Drop high-intensity peaks that match neither DB nor valid subformula
    replace_with_theoretical_mz: bool = False  # SOP 4.2 optional theoretical m/z replacement


@dataclass
class CleanedPeakRow:
    keep: bool
    measured_mz: float
    theoretical_mz: Optional[float]
    output_mz: float
    raw_intensity: float
    rel_pct_raw: float
    norm_intensity_1e7: int
    pub_matched: bool
    pub_ref_mz: Optional[float]
    pub_err_ppm: Optional[float]
    mrm_matched: bool
    is_precursor: bool
    subformula: str
    subformula_err_ppm: Optional[float]
    tag: str
    reason: str


@dataclass
class SimilarityResult:
    cosine: float
    entropy: float
    matched_peaks: int
    ref_spectrum: Optional[ReferenceSpectrum] = None
    matched_pairs: List[Tuple[int, int]] = field(default_factory=list)


def _match_peak_arrays(
    q_mzs: np.ndarray,
    q_ints: np.ndarray,
    r_mzs: np.ndarray,
    r_ints: np.ndarray,
    ppm_tol: float = 15.0,
    min_da_tol: float = 0.008,
) -> List[Tuple[int, int]]:
    """Greedy one-to-one high-res peak matching between query and reference spectra."""
    if len(q_mzs) == 0 or len(r_mzs) == 0:
        return []
    candidates: List[Tuple[float, int, int]] = []
    for qi, qm in enumerate(q_mzs):
        tol = max(qm * ppm_tol * 1e-6, min_da_tol)
        diffs = np.abs(r_mzs - qm)
        ri = int(np.argmin(diffs))
        if diffs[ri] <= tol:
            candidates.append((float(diffs[ri]), qi, ri))
    candidates.sort(key=lambda x: x[0])
    used_q = set()
    used_r = set()
    pairs: List[Tuple[int, int]] = []
    for _, qi, ri in candidates:
        if qi not in used_q and ri not in used_r:
            used_q.add(qi)
            used_r.add(ri)
            pairs.append((qi, ri))
    return pairs


def compute_spectral_similarity(
    q_mzs: np.ndarray,
    q_ints: np.ndarray,
    ref: ReferenceSpectrum,
    ppm_tol: float = 15.0,
    min_da_tol: float = 0.008,
) -> SimilarityResult:
    """Compute Cosine similarity and Unweighted Spectral Entropy similarity (Li et al., Nature Methods 2021)."""
    if len(q_mzs) == 0 or len(ref.mzs) == 0:
        return SimilarityResult(0.0, 0.0, 0, ref, [])

    # Normalize query & ref to unit sum for entropy and L2 for cosine
    q_w = np.sqrt(np.maximum(q_ints, 0.0))
    r_w = np.sqrt(np.maximum(ref.intensities, 0.0))
    pairs = _match_peak_arrays(q_mzs, q_ints, ref.mzs, ref.intensities, ppm_tol=ppm_tol, min_da_tol=min_da_tol)

    if not pairs:
        return SimilarityResult(0.0, 0.0, 0, ref, [])

    # Cosine (square-root weighted, standard for HRMS MS/MS)
    dot = sum(float(q_w[qi] * r_w[ri]) for qi, ri in pairs)
    denom = float(np.linalg.norm(q_w) * np.linalg.norm(r_w))
    cosine = float(dot / denom) if denom > 0 else 0.0

    # Spectral Entropy Similarity
    q_p = np.maximum(q_ints, 0.0)
    r_p = np.maximum(ref.intensities, 0.0)
    q_p = q_p / float(np.sum(q_p)) if float(np.sum(q_p)) > 0 else q_p
    r_p = r_p / float(np.sum(r_p)) if float(np.sum(r_p)) > 0 else r_p

    def _entropy(probs: np.ndarray) -> float:
        p = probs[probs > 0]
        return float(-np.sum(p * np.log(p))) if len(p) > 0 else 0.0

    s_q = _entropy(q_p)
    s_r = _entropy(r_p)

    # Build merged probability distribution (0.5 * q + 0.5 * r)
    matched_q = {qi for qi, _ in pairs}
    matched_r = {ri for _, ri in pairs}
    merged_probs: List[float] = []
    for qi, ri in pairs:
        merged_probs.append(0.5 * (float(q_p[qi]) + float(r_p[ri])))
    for qi in range(len(q_p)):
        if qi not in matched_q:
            merged_probs.append(0.5 * float(q_p[qi]))
    for ri in range(len(r_p)):
        if ri not in matched_r:
            merged_probs.append(0.5 * float(r_p[ri]))
    s_qr = _entropy(np.asarray(merged_probs, dtype=np.float64))
    ent_sim = max(0.0, min(1.0, 1.0 - (2.0 * s_qr - s_q - s_r) / np.log(4.0)))

    return SimilarityResult(
        cosine=round(cosine, 4),
        entropy=round(ent_sim, 4),
        matched_peaks=len(pairs),
        ref_spectrum=ref,
        matched_pairs=pairs,
    )


def rank_reference_spectra_for_ce(
    scan: Optional[ScanRecord],
    ref_spectra: List[ReferenceSpectrum],
    target_ce: float,
) -> List[SimilarityResult]:
    """Score and sort all public reference spectra for a given scan & CE."""
    if scan is None or not ref_spectra:
        return []
    scored: List[SimilarityResult] = []
    for ref in ref_spectra:
        sim = compute_spectral_similarity(scan.mzs, scan.intensities, ref)
        scored.append(sim)

    def _sort_key(sr: SimilarityResult):
        ce_pen = abs((sr.ref_spectrum.collision_energy_val or target_ce) - target_ce) / 100.0 if sr.ref_spectrum else 1.0
        is_hram = 1 if (sr.ref_spectrum and any(k in sr.ref_spectrum.instrument_type.upper() for k in ("TOF", "ORBITRAP", "FT", "HR"))) else 0
        combined = 0.55 * sr.cosine + 0.45 * sr.entropy - 0.05 * min(ce_pen, 1.0) + 0.02 * is_hram
        return combined

    scored.sort(key=_sort_key, reverse=True)
    return scored


def score_candidate_peaks(
    candidates: List[CandidatePeak],
    ref_spectra: List[ReferenceSpectrum],
    theoretical_precursor_mz: Optional[float],
    ref_rt: Optional[float],
    mrm_q3_quant: Optional[float],
    mrm_q3_qual: Optional[float],
) -> List[Dict]:
    """
    Score each chromatographic candidate peak across all CEs using:
    1) Public MS/MS spectral similarity (Cosine + Entropy)
    2) Known MRM Q3 fragment hit check (from Master Table)
    3) Reference RT proximity (from Master Table)
    4) Low-CE precursor ion survival (physics check when DB unavailable)
    """
    results: List[Dict] = []
    for cand in candidates:
        ce_sims: Dict[float, SimilarityResult] = {}
        best_cos = 0.0
        best_ent = 0.0
        mrm_hits = set()
        low_ce_prec_seen = False

        sorted_ces = sorted(cand.ce_scan_map.keys())
        lowest_ce = sorted_ces[0] if sorted_ces else None

        for ce, scan in cand.ce_scan_map.items():
            if scan is None:
                continue
            # Public DB match
            if ref_spectra:
                ranked = rank_reference_spectra_for_ce(scan, ref_spectra, ce)
                if ranked:
                    ce_sims[ce] = ranked[0]
                    best_cos = max(best_cos, ranked[0].cosine)
                    best_ent = max(best_ent, ranked[0].entropy)
            # MRM Q3 hits
            for label, q3 in [("定量Q3", mrm_q3_quant), ("定性Q3", mrm_q3_qual)]:
                if q3 is not None and len(scan.mzs) > 0:
                    if float(np.min(np.abs(scan.mzs - q3))) <= 0.15:
                        mrm_hits.add(label)
            # Low CE precursor check
            if ce == lowest_ce and theoretical_precursor_mz is not None and len(scan.mzs) > 0:
                if float(np.min(np.abs(scan.mzs - theoretical_precursor_mz))) <= 0.01:
                    low_ce_prec_seen = True

        # Reference RT score (0..1)
        rt_diff = abs(cand.apex_rt - ref_rt) if ref_rt is not None else None
        rt_score = max(0.0, 1.0 - (rt_diff / 1.5)) if rt_diff is not None else 0.0

        # Composite score
        db_score = 0.55 * best_cos + 0.45 * best_ent
        mrm_score = 0.5 * len(mrm_hits)  # 0, 0.5, or 1.0
        if ref_spectra and db_score > 0:
            total_score = 0.65 * db_score + 0.20 * mrm_score + 0.15 * rt_score
        else:
            # No public DB hit: rely on MRM Q3 + Ref RT + low-CE precursor + TIC prominence
            total_score = 0.45 * mrm_score + 0.35 * rt_score + (0.20 if low_ce_prec_seen else 0.0)

        results.append(
            {
                "peak_id": cand.peak_id,
                "candidate": cand,
                "apex_rt": cand.apex_rt,
                "max_tic": cand.max_tic,
                "max_bpi": cand.max_bpi,
                "best_cosine": best_cos,
                "best_entropy": best_ent,
                "mrm_hits": sorted(mrm_hits),
                "rt_diff": rt_diff,
                "low_ce_prec_seen": low_ce_prec_seen,
                "total_score": round(total_score, 4),
                "ce_sims": ce_sims,
            }
        )

    # Fallback tie-breaker by TIC if scores are identical (e.g. no DB, no Ref RT, no MRM)
    results.sort(key=lambda d: (d["total_score"], d["max_tic"]), reverse=True)
    return results


def clean_spectrum_four_layer(
    scan: ScanRecord,
    parent_formula: str,
    adduct: str,
    polarity: str,
    theoretical_precursor_mz: Optional[float],
    ref_spectra: List[ReferenceSpectrum],
    mrm_q3_quant: Optional[float] = None,
    mrm_q3_qual: Optional[float] = None,
    cfg: Optional[CleaningConfig] = None,
) -> Tuple[List[CleanedPeakRow], str]:
    """
    Execute the 4-layer SOP + Public-DB Whitelist spectrum cleaning pipeline.
    Returns (cleaned_peak_rows, qc_status_string).
    """
    cfg = cfg or CleaningConfig()
    if scan is None or len(scan.mzs) == 0:
        return [], "无有效谱图"

    prec_mz = theoretical_precursor_mz or scan.precursor_mz
    raw_bpi = float(np.max(scan.intensities)) if len(scan.intensities) > 0 else 0.0

    # SOP Section 3.4 BPI QC hint
    if raw_bpi < 800:
        qc_msg = f"弱信号预警 (BPI={raw_bpi:.0f}，SOP建议适当提高浓度/进样量)"
    elif raw_bpi > 40000:
        qc_msg = f"高响应/疑似饱和提示 (BPI={raw_bpi:.0f}，SOP建议核查峰形与质量精度)"
    else:
        qc_msg = f"响应良好 (BPI={raw_bpi:.0f})"

    # Aggregate unique reference fragment m/z pool across ALL matching public spectra of this compound
    # (Prioritize fragments confirmed in public DB even if they are low intensity at this CE)
    ref_mz_pool: List[float] = []
    for rsp in ref_spectra:
        for rm, ri in zip(rsp.mzs, rsp.intensities):
            if ri >= 1.0:  # ignore trace noise <1% inside public DB
                ref_mz_pool.append(float(rm))
    ref_mz_arr = np.asarray(ref_mz_pool, dtype=np.float64) if ref_mz_pool else np.array([], dtype=np.float64)

    # First-pass base peak among peaks within valid mass boundary
    valid_bound_mask = scan.mzs <= (prec_mz + cfg.precursor_upper_margin_da)
    base_for_pct = float(np.max(scan.intensities[valid_bound_mask])) if np.any(valid_bound_mask) else raw_bpi
    if base_for_pct <= 0:
        base_for_pct = 1.0

    rows: List[CleanedPeakRow] = []
    for mz_val, raw_int in zip(scan.mzs, scan.intensities):
        mz = float(mz_val)
        inten = float(raw_int)
        rel_pct = (inten / base_for_pct) * 100.0
        tol_da = max(mz * cfg.ppm_tol * 1e-6, cfg.min_da_tol)

        # Layer 1: hard mass boundary & baseline noise
        if mz > prec_mz + cfg.precursor_upper_margin_da:
            rows.append(
                CleanedPeakRow(
                    keep=False,
                    measured_mz=mz,
                    theoretical_mz=None,
                    output_mz=mz,
                    raw_intensity=inten,
                    rel_pct_raw=rel_pct,
                    norm_intensity_1e7=0,
                    pub_matched=False,
                    pub_ref_mz=None,
                    pub_err_ppm=None,
                    mrm_matched=False,
                    is_precursor=False,
                    subformula="",
                    subformula_err_ppm=None,
                    tag="超母离子上限",
                    reason=f"m/z 高于理论母离子+{cfg.precursor_upper_margin_da:.2f} Da",
                )
            )
            continue

        if inten < cfg.min_abs_intensity:
            rows.append(
                CleanedPeakRow(
                    keep=False,
                    measured_mz=mz,
                    theoretical_mz=None,
                    output_mz=mz,
                    raw_intensity=inten,
                    rel_pct_raw=rel_pct,
                    norm_intensity_1e7=0,
                    pub_matched=False,
                    pub_ref_mz=None,
                    pub_err_ppm=None,
                    mrm_matched=False,
                    is_precursor=False,
                    subformula="",
                    subformula_err_ppm=None,
                    tag="低绝对底噪",
                    reason=f"原始响应 {inten:.0f} < {cfg.min_abs_intensity:.0f}",
                )
            )
            continue

        # Check precursor match
        is_prec = abs(mz - prec_mz) <= max(prec_mz * cfg.ppm_tol * 1e-6, cfg.min_da_tol)

        # Check Public DB whitelist match
        pub_matched = False
        pub_ref_mz: Optional[float] = None
        pub_err_ppm: Optional[float] = None
        if len(ref_mz_arr) > 0:
            diffs = np.abs(ref_mz_arr - mz)
            best_i = int(np.argmin(diffs))
            if diffs[best_i] <= tol_da:
                pub_matched = True
                pub_ref_mz = float(ref_mz_arr[best_i])
                pub_err_ppm = ((mz - pub_ref_mz) / pub_ref_mz) * 1e6

        # Check Master MRM Q3 whitelist match
        mrm_matched = False
        for q3 in (mrm_q3_quant, mrm_q3_qual):
            if q3 is not None and abs(mz - q3) <= cfg.mrm_q3_tol_da:
                mrm_matched = True
                break

        # Layer 3: Subformula validation
        sub_formula = ""
        sub_theo_mz: Optional[float] = None
        sub_err_ppm: Optional[float] = None
        if is_prec and theoretical_precursor_mz is not None:
            sub_formula = f"{parent_formula} {adduct}" if parent_formula else adduct
            sub_theo_mz = theoretical_precursor_mz
            sub_err_ppm = ((mz - theoretical_precursor_mz) / theoretical_precursor_mz) * 1e6
        elif parent_formula:
            sub_hits = find_valid_subformulas(
                fragment_mz=mz,
                parent_formula=parent_formula,
                adduct=adduct,
                polarity=polarity,
                ppm_tol=cfg.ppm_tol,
                min_da_tol=cfg.min_da_tol,
                max_hits=3,
            )
            if sub_hits:
                sub_formula = sub_hits[0].formula
                sub_theo_mz = sub_hits[0].theoretical_mz
                sub_err_ppm = sub_hits[0].error_ppm

        # Layer 2 + Layer 3 Retention Decision
        keep = False
        tag = ""
        reason = ""

        if is_prec and cfg.protect_precursor:
            keep = True
            tag = "母离子保留"
            reason = "SOP 4.2 残留母离子保护"
        elif (pub_matched or mrm_matched) and rel_pct >= cfg.rescue_min_rel_pct:
            keep = True
            if pub_matched and mrm_matched:
                tag = "公库+MRM命中" if rel_pct >= cfg.main_rel_threshold_pct else "公库+MRM低响应捞回"
            elif pub_matched:
                tag = "公库命中" if rel_pct >= cfg.main_rel_threshold_pct else "公库低响应捞回"
            else:
                tag = "MRM子离子命中" if rel_pct >= cfg.main_rel_threshold_pct else "MRM低响应捞回"
            reason = "命中公共库/已知MRM特征碎片白名单"
        elif rel_pct >= cfg.main_rel_threshold_pct:
            if sub_formula or not parent_formula:
                keep = True
                tag = "SOP高响应+子式验证" if sub_formula else "SOP高响应"
                reason = f"相对响应 ≥ {cfg.main_rel_threshold_pct:.1f}% 且通过子分子式校验"
            else:
                keep = not cfg.auto_drop_unassigned_high
                tag = "无合法子式(疑似杂峰)"
                reason = "响应≥阈值但未命中公库且无合法子分子式(疑似共流出/振铃)"
        else:
            keep = False
            tag = "低于SOP响应阈值"
            reason = f"相对响应 {rel_pct:.2f}% < {cfg.main_rel_threshold_pct:.1f}% 且未命中公库"

        out_mz = (sub_theo_mz if (cfg.replace_with_theoretical_mz and sub_theo_mz is not None) else mz)

        rows.append(
            CleanedPeakRow(
                keep=keep,
                measured_mz=mz,
                theoretical_mz=sub_theo_mz,
                output_mz=out_mz,
                raw_intensity=inten,
                rel_pct_raw=rel_pct,
                norm_intensity_1e7=0,
                pub_matched=pub_matched,
                pub_ref_mz=pub_ref_mz,
                pub_err_ppm=pub_err_ppm,
                mrm_matched=mrm_matched,
                is_precursor=is_prec,
                subformula=sub_formula,
                subformula_err_ppm=sub_err_ppm,
                tag=tag,
                reason=reason,
            )
        )

    # SOP 4.2 Floor: if kept peaks < min_peaks_floor, backfill highest-intensity valid-bound peaks (preferring subformula-valid)
    kept_count = sum(1 for r in rows if r.keep)
    if kept_count < cfg.min_peaks_floor:
        backfill_pool = [
            r for r in rows
            if not r.keep and r.tag in ("低于SOP响应阈值",)
        ]
        backfill_pool.sort(key=lambda r: (bool(r.subformula), r.raw_intensity), reverse=True)
        for r in backfill_pool:
            if kept_count >= cfg.min_peaks_floor:
                break
            r.keep = True
            r.tag = "SOP少峰保底补入"
            r.reason = f"保留峰数不足 {cfg.min_peaks_floor} 个，按SOP放宽阈值补入"
            kept_count += 1

    # Layer 4: Renormalize kept peaks to 10,000,000
    rows = renormalize_cleaned_rows(rows, replace_theoretical=cfg.replace_with_theoretical_mz)
    return rows, qc_msg


def renormalize_cleaned_rows(
    rows: List[CleanedPeakRow],
    replace_theoretical: bool = False,
) -> List[CleanedPeakRow]:
    """Recalculate output_mz and normalize kept intensities to base peak = 10,000,000."""
    kept_ints = [r.raw_intensity for r in rows if r.keep]
    max_kept = max(kept_ints) if kept_ints else 0.0
    for r in rows:
        r.output_mz = r.theoretical_mz if (replace_theoretical and r.theoretical_mz is not None) else r.measured_mz
        if r.keep and max_kept > 0:
            r.norm_intensity_1e7 = int(round((r.raw_intensity / max_kept) * 10_000_000))
        else:
            r.norm_intensity_1e7 = 0
    rows.sort(key=lambda r: r.output_mz)
    return rows


def cleaned_rows_to_dataframe(rows: List[CleanedPeakRow]) -> pd.DataFrame:
    """Convert CleanedPeakRow list to an editable DataFrame for Streamlit st.data_editor."""
    data = []
    for r in rows:
        data.append(
            {
                "入库": r.keep,
                "实测 m/z": round(r.measured_mz, 6),
                "理论 m/z": round(r.theoretical_mz, 6) if r.theoretical_mz is not None else None,
                "导出 m/z": round(r.output_mz, 6),
                "原始响应": int(round(r.raw_intensity)),
                "相对强度(%)": round(r.rel_pct_raw, 2),
                "归一化(1e7)": r.norm_intensity_1e7,
                "公库命中": "★" if r.pub_matched else "",
                "公库Δppm": round(r.pub_err_ppm, 2) if r.pub_err_ppm is not None else None,
                "MRM命中": "✓" if r.mrm_matched else "",
                "预测子分子式": r.subformula,
                "子式Δppm": round(r.subformula_err_ppm, 2) if r.subformula_err_ppm is not None else None,
                "判定标签": r.tag,
                "说明": r.reason,
            }
        )
    return pd.DataFrame(data)


_SHORT_TAG_MAP = {
    "公库+MRM命中": "公库+MRM",
    "公库+MRM低响应捞回": "★公库+MRM捞回",
    "公库命中": "公库命中",
    "公库低响应捞回": "★公库捞回",
    "MRM子离子命中": "MRM命中",
    "MRM低响应捞回": "★MRM捞回",
    "母离子保留": "母离子",
    "SOP高响应+子式验证": "SOP验证",
    "SOP高响应": "SOP高响应",
    "SOP少峰保底补入": "少峰保底",
    "无合法子式(疑似杂峰)": "杂峰剔除",
    "低于SOP响应阈值": "低阈值",
    "超母离子上限": "超母离子",
    "低绝对底噪": "底噪",
    "人工勾选入库": "人工勾",
    "人工取消剔除": "人工剔",
}


def cleaned_rows_to_compact_dataframe(rows: List[CleanedPeakRow]) -> pd.DataFrame:
    """
    Convert CleanedPeakRow list to a crisp 6-column DataFrame sized for the 524px
    bottom-left workstation panel (zero horizontal scrolling on 1920x1200 @ 125%).
    """
    data = []
    for r in rows:
        if r.is_precursor:
            src_flag = "母"
        elif r.pub_matched and r.mrm_matched:
            src_flag = "★M"
        elif r.pub_matched:
            src_flag = "★"
        elif r.mrm_matched:
            src_flag = "M"
        else:
            src_flag = ""
        data.append(
            {
                "入库": r.keep,
                "m/z": round(r.output_mz, 4),
                "强度%": round(r.rel_pct_raw, 1),
                "库/M": src_flag,
                "子分子式": r.subformula or "—",
                "标签": _SHORT_TAG_MAP.get(r.tag, r.tag),
            }
        )
    return pd.DataFrame(data)
