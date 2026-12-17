"""Interactive Plotly charts: Multi-CE overlay chromatogram & Measured vs Public DB Mirror Plot."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import plotly.graph_objects as go

from core.mzml_parser import CandidatePeak, PrecursorTrace
from core.public_db import ReferenceSpectrum
from core.spectrum_cleaner import CleanedPeakRow

CE_COLORS = ["#1F4E78", "#2E8B57", "#D97706", "#B91C1C", "#7C3AED", "#0E7490"]


def build_multice_chromatogram_fig(
    ce_traces: Dict[float, PrecursorTrace],
    candidates: List[CandidatePeak],
    selected_peak_id: Optional[int],
    active_scan_rt: Optional[float] = None,
    ref_rt: Optional[float] = None,
    rt_start: Optional[float] = None,
    rt_end: Optional[float] = None,
) -> go.Figure:
    """Plot overlaid TIC chromatograms across all uploaded CEs with candidate peaks and Ref RT markers."""
    fig = go.Figure()

    for idx, (ce, tr) in enumerate(sorted(ce_traces.items())):
        if len(tr.rt_array) == 0:
            continue
        mask = np.ones(len(tr.rt_array), dtype=bool)
        if rt_start is not None:
            mask &= tr.rt_array >= rt_start - 0.1
        if rt_end is not None:
            mask &= tr.rt_array <= rt_end + 0.1
        rts = tr.rt_array[mask]
        tics = tr.tic_array[mask]
        color = CE_COLORS[idx % len(CE_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=rts,
                y=tics,
                mode="lines",
                name=f"CE {ce:g} eV",
                line=dict(color=color, width=1.8),
                hovertemplate="CE %{fullData.name}<br>RT: %{x:.3f} min<br>TIC: %{y:,.0f}<extra></extra>",
            )
        )

    # Reference RT dashed line from Master Table
    if ref_rt is not None:
        fig.add_vline(
            x=ref_rt,
            line_dash="dot",
            line_color="#64748B",
            line_width=1.5,
            annotation_text=f"总表参考RT {ref_rt:.2f}m",
            annotation_position="top right",
            annotation_font=dict(size=11, color="#475569"),
        )

    # Candidate peak apex markers
    for cand in candidates:
        is_sel = cand.peak_id == selected_peak_id
        fig.add_trace(
            go.Scatter(
                x=[cand.apex_rt],
                y=[cand.max_tic],
                mode="markers+text",
                name=f"Peak {cand.peak_id}",
                text=[f"★P{cand.peak_id}" if is_sel else f"P{cand.peak_id}"],
                textposition="top center",
                marker=dict(
                    size=11 if is_sel else 8,
                    color="#DC2626" if is_sel else "#94A3B8",
                    symbol="triangle-down",
                ),
                showlegend=False,
                hovertemplate=f"Peak {cand.peak_id}<br>Apex RT: {cand.apex_rt:.3f} min<br>Max TIC: {cand.max_tic:,.0f}<extra></extra>",
            )
        )

    # Active Scan cursor
    if active_scan_rt is not None:
        fig.add_vline(
            x=active_scan_rt,
            line_dash="solid",
            line_color="rgba(220, 38, 38, 0.55)",
            line_width=1.5,
        )

    fig.update_layout(
        title=dict(text="多 CE 叠加 TIC 色谱图与候选峰定位", font=dict(size=14)),
        xaxis_title="保留时间 RT (min)",
        yaxis_title="TIC 强度",
        height=320,
        margin=dict(l=45, r=15, t=42, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        template="plotly_white",
        hovermode="x unified",
    )
    return fig


def _add_stick_trace(
    fig: go.Figure,
    mzs: List[float],
    ys: List[float],
    hover_texts: List[str],
    name: str,
    color: str,
    width: float = 2.0,
    dash: str = "solid",
    annotate_top: int = 0,
    top_sign: int = 1,
    star_indices: Optional[set] = None,
) -> None:
    if not mzs:
        return
    xs: List[Optional[float]] = []
    y_seg: List[Optional[float]] = []
    for m, y in zip(mzs, ys):
        xs.extend([m, m, None])
        y_seg.extend([0.0, y, None])

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=y_seg,
            mode="lines",
            name=name,
            line=dict(color=color, width=width, dash=dash),
            hoverinfo="skip",
        )
    )
    # Invisible/small markers at peak tips for crisp hover + optional m/z labels
    labels = [""] * len(mzs)
    if annotate_top > 0:
        order = np.argsort([abs(v) for v in ys])[::-1][:annotate_top]
        for idx in order:
            star = "★" if (star_indices and idx in star_indices) else ""
            labels[idx] = f"{star}{mzs[idx]:.4f}"

    fig.add_trace(
        go.Scatter(
            x=mzs,
            y=ys,
            mode="markers+text" if annotate_top > 0 else "markers",
            text=labels if annotate_top > 0 else None,
            textposition="top center" if top_sign > 0 else "bottom center",
            textfont=dict(size=10, color=color),
            marker=dict(size=5, color=color, opacity=0.85),
            showlegend=False,
            hovertext=hover_texts,
            hoverinfo="text",
        )
    )


def build_mirror_plot_fig(
    cleaned_rows: List[CleanedPeakRow],
    ref_spectrum: Optional[ReferenceSpectrum],
    cosine: float = 0.0,
    entropy: float = 0.0,
    show_dropped: bool = True,
    mrm_q3_quant: Optional[float] = None,
    mrm_q3_qual: Optional[float] = None,
    precursor_mz: Optional[float] = None,
    ce: float = 0.0,
) -> go.Figure:
    """
    Build interactive Mirror Plot:
      Top (+0..+100%): Measured MS/MS peaks color-coded by cleaning tag (DB-matched, rescued, precursor, SOP-kept, dropped).
      Bottom (-0..-100%): Public Reference MS/MS spectrum (matched in orange, unmatched in gray), or MRM Q3 reference bars if no DB spectrum.
    """
    fig = go.Figure()

    # Compute display scaling for top (measured) peaks
    kept_max = max((r.raw_intensity for r in cleaned_rows if r.keep), default=0.0)
    all_max = max((r.raw_intensity for r in cleaned_rows), default=1.0)
    scale_denom = kept_max if kept_max > 0 else (all_max if all_max > 0 else 1.0)

    # Categorize measured peaks
    db_mzs, db_ys, db_h, db_stars = [], [], [], set()
    prec_mzs, prec_ys, prec_h = [], [], []
    sop_mzs, sop_ys, sop_h = [], [], []
    drop_mzs, drop_ys, drop_h = [], [], []

    for r in cleaned_rows:
        y_pct = min((r.raw_intensity / scale_denom) * 100.0, 105.0)
        hover = (
            f"<b>实测 m/z: {r.measured_mz:.4f}</b> (导出: {r.output_mz:.4f})<br>"
            f"相对强度: {y_pct:.1f}% | 原始响应: {r.raw_intensity:,.0f}<br>"
            f"状态: {'✅ 入库' if r.keep else '✖ 已剔除'} [{r.tag}]<br>"
            f"子分子式: {r.subformula or '—'}"
            + (f" ({r.subformula_err_ppm:+.1f} ppm)" if r.subformula_err_ppm is not None else "")
            + (f"<br>公库参考: {r.pub_ref_mz:.4f} ({r.pub_err_ppm:+.1f} ppm)" if r.pub_ref_mz is not None else "")
        )
        if not r.keep:
            drop_mzs.append(r.output_mz)
            drop_ys.append(y_pct)
            drop_h.append(hover)
        elif r.is_precursor:
            prec_mzs.append(r.output_mz)
            prec_ys.append(y_pct)
            prec_h.append(hover)
        elif r.pub_matched or r.mrm_matched:
            if "低响应捞回" in r.tag:
                db_stars.add(len(db_mzs))
            db_mzs.append(r.output_mz)
            db_ys.append(y_pct)
            db_h.append(hover)
        else:
            sop_mzs.append(r.output_mz)
            sop_ys.append(y_pct)
            sop_h.append(hover)

    if show_dropped and drop_mzs:
        _add_stick_trace(
            fig, drop_mzs, drop_ys, drop_h,
            name="已剔除杂峰/噪声", color="rgba(148, 163, 184, 0.65)", width=1.4, dash="dot",
            annotate_top=0, top_sign=1,
        )
    if sop_mzs:
        _add_stick_trace(
            fig, sop_mzs, sop_ys, sop_h,
            name="SOP保留峰(子式验证)", color="#0284C7", width=2.2,
            annotate_top=5, top_sign=1,
        )
    if prec_mzs:
        _add_stick_trace(
            fig, prec_mzs, prec_ys, prec_h,
            name="残留母离子", color="#7C3AED", width=2.4,
            annotate_top=2, top_sign=1,
        )
    if db_mzs:
        _add_stick_trace(
            fig, db_mzs, db_ys, db_h,
            name="公库/MRM命中峰(★低响应捞回)", color="#15803D", width=2.5,
            annotate_top=8, top_sign=1, star_indices=db_stars,
        )

    # Bottom: Reference spectrum
    if ref_spectrum is not None and len(ref_spectrum.mzs) > 0:
        kept_mzs_arr = np.array([r.measured_mz for r in cleaned_rows if r.keep], dtype=np.float64)
        rm_hit, ry_hit, rh_hit = [], [], []
        rm_miss, ry_miss, rh_miss = [], [], []

        for rm, ri in zip(ref_spectrum.mzs, ref_spectrum.intensities):
            rm_f = float(rm)
            ri_f = float(ri)
            tol = max(rm_f * 15e-6, 0.008)
            is_hit = len(kept_mzs_arr) > 0 and float(np.min(np.abs(kept_mzs_arr - rm_f))) <= tol
            h_txt = f"<b>公库 {ref_spectrum.source} ({ref_spectrum.accession})</b><br>m/z: {rm_f:.4f}<br>相对强度: {ri_f:.1f}%"
            if is_hit:
                rm_hit.append(rm_f)
                ry_hit.append(-ri_f)
                rh_hit.append(h_txt + "<br>状态: 🟢 已匹配")
            else:
                rm_miss.append(rm_f)
                ry_miss.append(-ri_f)
                rh_miss.append(h_txt + "<br>状态: 未检出/未入库")

        if rm_miss:
            _add_stick_trace(
                fig, rm_miss, ry_miss, rh_miss,
                name="公库未匹配峰", color="rgba(156, 163, 175, 0.7)", width=1.6,
                annotate_top=3, top_sign=-1,
            )
        if rm_hit:
            _add_stick_trace(
                fig, rm_hit, ry_hit, rh_hit,
                name="公库匹配峰", color="#EA580C", width=2.4,
                annotate_top=8, top_sign=-1,
            )
        title_str = (
            f"实测 (CE {ce:g}) vs {ref_spectrum.source} ({ref_spectrum.accession}, CE:{ref_spectrum.collision_energy_str or 'N/A'}) "
            f"| Cosine: {cosine:.3f} | Entropy: {entropy:.3f}"
        )
        y_range = [-115, 118]
    else:
        # Fallback: show Master Table MRM Q3 reference markers on bottom half
        mrm_x, mrm_y, mrm_h = [], [], []
        if mrm_q3_quant is not None:
            mrm_x.append(mrm_q3_quant)
            mrm_y.append(-80.0)
            mrm_h.append(f"原总表 MRM 定量 Q3: {mrm_q3_quant:.2f}")
        if mrm_q3_qual is not None:
            mrm_x.append(mrm_q3_qual)
            mrm_y.append(-55.0)
            mrm_h.append(f"原总表 MRM 定性 Q3: {mrm_q3_qual:.2f}")
        if mrm_x:
            _add_stick_trace(
                fig, mrm_x, mrm_y, mrm_h,
                name="总表已知MRM特征子离子(无公库兜底)", color="#EA580C", width=2.5, dash="dash",
                annotate_top=2, top_sign=-1,
            )
            y_range = [-105, 118]
        else:
            y_range = [-10, 118]
        title_str = f"实测 MS/MS (CE {ce:g} eV) — 暂无公共参考谱（已启用子分子式与MRM辅助校验）"

    fig.add_hline(y=0, line_color="#334155", line_width=1.2)
    if precursor_mz is not None:
        fig.add_vline(
            x=precursor_mz,
            line_dash="dot",
            line_color="rgba(124, 58, 237, 0.45)",
            annotation_text=f"母离子 {precursor_mz:.4f}",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#6D28D9"),
        )

    fig.update_layout(
        title=dict(text=title_str, font=dict(size=13)),
        xaxis_title="m/z",
        yaxis_title="相对强度 (%) [上:实测 / 下:公库]",
        yaxis=dict(range=y_range, zeroline=True),
        height=400,
        margin=dict(l=50, r=15, t=45, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5, font=dict(size=11)),
        template="plotly_white",
    )
    return fig
