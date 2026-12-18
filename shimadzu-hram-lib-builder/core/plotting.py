"""Interactive Plotly charts tuned for the single-screen Shimadzu-style four-quadrant workstation (v2.9)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go

from core.mzml_parser import CandidatePeak, PrecursorTrace
from core.public_db import ReferenceSpectrum
from core.spectrum_cleaner import CleanedPeakRow

CE_COLORS = ["#1F4E78", "#16A34A", "#D97706", "#DC2626", "#7C3AED", "#0891B2"]
FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif"


def build_multice_chromatogram_fig(
    ce_traces: Dict[float, PrecursorTrace],
    candidates: List[CandidatePeak],
    selected_peak_id: Optional[int],
    active_scan_rt: Optional[float] = None,
    ref_rt: Optional[float] = None,
    rt_start: Optional[float] = None,
    rt_end: Optional[float] = None,
    height: int = 194,
) -> go.Figure:
    """Plot compact overlaid TIC chromatograms with headroom so peak apex labels never clip."""
    fig = go.Figure()
    max_y = 0.0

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
        if len(tics) > 0:
            max_y = max(max_y, float(np.max(tics)))
        color = CE_COLORS[idx % len(CE_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=rts,
                y=tics,
                mode="lines",
                name=f"CE{ce:g}",
                line=dict(color=color, width=1.7),
                hovertemplate="<b>%{fullData.name}</b> | RT: %{x:.3f}m | TIC: %{y:,.0f}<extra></extra>",
            )
        )

    # Compute x bounds for smart non-colliding 参考RT annotation placement (above plot frame!)
    all_rts: List[float] = []
    for tr in ce_traces.values():
        if len(tr.rt_array) > 0:
            all_rts.extend([float(tr.rt_array[0]), float(tr.rt_array[-1])])
    rt_lo_x = max(min(all_rts), rt_start) if (all_rts and rt_start is not None) else (min(all_rts) if all_rts else 0.0)
    rt_hi_x = min(max(all_rts), rt_end) if (all_rts and rt_end is not None) else (max(all_rts) if all_rts else 15.0)

    if ref_rt is not None:
        fig.add_vline(
            x=ref_rt,
            line_dash="dot",
            line_color="#64748B",
            line_width=1.3,
        )
        # Anchor label cleanly ABOVE the plot border (y=1.02 paper) so it NEVER collides with ★P1 apex!
        near_right = (rt_hi_x > rt_lo_x) and ((ref_rt - rt_lo_x) / (rt_hi_x - rt_lo_x) > 0.72)
        fig.add_annotation(
            x=ref_rt,
            y=1.03,
            xref="x",
            yref="paper",
            text=f"参考RT {ref_rt:.2f}m",
            showarrow=False,
            xanchor="right" if near_right else "left",
            yanchor="bottom",
            font=dict(size=10, color="#475569", family=FONT_FAMILY),
            bgcolor="rgba(248, 250, 252, 0.9)",
            borderpad=1,
        )

    for cand in candidates:
        is_sel = cand.peak_id == selected_peak_id
        max_y = max(max_y, float(cand.max_tic))
        fig.add_trace(
            go.Scatter(
                x=[cand.apex_rt],
                y=[cand.max_tic],
                mode="markers+text",
                name=f"P{cand.peak_id}",
                text=[f"★P{cand.peak_id}" if is_sel else f"P{cand.peak_id}"],
                textposition="top center",
                textfont=dict(size=10, color="#DC2626" if is_sel else "#64748B", family=FONT_FAMILY),
                marker=dict(
                    size=9 if is_sel else 7,
                    color="#DC2626" if is_sel else "#94A3B8",
                    symbol="triangle-down",
                ),
                showlegend=False,
                hovertemplate=f"<b>Peak {cand.peak_id}</b><br>Apex RT: {cand.apex_rt:.3f}m<br>Max TIC: {cand.max_tic:,.0f}<extra></extra>",
            )
        )

    if active_scan_rt is not None:
        fig.add_vline(
            x=active_scan_rt,
            line_dash="solid",
            line_color="rgba(220, 38, 38, 0.50)",
            line_width=1.3,
        )

    y_upper = max_y * 1.28 if max_y > 0 else 100.0
    fig.update_layout(
        font=dict(family=FONT_FAMILY, size=11, color="#334155"),
        xaxis=dict(
            title=dict(text="RT (min)", font=dict(size=11)),
            tickfont=dict(size=10),
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text="TIC", font=dict(size=11)),
            tickfont=dict(size=10),
            showgrid=True,
            gridcolor="#F1F5F9",
            range=[0, y_upper],
        ),
        height=height,
        margin=dict(l=46, r=10, t=30, b=30),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=10),
            bgcolor="rgba(255,255,255,0)",
        ),
        template="plotly_white",
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    return fig


def _select_non_overlapping_labels(
    candidates: List[Tuple[float, float, str, int]],
    min_dx: float,
    max_labels: int,
) -> Dict[int, str]:
    """
    Greedy anti-collision peak label selector:
    candidates = list of (mz, abs_y, label_text, original_index).
    Prioritizes tallest peaks; skips labeling a shorter peak if too close in m/z to a taller labeled peak.
    """
    chosen: Dict[int, str] = {}
    placed_mzs: List[float] = []
    for mz, _, text, orig_idx in sorted(candidates, key=lambda item: item[1], reverse=True):
        if len(chosen) >= max_labels:
            break
        if all(abs(mz - pm) >= min_dx for pm in placed_mzs):
            chosen[orig_idx] = text
            placed_mzs.append(mz)
    return chosen


def _add_stick_trace(
    fig: go.Figure,
    mzs: List[float],
    ys: List[float],
    hover_texts: List[str],
    name: str,
    color: str,
    width: float = 2.0,
    dash: str = "solid",
    labels: Optional[List[str]] = None,
    top_sign: int = 1,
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
    has_labels = bool(labels and any(labels))
    fig.add_trace(
        go.Scatter(
            x=mzs,
            y=ys,
            mode="markers+text" if has_labels else "markers",
            text=labels if has_labels else None,
            textposition="top center" if top_sign > 0 else "bottom center",
            textfont=dict(size=9.5, color=color, family=FONT_FAMILY),
            marker=dict(size=4.5, color=color, opacity=0.90),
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
    height: int = 296,
) -> go.Figure:
    """
    Build compact workstation Mirror Plot with smart anti-collision m/z labels and clean margins.
    """
    fig = go.Figure()

    kept_max = max((r.raw_intensity for r in cleaned_rows if r.keep), default=0.0)
    all_max = max((r.raw_intensity for r in cleaned_rows), default=1.0)
    scale_denom = kept_max if kept_max > 0 else (all_max if all_max > 0 else 1.0)

    # Determine x-span across all visible peaks & precursor for anti-collision spacing and axis padding
    all_x: List[float] = [r.output_mz for r in cleaned_rows if (r.keep or show_dropped)]
    if ref_spectrum is not None and len(ref_spectrum.mzs) > 0:
        all_x.extend(float(m) for m in ref_spectrum.mzs)
    if mrm_q3_quant is not None:
        all_x.append(float(mrm_q3_quant))
    if mrm_q3_qual is not None:
        all_x.append(float(mrm_q3_qual))
    if precursor_mz is not None:
        all_x.append(float(precursor_mz))

    if all_x:
        x_lo = min(all_x)
        x_hi = max(all_x)
        x_span = max(x_hi - x_lo, 40.0)
    else:
        x_lo, x_hi, x_span = 50.0, 300.0, 250.0

    # Minimum horizontal distance (in m/z) between two text labels to prevent overlap
    min_label_dx = max(x_span * 0.068, 6.0)

    # Pre-select non-overlapping labels across ALL kept top peaks globally so traces never collide with each other!
    top_label_cands: List[Tuple[float, float, str, int]] = []
    for idx_r, r in enumerate(cleaned_rows):
        if not r.keep:
            continue
        y_pct = min((r.raw_intensity / scale_denom) * 100.0, 105.0)
        star = "★" if ("低响应捞回" in r.tag) else ""
        top_label_cands.append((r.output_mz, y_pct, f"{star}{r.output_mz:.4f}", idx_r))
    chosen_top_labels = _select_non_overlapping_labels(top_label_cands, min_dx=min_label_dx, max_labels=10)

    db_mzs, db_ys, db_h, db_l = [], [], [], []
    prec_mzs, prec_ys, prec_h, prec_l = [], [], [], []
    sop_mzs, sop_ys, sop_h, sop_l = [], [], [], []
    drop_mzs, drop_ys, drop_h = [], [], []

    for idx_r, r in enumerate(cleaned_rows):
        y_pct = min((r.raw_intensity / scale_denom) * 100.0, 105.0)
        lbl = chosen_top_labels.get(idx_r, "")
        hover = (
            f"<b>实测 m/z: {r.measured_mz:.4f}</b>"
            + (f" → 导出: {r.output_mz:.4f}" if abs(r.output_mz - r.measured_mz) > 1e-5 else "")
            + f"<br>相对强度: {y_pct:.1f}% | 原始响应: {r.raw_intensity:,.0f} | 归一化: {r.norm_intensity_1e7:,}"
            + f"<br>状态: {'✅ 入库' if r.keep else '✖ 已剔除'} [{r.tag}]"
            + f"<br>子分子式: {r.subformula or '—'}"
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
            prec_l.append(lbl)
        elif r.pub_matched or r.mrm_matched:
            db_mzs.append(r.output_mz)
            db_ys.append(y_pct)
            db_h.append(hover)
            db_l.append(lbl)
        else:
            sop_mzs.append(r.output_mz)
            sop_ys.append(y_pct)
            sop_h.append(hover)
            sop_l.append(lbl)

    if show_dropped and drop_mzs:
        _add_stick_trace(
            fig, drop_mzs, drop_ys, drop_h,
            name="杂峰", color="rgba(148, 163, 184, 0.65)", width=1.3, dash="dot",
            labels=None, top_sign=1,
        )
    if sop_mzs:
        _add_stick_trace(
            fig, sop_mzs, sop_ys, sop_h,
            name="SOP", color="#0284C7", width=2.0,
            labels=sop_l, top_sign=1,
        )
    if prec_mzs:
        _add_stick_trace(
            fig, prec_mzs, prec_ys, prec_h,
            name="母离子", color="#7C3AED", width=2.2,
            labels=prec_l, top_sign=1,
        )
    if db_mzs:
        _add_stick_trace(
            fig, db_mzs, db_ys, db_h,
            name="命中(★)", color="#15803D", width=2.3,
            labels=db_l, top_sign=1,
        )

    # Bottom half: Reference spectrum or MRM Q3 markers (also anti-collision labeled!)
    if ref_spectrum is not None and len(ref_spectrum.mzs) > 0:
        kept_mzs_arr = np.array([r.measured_mz for r in cleaned_rows if r.keep], dtype=np.float64)
        bot_cands: List[Tuple[float, float, str, int]] = []
        for idx_b, (rm, ri) in enumerate(zip(ref_spectrum.mzs, ref_spectrum.intensities)):
            bot_cands.append((float(rm), float(ri), f"{float(rm):.4f}", idx_b))
        chosen_bot_labels = _select_non_overlapping_labels(bot_cands, min_dx=min_label_dx, max_labels=8)

        rm_hit, ry_hit, rh_hit, rl_hit = [], [], [], []
        rm_miss, ry_miss, rh_miss, rl_miss = [], [], [], []

        for idx_b, (rm, ri) in enumerate(zip(ref_spectrum.mzs, ref_spectrum.intensities)):
            rm_f = float(rm)
            ri_f = float(ri)
            tol = max(rm_f * 15e-6, 0.008)
            is_hit = len(kept_mzs_arr) > 0 and float(np.min(np.abs(kept_mzs_arr - rm_f))) <= tol
            h_txt = f"<b>公库 {ref_spectrum.source} ({ref_spectrum.accession})</b><br>m/z: {rm_f:.4f}<br>相对强度: {ri_f:.1f}%"
            blbl = chosen_bot_labels.get(idx_b, "")
            if is_hit:
                rm_hit.append(rm_f)
                ry_hit.append(-ri_f)
                rh_hit.append(h_txt + "<br>状态: 🟢 已匹配")
                rl_hit.append(blbl)
            else:
                rm_miss.append(rm_f)
                ry_miss.append(-ri_f)
                rh_miss.append(h_txt + "<br>状态: 未检出/未入库")
                rl_miss.append(blbl)

        if rm_miss:
            _add_stick_trace(
                fig, rm_miss, ry_miss, rh_miss,
                name="库未中", color="rgba(156, 163, 175, 0.72)", width=1.5,
                labels=rl_miss, top_sign=-1,
            )
        if rm_hit:
            _add_stick_trace(
                fig, rm_hit, ry_hit, rh_hit,
                name="库匹配", color="#EA580C", width=2.2,
                labels=rl_hit, top_sign=-1,
            )
        src_short = ref_spectrum.source.split("/")[0]
        title_str = f"CE {ce:g} vs {src_short} · Cos {cosine:.3f} / Ent {entropy:.3f}"
        y_range = [-128, 132]
    else:
        mrm_x, mrm_y, mrm_h, mrm_l = [], [], [], []
        if mrm_q3_quant is not None:
            mrm_x.append(mrm_q3_quant)
            mrm_y.append(-78.0)
            mrm_h.append(f"原总表 MRM 定量 Q3: {mrm_q3_quant:.2f}")
            mrm_l.append(f"{mrm_q3_quant:.2f}")
        if mrm_q3_qual is not None:
            mrm_x.append(mrm_q3_qual)
            mrm_y.append(-54.0)
            mrm_h.append(f"原总表 MRM 定性 Q3: {mrm_q3_qual:.2f}")
            mrm_l.append(f"{mrm_q3_qual:.2f}")
        if mrm_x:
            _add_stick_trace(
                fig, mrm_x, mrm_y, mrm_h,
                name="MRM子离子", color="#EA580C", width=2.3, dash="dash",
                labels=mrm_l, top_sign=-1,
            )
            y_range = [-116, 132]
        else:
            y_range = [-8, 132]
        title_str = f"CE {ce:g} eV 实测 MS/MS 谱图"

    fig.add_hline(y=0, line_color="#334155", line_width=1.1)
    if precursor_mz is not None:
        fig.add_vline(
            x=precursor_mz,
            line_dash="dot",
            line_color="rgba(124, 58, 237, 0.45)",
            annotation_text=f"母离子 {precursor_mz:.4f}",
            annotation_position="top left",
            annotation_font=dict(size=9.5, color="#6D28D9", family=FONT_FAMILY),
        )

    # Left-aligned title at exact same y=1.02 paper baseline as right-aligned legend
    fig.add_annotation(
        x=0.0,
        y=1.03,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="bottom",
        text=f"<b>{title_str}</b>",
        showarrow=False,
        font=dict(size=11.5, color="#1F4E78", family=FONT_FAMILY),
    )

    fig.update_layout(
        font=dict(family=FONT_FAMILY, size=11, color="#334155"),
        title=None,
        xaxis=dict(
            title=dict(text="m/z", font=dict(size=11)),
            tickfont=dict(size=10),
            range=[max(0.0, x_lo - x_span * 0.06), x_hi + x_span * 0.06],
            showgrid=True,
            gridcolor="#F1F5F9",
        ),
        yaxis=dict(
            title=dict(text="相对强度 (%)", font=dict(size=10.5)),
            tickfont=dict(size=10),
            range=y_range,
            zeroline=True,
            showgrid=True,
            gridcolor="#F1F5F9",
        ),
        height=height,
        margin=dict(l=48, r=10, t=32, b=34),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=9.5),
            itemwidth=30,
            tracegroupgap=2,
            bgcolor="rgba(255,255,255,0)",
        ),
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    return fig
