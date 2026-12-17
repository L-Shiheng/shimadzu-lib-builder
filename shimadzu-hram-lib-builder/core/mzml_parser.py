"""Streaming, low-memory mzML / mzML.gz parser optimized for Shimadzu LCMS-9050 MS/MS files."""

from __future__ import annotations

import base64
import gzip
import io
import os
import re
import xml.etree.ElementTree as ET
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import BinaryIO, Dict, List, Optional, Tuple
from urllib.parse import unquote

import numpy as np

MZML_NS = "{http://psi.hupo.org/ms/mzml}"


@dataclass
class ScanRecord:
    scan_num: int
    rt_min: float
    precursor_mz: float
    ce: float
    polarity: str  # '+' or '-'
    tic: float
    bpi: float
    base_peak_mz: float
    mzs: np.ndarray
    intensities: np.ndarray


@dataclass
class PrecursorTrace:
    """All MS2 scans belonging to a single (polarity, precursor_mz) channel in one mzML file."""

    precursor_mz: float
    polarity: str
    ce: float
    rt_array: np.ndarray  # all scans (including zero-intensity scans) for clean chromatogram plotting
    tic_array: np.ndarray
    bpi_array: np.ndarray
    scan_num_array: np.ndarray
    non_empty_scans: List[ScanRecord] = field(default_factory=list)


@dataclass
class MzMLFileData:
    filename: str
    source_filename: str
    source_folder: str
    instrument: str
    ionization: str
    dominant_ce: float
    dominant_polarity: str
    total_ms2_scans: int
    non_empty_ms2_scans: int
    traces: Dict[Tuple[str, float], PrecursorTrace]  # key = (polarity, rounded_precursor_mz)


@dataclass
class CandidatePeak:
    peak_id: int
    apex_rt: float
    left_rt: float
    right_rt: float
    anchor_ce: float
    max_tic: float
    max_bpi: float
    ce_scan_map: Dict[float, Optional[ScanRecord]] = field(default_factory=dict)


def _extract_ce_from_filename(filename: str) -> Optional[float]:
    m = re.search(r"CE\s*[-_]?(\d+(?:\.\d+)?)", filename, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def _clean_source_folder(location: str) -> str:
    if not location:
        return ""
    loc = unquote(location)
    loc = re.sub(r"^file:///+", "", loc)
    loc = loc.replace("/", "\\").rstrip("\\")
    return loc


def parse_mzml_bytes(file_bytes: bytes, filename: str) -> MzMLFileData:
    """
    Stream-parse an uploaded .mzML or .mzML.gz file with minimal RAM footprint.
    Clears each XML spectrum node immediately after decoding.
    """
    raw_stream: BinaryIO
    if filename.lower().endswith(".gz") or file_bytes[:2] == b"\x1f\x8b":
        raw_stream = gzip.GzipFile(fileobj=io.BytesIO(file_bytes))
    else:
        raw_stream = io.BytesIO(file_bytes)

    source_filename = filename.replace(".mzML.gz", ".lcd").replace(".mzML", ".lcd")
    source_folder = ""
    instrument = "LCMS-9050"
    ionization = "ESI"

    # Temporary grouped lists per (polarity, precursor_key)
    grouped_meta: Dict[Tuple[str, float], Dict[str, list]] = defaultdict(
        lambda: {"rt": [], "tic": [], "bpi": [], "scan_num": [], "prec_vals": [], "ces": [], "non_empty": []}
    )

    total_ms2 = 0
    non_empty_ms2 = 0
    all_ces: List[float] = []
    all_pols: List[str] = []

    context = ET.iterparse(raw_stream, events=("end",))
    for _, elem in context:
        tag = elem.tag
        if tag == f"{MZML_NS}sourceFile":
            sf_name = elem.attrib.get("name", "")
            sf_loc = elem.attrib.get("location", "")
            if sf_name:
                source_filename = sf_name
            if sf_loc:
                source_folder = _clean_source_folder(sf_loc)
        elif tag == f"{MZML_NS}instrumentConfiguration":
            ic_id = elem.attrib.get("id", "")
            if ic_id:
                instrument = ic_id
        elif tag == f"{MZML_NS}spectrum":
            arr_len = int(elem.attrib.get("defaultArrayLength", "0"))
            scan_id = elem.attrib.get("id", "")
            m_scan = re.search(r"scan=(\d+)", scan_id)
            scan_num = int(m_scan.group(1)) if m_scan else (int(elem.attrib.get("index", "0")) + 1)

            ms_level = 1
            polarity = "+"
            tic = 0.0
            bpi = 0.0
            bp_mz = 0.0
            rt_min = 0.0
            prec_mz: Optional[float] = None
            ce: Optional[float] = None

            for cv in elem.iter(f"{MZML_NS}cvParam"):
                acc = cv.attrib.get("accession")
                if acc == "MS:1000511":
                    ms_level = int(float(cv.attrib.get("value", "1")))
                elif acc == "MS:1000130":
                    polarity = "+"
                elif acc == "MS:1000129":
                    polarity = "-"
                elif acc == "MS:1000285":
                    tic = float(cv.attrib.get("value", "0") or 0)
                elif acc == "MS:1000505":
                    bpi = float(cv.attrib.get("value", "0") or 0)
                elif acc == "MS:1000504":
                    bp_mz = float(cv.attrib.get("value", "0") or 0)
                elif acc == "MS:1000016":
                    val = float(cv.attrib.get("value", "0") or 0)
                    unit = (cv.attrib.get("unitName") or "").lower()
                    rt_min = val if "minute" in unit else (val / 60.0)
                elif acc == "MS:1000744":
                    prec_mz = float(cv.attrib.get("value", "0") or 0)
                elif acc == "MS:1000827" and prec_mz is None:
                    prec_mz = float(cv.attrib.get("value", "0") or 0)
                elif acc == "MS:1000045":
                    try:
                        ce = float(cv.attrib.get("value", "0"))
                    except ValueError:
                        ce = None

            if ms_level == 2 and prec_mz is not None and prec_mz > 0:
                total_ms2 += 1
                if ce is None:
                    ce = _extract_ce_from_filename(filename) or 0.0
                all_ces.append(ce)
                all_pols.append(polarity)

                # Group precision at 0.001 Da to absorb float32 rounding (e.g., 234.160095 vs 234.1601)
                prec_key = round(prec_mz, 3)
                g = grouped_meta[(polarity, prec_key)]
                g["rt"].append(rt_min)
                g["tic"].append(tic)
                g["bpi"].append(bpi)
                g["scan_num"].append(scan_num)
                g["prec_vals"].append(prec_mz)
                g["ces"].append(ce)

                if arr_len > 0:
                    mzs: Optional[np.ndarray] = None
                    ints: Optional[np.ndarray] = None
                    for bda in elem.iter(f"{MZML_NS}binaryDataArray"):
                        is_mz = False
                        is_int = False
                        is_64 = False
                        is_zlib = False
                        for cv in bda.findall(f"{MZML_NS}cvParam"):
                            acc = cv.attrib.get("accession")
                            if acc == "MS:1000514":
                                is_mz = True
                            elif acc == "MS:1000515":
                                is_int = True
                            elif acc == "MS:1000523":
                                is_64 = True
                            elif acc == "MS:1000574":
                                is_zlib = True
                        b_node = bda.find(f"{MZML_NS}binary")
                        if b_node is not None and b_node.text:
                            raw_b = base64.b64decode(b_node.text)
                            if is_zlib:
                                raw_b = zlib.decompress(raw_b)
                            dtype = np.float64 if is_64 else np.float32
                            arr = np.frombuffer(raw_b, dtype=dtype).astype(np.float64, copy=True)
                            if is_mz:
                                mzs = arr
                            elif is_int:
                                ints = arr
                    if mzs is not None and ints is not None and len(mzs) > 0:
                        non_empty_ms2 += 1
                        if tic <= 0:
                            tic = float(np.sum(ints))
                            g["tic"][-1] = tic
                        if bpi <= 0:
                            max_i = int(np.argmax(ints))
                            bpi = float(ints[max_i])
                            bp_mz = float(mzs[max_i])
                            g["bpi"][-1] = bpi
                        g["non_empty"].append(
                            ScanRecord(
                                scan_num=scan_num,
                                rt_min=rt_min,
                                precursor_mz=prec_mz,
                                ce=ce,
                                polarity=polarity,
                                tic=tic,
                                bpi=bpi,
                                base_peak_mz=bp_mz,
                                mzs=mzs,
                                intensities=ints,
                            )
                        )
            elem.clear()
        elif tag == f"{MZML_NS}chromatogram":
            elem.clear()

    traces: Dict[Tuple[str, float], PrecursorTrace] = {}
    for (pol, prec_key), g in grouped_meta.items():
        rt_arr = np.asarray(g["rt"], dtype=np.float64)
        tic_arr = np.asarray(g["tic"], dtype=np.float64)
        bpi_arr = np.asarray(g["bpi"], dtype=np.float64)
        scan_arr = np.asarray(g["scan_num"], dtype=np.int64)
        order = np.argsort(rt_arr)
        med_prec = float(np.median(g["prec_vals"]))
        med_ce = float(np.median(g["ces"])) if g["ces"] else 0.0
        non_empty_sorted = sorted(g["non_empty"], key=lambda s: s.rt_min)
        traces[(pol, prec_key)] = PrecursorTrace(
            precursor_mz=med_prec,
            polarity=pol,
            ce=med_ce,
            rt_array=rt_arr[order],
            tic_array=tic_arr[order],
            bpi_array=bpi_arr[order],
            scan_num_array=scan_arr[order],
            non_empty_scans=non_empty_sorted,
        )

    dom_ce = float(np.median(all_ces)) if all_ces else (_extract_ce_from_filename(filename) or 0.0)
    dom_pol = max(set(all_pols), key=all_pols.count) if all_pols else "+"

    return MzMLFileData(
        filename=filename,
        source_filename=source_filename,
        source_folder=source_folder,
        instrument=instrument,
        ionization=ionization,
        dominant_ce=dom_ce,
        dominant_polarity=dom_pol,
        total_ms2_scans=total_ms2,
        non_empty_ms2_scans=non_empty_ms2,
        traces=traces,
    )


def find_matching_trace(
    mzml_data: MzMLFileData,
    precursor_mz: float,
    polarity: str,
    tol_da: float = 0.006,
) -> Optional[PrecursorTrace]:
    """Find best matching PrecursorTrace for a target (polarity, precursor_mz)."""
    pol_norm = "-" if str(polarity).strip() in ("-", "负", "negative", "NEG") else "+"
    best_trace: Optional[PrecursorTrace] = None
    best_diff = tol_da
    for (pol, _), trace in mzml_data.traces.items():
        if pol != pol_norm:
            continue
        diff = abs(trace.precursor_mz - precursor_mz)
        if diff <= best_diff:
            best_diff = diff
            best_trace = trace
    return best_trace


def detect_multice_candidate_peaks(
    ce_traces: Dict[float, PrecursorTrace],
    rt_start: Optional[float] = None,
    rt_end: Optional[float] = None,
    min_peak_dist_min: float = 0.15,
    rt_link_tol_min: float = 0.10,
    max_candidates: int = 5,
    min_rel_height: float = 0.06,
) -> List[CandidatePeak]:
    """
    Detect chromatographic candidate peaks across multiple CE files by building a
    normalized composite chromatogram and anchoring each peak across all CEs.
    """
    if not ce_traces:
        return []

    # Build a common RT grid (0.01 min resolution) across all CEs
    rt_mins = []
    rt_maxs = []
    for tr in ce_traces.values():
        if len(tr.rt_array) > 0:
            rt_mins.append(float(tr.rt_array[0]))
            rt_maxs.append(float(tr.rt_array[-1]))
    if not rt_mins:
        return []

    lo = max(min(rt_mins), rt_start) if rt_start is not None else min(rt_mins)
    hi = min(max(rt_maxs), rt_end) if rt_end is not None else max(rt_maxs)
    if hi <= lo:
        lo, hi = min(rt_mins), max(rt_maxs)

    grid = np.arange(lo, hi + 0.005, 0.01)
    if len(grid) < 5:
        return []

    composite = np.zeros_like(grid)
    ce_interp: Dict[float, np.ndarray] = {}
    for ce, tr in sorted(ce_traces.items()):
        if len(tr.rt_array) < 2:
            continue
        # Only use signal where scans exist
        y = np.interp(grid, tr.rt_array, tr.tic_array, left=0.0, right=0.0)
        ce_interp[ce] = y
        y_max = float(np.max(y))
        if y_max > 0:
            # Slightly favor lower/medium CEs when summing normalized traces (cleaner peak shapes)
            composite += y / y_max

    if float(np.max(composite)) <= 0:
        return []

    # Gentle 3-point smoothing for stable peak apex detection
    kernel = np.array([0.25, 0.5, 0.25])
    smooth = np.convolve(composite, kernel, mode="same")
    global_max = float(np.max(smooth))

    # Find local maxima
    local_max_indices = []
    for i in range(1, len(smooth) - 1):
        if smooth[i] >= smooth[i - 1] and smooth[i] > smooth[i + 1] and smooth[i] >= global_max * min_rel_height:
            local_max_indices.append(i)
    # Check edge cases if peak is right at boundary or single-scan spike
    if not local_max_indices:
        local_max_indices = [int(np.argmax(smooth))]

    # Greedy non-maximum suppression with min_peak_dist_min
    local_max_indices.sort(key=lambda idx: smooth[idx], reverse=True)
    selected_indices: List[int] = []
    for idx in local_max_indices:
        rt_i = grid[idx]
        if all(abs(rt_i - grid[j]) >= min_peak_dist_min for j in selected_indices):
            selected_indices.append(idx)
        if len(selected_indices) >= max_candidates:
            break

    # Sort selected candidates by RT ascending for intuitive Peak 1, Peak 2...
    selected_indices.sort()

    candidates: List[CandidatePeak] = []
    for p_idx, grid_i in enumerate(selected_indices, 1):
        approx_rt = float(grid[grid_i])
        # Estimate left/right bounds where smooth drops below 10% of apex
        apex_val = smooth[grid_i]
        l_i = grid_i
        while l_i > 0 and smooth[l_i] > apex_val * 0.1 and (approx_rt - grid[l_i]) < 0.35:
            l_i -= 1
        r_i = grid_i
        while r_i < len(smooth) - 1 and smooth[r_i] > apex_val * 0.1 and (grid[r_i] - approx_rt) < 0.35:
            r_i += 1

        # Link exact best ScanRecord in each CE within [approx_rt - rt_link_tol_min, approx_rt + rt_link_tol_min]
        ce_scan_map: Dict[float, Optional[ScanRecord]] = {}
        best_tic = 0.0
        best_bpi = 0.0
        anchor_ce = sorted(ce_traces.keys())[0]
        anchor_rt = approx_rt

        for ce, tr in sorted(ce_traces.items()):
            in_win = [s for s in tr.non_empty_scans if abs(s.rt_min - approx_rt) <= rt_link_tol_min]
            if not in_win:
                ce_scan_map[ce] = None
                continue
            # Prefer scan with highest TIC (with small tie-breaker favoring proximity to approx_rt)
            best_scan = max(in_win, key=lambda s: s.tic)
            ce_scan_map[ce] = best_scan
            if best_scan.tic > best_tic:
                best_tic = best_scan.tic
                best_bpi = max(best_bpi, best_scan.bpi)
                anchor_ce = ce
                anchor_rt = best_scan.rt_min
            else:
                best_bpi = max(best_bpi, best_scan.bpi)

        if any(v is not None for v in ce_scan_map.values()):
            candidates.append(
                CandidatePeak(
                    peak_id=p_idx,
                    apex_rt=anchor_rt,
                    left_rt=float(grid[l_i]),
                    right_rt=float(grid[r_i]),
                    anchor_ce=anchor_ce,
                    max_tic=best_tic,
                    max_bpi=best_bpi,
                    ce_scan_map=ce_scan_map,
                )
            )

    return candidates
