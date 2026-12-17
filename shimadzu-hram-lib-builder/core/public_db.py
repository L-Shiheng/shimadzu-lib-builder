"""Public chemical & MS/MS spectral database connectors:
- PubChem PUG-REST (CAS, Formula, SMILES, InChI, InChIKey with exact-mass verification)
- MassBank Europe (MassBank3 REST API using `inchi_key` + IPB Halle mirror fallback)
- MoNA (MassBank of North America REST API using Spring Filter query syntax, includes HMDB experimental spectra)
- Local MSP loader (supports MoNA/HMDB/MassBank/GNPS/NIST .msp exports)
"""

from __future__ import annotations

import glob
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import numpy as np
import requests

from core.chemistry import calc_exact_mass, validate_cas_checksum

HEADERS = {
    "User-Agent": "Shimadzu-HRAM-Library-Builder/1.1 (Academic/Exposomics)",
    "Accept": "application/json",
}
MASSBANK_BASES = [
    "https://massbank.eu/MassBank-api",
    "https://msbi.ipb-halle.de/MassBank-api",
]


@dataclass
class PubChemInfo:
    cid: Optional[int] = None
    formula: str = ""
    exact_mass: Optional[float] = None
    smiles: str = ""
    inchi: str = ""
    inchikey: str = ""
    cas: str = ""
    url: str = ""
    mass_verified: bool = False
    status_msg: str = ""


@dataclass
class ReferenceSpectrum:
    source: str  # 'MassBank', 'MoNA', 'Local MSP'
    accession: str
    title: str
    polarity: str  # '+' or '-'
    collision_energy_str: str
    collision_energy_val: Optional[float]
    instrument_type: str
    precursor_mz: Optional[float]
    inchikey: str
    mzs: np.ndarray
    intensities: np.ndarray  # normalized 0..100


def _parse_ce_number(ce_str: str) -> Optional[float]:
    if not ce_str:
        return None
    nums = re.findall(r"(\d+(?:\.\d+)?)", str(ce_str))
    if not nums:
        return None
    vals = [float(x) for x in nums]
    return float(np.mean(vals))


def _norm_pol_str(val: Any) -> str:
    s = str(val or "").strip().upper()
    if s in ("-", "NEG", "NEGATIVE", "N", "负"):
        return "-"
    return "+"


def fetch_pubchem_metadata(
    query_name: str,
    expected_exact_mass: Optional[float] = None,
    mass_tol_da: float = 0.02,
    timeout: float = 12.0,
) -> PubChemInfo:
    """
    Query PubChem PUG-REST by compound name (English preferred) to retrieve
    CAS, Formula, SMILES, InChI, InChIKey, and verify exact mass against expected mass.
    """
    if not query_name or not str(query_name).strip():
        return PubChemInfo(status_msg="名称为空")

    q = quote(str(query_name).strip(), safe="")
    prop_url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/property/"
        "MolecularFormula,MonoisotopicMass,ConnectivitySMILES,IsomericSMILES,InChI,InChIKey/JSON"
    )
    try:
        resp = requests.get(prop_url, headers=HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return PubChemInfo(status_msg=f"PubChem未命中 (HTTP {resp.status_code})")
        props = resp.json().get("PropertyTable", {}).get("Properties", [])
        if not props:
            return PubChemInfo(status_msg="PubChem返回空结果")
    except Exception as exc:
        return PubChemInfo(status_msg=f"PubChem请求异常: {exc}")

    chosen = props[0]
    verified = True
    if expected_exact_mass is not None:
        verified = False
        best_diff = 1e9
        for p in props:
            pm = p.get("MonoisotopicMass")
            if pm is None:
                pm = calc_exact_mass(p.get("MolecularFormula", ""))
            if pm is not None:
                diff = abs(float(pm) - expected_exact_mass)
                if diff < best_diff:
                    best_diff = diff
                    chosen = p
        if best_diff <= mass_tol_da:
            verified = True

    cid = chosen.get("CID")
    formula = str(chosen.get("MolecularFormula", "") or "").strip()
    em = float(chosen["MonoisotopicMass"]) if chosen.get("MonoisotopicMass") is not None else calc_exact_mass(formula)
    smiles = str(
        chosen.get("IsomericSMILES")
        or chosen.get("ConnectivitySMILES")
        or chosen.get("CanonicalSMILES")
        or ""
    ).strip()
    inchi = str(chosen.get("InChI", "") or "").strip()
    inchikey = str(chosen.get("InChIKey", "") or "").strip()
    url = f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid else ""

    cas = ""
    if cid:
        time.sleep(0.22)  # Respect PubChem 5 req/s rate limit
        syn_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/synonyms/JSON"
        try:
            s_resp = requests.get(syn_url, headers=HEADERS, timeout=timeout)
            if s_resp.status_code == 200:
                info_list = s_resp.json().get("InformationList", {}).get("Information", [])
                if info_list:
                    syns = info_list[0].get("Synonym", [])
                    for syn in syns:
                        s_clean = str(syn).strip()
                        if validate_cas_checksum(s_clean):
                            cas = s_clean
                            break
        except Exception:
            pass

    msg = "校验通过" if verified else f"质量偏差警告(PubChem={em:.4f} vs 总表={expected_exact_mass:.4f})"
    return PubChemInfo(
        cid=cid,
        formula=formula,
        exact_mass=em,
        smiles=smiles,
        inchi=inchi,
        inchikey=inchikey,
        cas=cas,
        url=url,
        mass_verified=verified,
        status_msg=msg,
    )


def _extract_subtag_map(obj: Any) -> Dict[str, str]:
    """Normalize MassBank3 subtag lists (`[{subtag, value}, ...]`) or dicts into a lowercase dict."""
    out: Dict[str, str] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, list):
                # May be nested subtag list or string list
                if v and isinstance(v[0], dict) and "subtag" in v[0]:
                    for item in v:
                        st = str(item.get("subtag", "")).lower()
                        val = str(item.get("value", ""))
                        if st:
                            out[st] = val
                else:
                    out[str(k).lower()] = ", ".join(str(x) for x in v)
            elif not isinstance(v, dict):
                out[str(k).lower()] = str(v)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict) and "subtag" in item:
                st = str(item.get("subtag", "")).lower()
                val = str(item.get("value", ""))
                if st:
                    out[st] = val
    return out


def _parse_massbank_record(
    rec: dict,
    target_pol: str,
    fallback_inchikey: str = "",
) -> Optional[ReferenceSpectrum]:
    """Parse a single MassBank3 JSON record safely across schema variants."""
    if not isinstance(rec, dict):
        return None

    acc = str(rec.get("accession") or rec.get("id") or "")
    # Extract mass_spectrometry / acquisition / focused_ion metadata across possible MassBank3 nestings
    ac_block = rec.get("acquisition") or {}
    ms_raw = rec.get("mass_spectrometry") or (ac_block.get("mass_spectrometry") if isinstance(ac_block, dict) else None) or {}
    ms_map = _extract_subtag_map(ms_raw)
    ac_map = _extract_subtag_map(ac_block)
    fi_raw = rec.get("focused_ion") or (rec.get("mass_spectral_data") or {}).get("focused_ion") or {}
    fi_map = _extract_subtag_map(fi_raw)

    # Check MS level & polarity (filter strictly to MS2 & target polarity)
    ms_type = (ms_map.get("ms_type") or str(rec.get("ms_type", "")) or "").upper()
    if ms_type and "MS2" not in ms_type and "MS/MS" not in ms_type and ms_type != "2":
        return None

    ion_mode = ms_map.get("ion_mode") or str(rec.get("ion_mode", "")) or ""
    if ion_mode:
        rec_pol = _norm_pol_str(ion_mode)
        if rec_pol != target_pol:
            return None
    else:
        rec_pol = target_pol

    # Extract peak list across possible MassBank3 structures
    peak_block = rec.get("peak") or rec.get("peaks")
    peaks_list: List[Any] = []
    if isinstance(peak_block, dict):
        inner = peak_block.get("peak", peak_block)
        if isinstance(inner, dict):
            peaks_list = inner.get("values") or inner.get("peaks") or []
        elif isinstance(inner, list):
            peaks_list = inner
    elif isinstance(peak_block, list):
        peaks_list = peak_block

    mzs_l: List[float] = []
    ints_l: List[float] = []
    for p in peaks_list:
        if isinstance(p, dict) and "mz" in p:
            mzs_l.append(float(p["mz"]))
            ints_l.append(float(p.get("rel", p.get("intensity", 0))))
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            mzs_l.append(float(p[0]))
            ints_l.append(float(p[-1]))

    if not mzs_l:
        return None
    mzs = np.asarray(mzs_l, dtype=np.float64)
    ints = np.asarray(ints_l, dtype=np.float64)
    max_i = float(np.max(ints))
    if max_i <= 0:
        return None
    ints = (ints / max_i) * 100.0

    inst_type = (
        ac_map.get("instrument_type")
        or ms_map.get("instrument_type")
        or str(rec.get("instrument_type") or "LC-ESI-HRAM")
    )
    ce_str = (
        ms_map.get("collision_energy")
        or ac_map.get("collision_energy")
        or str(rec.get("collision_energy") or "")
    )
    prec_raw = (
        fi_map.get("precursor_m/z")
        or fi_map.get("precursor_mz")
        or ms_map.get("precursor_mz")
        or rec.get("precursor_mz")
    )
    prec_val: Optional[float] = None
    if prec_raw is not None:
        m_num = re.search(r"\d+(?:\.\d+)?", str(prec_raw))
        if m_num:
            prec_val = float(m_num.group(0))

    title = str(rec.get("title") or rec.get("record_title") or f"MassBank {acc}")
    comp_block = rec.get("compound") or {}
    ik = fallback_inchikey
    if isinstance(comp_block, dict):
        links = _extract_subtag_map(comp_block.get("link"))
        ik = links.get("inchikey") or str(comp_block.get("inchikey") or ik)

    return ReferenceSpectrum(
        source="MassBank",
        accession=acc,
        title=title,
        polarity=rec_pol,
        collision_energy_str=ce_str,
        collision_energy_val=_parse_ce_number(ce_str),
        instrument_type=inst_type,
        precursor_mz=prec_val,
        inchikey=ik,
        mzs=mzs,
        intensities=ints,
    )


def fetch_massbank_spectra(
    inchikey: str = "",
    compound_name: str = "",
    polarity: str = "+",
    timeout: float = 12.0,
    max_records: int = 12,
    diagnostics: Optional[List[str]] = None,
) -> List[ReferenceSpectrum]:
    """
    Query MassBank Europe (MassBank3 REST API) for experimental MS2 spectra.
    Uses documented `inchi_key` parameter (MassBank3 rejects `inchikey` with HTTP 400).
    """
    pol_norm = _norm_pol_str(polarity)
    ion_mode = "POSITIVE" if pol_norm == "+" else "NEGATIVE"

    # Build ordered attempts: full inchi_key -> compound_name (on /records direct endpoint first, then /records/search)
    param_attempts: List[Dict[str, str]] = []
    ik = (inchikey or "").strip()
    cname = (compound_name or "").strip()

    if ik and len(ik) >= 14:
        param_attempts.append({"inchi_key": ik, "ion_mode": ion_mode, "ms_type": "MS2"})
        # Also try without ion_mode/ms_type filter in case of strict param validation on older mirror
        param_attempts.append({"inchi_key": ik})
    if cname:
        param_attempts.append({"compound_name": cname, "ion_mode": ion_mode, "ms_type": "MS2"})

    for base_url in MASSBANK_BASES:
        mirror_reachable = True
        for params in param_attempts:
            # 1) Try /records direct endpoint (returns full JSON records in one round-trip)
            try:
                r = requests.get(f"{base_url}/records", params=params, headers=HEADERS, timeout=timeout)
                if r.status_code == 200:
                    payload = r.json()
                    raw_list = (
                        payload
                        if isinstance(payload, list)
                        else (payload.get("data") or payload.get("records") or payload.get("results") or [])
                    )
                    if isinstance(raw_list, list) and len(raw_list) > 0:
                        parsed: List[ReferenceSpectrum] = []
                        for item in raw_list:
                            if isinstance(item, str):
                                # Returned accession strings -> fetch individually
                                r2 = requests.get(f"{base_url}/records/{item}", headers=HEADERS, timeout=timeout)
                                if r2.status_code == 200:
                                    sp = _parse_massbank_record(r2.json(), pol_norm, ik)
                                    if sp:
                                        parsed.append(sp)
                            elif isinstance(item, dict):
                                if "peak" not in item and "peaks" not in item and item.get("accession"):
                                    r2 = requests.get(f"{base_url}/records/{item['accession']}", headers=HEADERS, timeout=timeout)
                                    if r2.status_code == 200:
                                        item = r2.json()
                                sp = _parse_massbank_record(item, pol_norm, ik)
                                if sp:
                                    parsed.append(sp)
                            if len(parsed) >= max_records:
                                break
                        if parsed:
                            return parsed
                elif r.status_code >= 500:
                    mirror_reachable = False
                    if diagnostics is not None:
                        diagnostics.append(f"MassBank({base_url}) HTTP {r.status_code}")
                    break
            except requests.exceptions.RequestException as exc:
                mirror_reachable = False
                if diagnostics is not None:
                    diagnostics.append(f"MassBank({base_url}) 连接异常: {type(exc).__name__}")
                break
            except Exception as exc:
                if diagnostics is not None:
                    diagnostics.append(f"MassBank解析异常: {exc}")

            # 2) Fallback to /records/search -> fetch top accessions
            try:
                rs = requests.get(f"{base_url}/records/search", params=params, headers=HEADERS, timeout=timeout)
                if rs.status_code == 200:
                    payload = rs.json()
                    items = (
                        payload
                        if isinstance(payload, list)
                        else (payload.get("data") or payload.get("results") or [])
                    )
                    accessions: List[str] = []
                    for it in items[:max_records]:
                        if isinstance(it, str):
                            accessions.append(it)
                        elif isinstance(it, dict) and (it.get("accession") or it.get("id")):
                            accessions.append(str(it.get("accession") or it.get("id")))
                    parsed = []
                    for acc in accessions:
                        r2 = requests.get(f"{base_url}/records/{acc}", headers=HEADERS, timeout=timeout)
                        if r2.status_code == 200:
                            sp = _parse_massbank_record(r2.json(), pol_norm, ik)
                            if sp:
                                parsed.append(sp)
                        if len(parsed) >= max_records:
                            break
                    if parsed:
                        return parsed
            except Exception:
                pass

        if mirror_reachable:
            # Mirror responded cleanly with 0 hits; no need to hit backup mirror
            break

    return []


def fetch_mona_spectra(
    inchikey: str = "",
    compound_name: str = "",
    polarity: str = "+",
    timeout: float = 14.0,
    max_records: int = 12,
    diagnostics: Optional[List[str]] = None,
) -> List[ReferenceSpectrum]:
    """
    Query MoNA (MassBank of North America) REST API using Spring Filter query syntax.
    MoNA aggregates experimental MS/MS from MassBank, GNPS, HMDB, CASMI, Vaniya/Fiehn, etc.
    """
    pol_norm = _norm_pol_str(polarity)
    pol_word = "positive" if pol_norm == "+" else "negative"
    base_url = "https://mona.fiehnlab.ucdavis.edu/rest/spectra/search"
    mona_headers = dict(HEADERS)
    mona_headers["Content-Type"] = "application/json"

    ik = (inchikey or "").strip()
    cname = (compound_name or "").strip().replace("'", "").replace('"', "")

    # Spring Filter queries (per MoNA Query Guide: exists(...) with `:` and `~`)
    queries: List[str] = []
    if ik and len(ik) >= 14:
        queries.append(
            f"exists(compound.metaData.name:'InChIKey' and compound.metaData.value:'{ik}') "
            f"and exists(metaData.name:'ionization mode' and metaData.value:'{pol_word}')"
        )
        if len(ik) > 14:
            queries.append(
                f"exists(compound.metaData.name:'InChIKey' and compound.metaData.value~'{ik[:14]}*') "
                f"and exists(metaData.name:'ionization mode' and metaData.value:'{pol_word}')"
            )
    if cname:
        queries.append(
            f"exists(compound.names.name~'{cname}') "
            f"and exists(metaData.name:'ionization mode' and metaData.value:'{pol_word}')"
        )

    raw_items: List[dict] = []
    for q_str in queries:
        try:
            r = requests.get(
                base_url,
                params={"query": q_str, "size": max_records, "page": 0},
                headers=mona_headers,
                timeout=timeout,
            )
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, list) and len(data) > 0:
                    raw_items = data[:max_records]
                    break
            elif r.status_code >= 400 and diagnostics is not None:
                diagnostics.append(f"MoNA HTTP {r.status_code}")
        except requests.exceptions.RequestException as exc:
            if diagnostics is not None:
                diagnostics.append(f"MoNA连接异常: {type(exc).__name__}")
            break
        except Exception as exc:
            if diagnostics is not None:
                diagnostics.append(f"MoNA解析异常: {exc}")

    spectra: List[ReferenceSpectrum] = []
    for item in raw_items:
        try:
            spec_str = item.get("spectrum", "")
            if not spec_str:
                continue
            pairs = [tok.split(":") for tok in spec_str.strip().split() if ":" in tok]
            mzs = np.array([float(p[0]) for p in pairs], dtype=np.float64)
            ints = np.array([float(p[1]) for p in pairs], dtype=np.float64)
            if len(mzs) == 0 or float(np.max(ints)) <= 0:
                continue
            ints = ints / float(np.max(ints)) * 100.0

            meta = {
                str(m.get("name", "")).lower(): str(m.get("value", ""))
                for m in item.get("metaData", [])
            }
            ms_lvl = meta.get("ms level", "MS2").upper()
            if "MS1" in ms_lvl or ms_lvl == "1":
                continue

            acc = str(item.get("id", "MoNA"))
            lib_info = item.get("library") or {}
            lib_tag = str(lib_info.get("library") or "").strip() if isinstance(lib_info, dict) else ""
            src_label = f"MoNA/{lib_tag}" if lib_tag else "MoNA"
            ce_str = meta.get("collision energy", "")
            inst = meta.get("instrument type") or meta.get("instrument") or "MoNA"
            prec_s = meta.get("precursor m/z", "")
            m_p = re.search(r"\d+(?:\.\d+)?", prec_s) if prec_s else None
            prec_val = float(m_p.group(0)) if m_p else None

            rec_ik = ik
            for comp in item.get("compound", []):
                for cm in comp.get("metaData", []):
                    if str(cm.get("name", "")).lower() == "inchikey":
                        rec_ik = str(cm.get("value", ""))

            spectra.append(
                ReferenceSpectrum(
                    source=src_label,
                    accession=acc,
                    title=f"{src_label} {acc} ({inst})",
                    polarity=pol_norm,
                    collision_energy_str=ce_str,
                    collision_energy_val=_parse_ce_number(ce_str),
                    instrument_type=inst,
                    precursor_mz=prec_val,
                    inchikey=rec_ik,
                    mzs=mzs,
                    intensities=ints,
                )
            )
        except Exception:
            continue

    return spectra


def parse_msp_bytes(msp_bytes: bytes, source_label: str = "Local MSP") -> List[ReferenceSpectrum]:
    """Parse an uploaded or bundled .msp library file (HMDB / MassBank / MoNA / GNPS / NIST format)."""
    text = msp_bytes.decode("utf-8", errors="ignore")
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip())
    spectra: List[ReferenceSpectrum] = []

    for idx, blk in enumerate(blocks, 1):
        lines = [l.strip() for l in blk.splitlines() if l.strip()]
        if not lines:
            continue
        meta: Dict[str, str] = {}
        mzs_list: List[float] = []
        ints_list: List[float] = []
        in_peaks = False
        for line in lines:
            if not in_peaks and ":" in line:
                k, v = line.split(":", 1)
                k_low = k.strip().lower()
                meta[k_low] = v.strip()
                if k_low == "num peaks":
                    in_peaks = True
            else:
                parts = re.split(r"[\s,;]+", line)
                if len(parts) >= 2:
                    try:
                        mzs_list.append(float(parts[0]))
                        ints_list.append(float(parts[1]))
                    except ValueError:
                        pass
        if not mzs_list:
            continue
        mzs = np.asarray(mzs_list, dtype=np.float64)
        ints = np.asarray(ints_list, dtype=np.float64)
        if float(np.max(ints)) <= 0:
            continue
        ints = ints / float(np.max(ints)) * 100.0

        name = meta.get("name", f"MSP_{idx}")
        pol = _norm_pol_str(meta.get("ionmode") or meta.get("ion_mode") or meta.get("polarity") or "+")
        ce_str = meta.get("collision_energy") or meta.get("collisionenergy") or meta.get("ce") or ""
        inst = meta.get("instrumenttype") or meta.get("instrument_type") or meta.get("instrument") or source_label
        ik = meta.get("inchikey", "")
        if not ik and "comments" in meta:
            m_ik = re.search(r"InChIKey=([A-Z]{14}-[A-Z]{10}-[A-Z])", meta["comments"])
            if m_ik:
                ik = m_ik.group(1)
        prec_s = meta.get("precursormz") or meta.get("precursor_mz") or meta.get("precursor m/z") or ""
        try:
            prec_val = float(re.findall(r"\d+(?:\.\d+)?", prec_s)[0]) if prec_s else None
        except Exception:
            prec_val = None

        spectra.append(
            ReferenceSpectrum(
                source=source_label,
                accession=meta.get("db#", f"MSP-{idx}"),
                title=name,
                polarity=pol,
                collision_energy_str=ce_str,
                collision_energy_val=_parse_ce_number(ce_str),
                instrument_type=inst,
                precursor_mz=prec_val,
                inchikey=ik,
                mzs=mzs,
                intensities=ints,
            )
        )
    return spectra


def load_bundled_msp_folder(data_dir: str) -> Tuple[List[ReferenceSpectrum], List[str]]:
    """Auto-load any .msp files placed in the repository's data/ folder (e.g., HMDB or curated exposomics MSP)."""
    all_sp: List[ReferenceSpectrum] = []
    loaded_names: List[str] = []
    if not data_dir or not os.path.isdir(data_dir):
        return all_sp, loaded_names
    for path in sorted(glob.glob(os.path.join(data_dir, "*.msp"))):
        fname = os.path.basename(path)
        label = f"内置MSP({os.path.splitext(fname)[0]})"
        try:
            with open(path, "rb") as f:
                sps = parse_msp_bytes(f.read(), source_label=label)
                all_sp.extend(sps)
                loaded_names.append(f"{fname} ({len(sps)}谱)")
        except Exception:
            continue
    return all_sp, loaded_names


def match_local_msp(
    local_spectra: List[ReferenceSpectrum],
    inchikey: str = "",
    en_name: str = "",
    precursor_mz: Optional[float] = None,
    polarity: str = "+",
    mz_tol: float = 0.02,
) -> List[ReferenceSpectrum]:
    """Filter uploaded or bundled MSP spectra matching a target compound."""
    pol_norm = _norm_pol_str(polarity)
    hits: List[ReferenceSpectrum] = []
    ik14 = inchikey[:14].upper() if inchikey and len(inchikey) >= 14 else ""
    en_low = en_name.strip().lower() if en_name else ""

    for sp in local_spectra:
        if sp.polarity != pol_norm:
            continue
        matched = False
        if ik14 and sp.inchikey and sp.inchikey[:14].upper() == ik14:
            matched = True
        elif en_low and en_low in sp.title.lower():
            matched = True
        elif precursor_mz is not None and sp.precursor_mz is not None and abs(sp.precursor_mz - precursor_mz) <= mz_tol:
            if not ik14 and not en_low:
                matched = True
        if matched:
            hits.append(sp)
    return hits


def fetch_reference_spectra_combined(
    inchikey: str = "",
    en_name: str = "",
    polarity: str = "+",
    local_msp: Optional[List[ReferenceSpectrum]] = None,
    precursor_mz: Optional[float] = None,
    use_massbank: bool = True,
    use_mona: bool = True,
    diagnostics: Optional[List[str]] = None,
) -> List[ReferenceSpectrum]:
    """Collect MS/MS reference spectra from local/bundled MSP, MassBank Europe, and MoNA."""
    results: List[ReferenceSpectrum] = []
    if local_msp:
        results.extend(match_local_msp(local_msp, inchikey, en_name, precursor_mz, polarity))
    if use_massbank:
        results.extend(
            fetch_massbank_spectra(
                inchikey=inchikey,
                compound_name=en_name,
                polarity=polarity,
                diagnostics=diagnostics,
            )
        )
    if use_mona and len(results) < 10:
        results.extend(
            fetch_mona_spectra(
                inchikey=inchikey,
                compound_name=en_name,
                polarity=polarity,
                diagnostics=diagnostics,
            )
        )
    return results


def build_mzcloud_url(en_name: str = "", inchikey: str = "") -> str:
    """Return mzCloud quick-lookup URL (SOP section 4.3)."""
    return "https://www.mzcloud.org/"
