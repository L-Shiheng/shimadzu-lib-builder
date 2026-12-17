"""Public chemical & MS/MS spectral database connectors: PubChem, MassBank Europe, MoNA, local MSP, and mzCloud links."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import numpy as np
import requests

from core.chemistry import calc_exact_mass, validate_cas_checksum

HEADERS = {"User-Agent": "Shimadzu-HRAM-Library-Builder/1.0 (Academic/Exposomics)"}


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


def _norm_pol_str(val: str) -> str:
    s = str(val or "").strip().upper()
    if s in ("-", "NEG", "NEGATIVE", "N", "负"):
        return "-"
    return "+"


def fetch_pubchem_metadata(
    query_name: str,
    expected_exact_mass: Optional[float] = None,
    mass_tol_da: float = 0.02,
    timeout: float = 10.0,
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

    # Pick the candidate whose monoisotopic mass best matches expected_exact_mass (if provided)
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
    smiles = str(chosen.get("IsomericSMILES") or chosen.get("ConnectivitySMILES") or chosen.get("CanonicalSMILES") or "").strip()
    inchi = str(chosen.get("InChI", "") or "").strip()
    inchikey = str(chosen.get("InChIKey", "") or "").strip()
    url = f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid else ""

    # Fetch synonyms to extract validated CAS number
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


def fetch_massbank_spectra(
    inchikey: str = "",
    compound_name: str = "",
    polarity: str = "+",
    timeout: float = 12.0,
    max_records: int = 12,
) -> List[ReferenceSpectrum]:
    """
    Query MassBank Europe REST API for experimental MS2 spectra.
    Falls back from full InChIKey -> 14-char connectivity block -> compound name.
    """
    pol_norm = _norm_pol_str(polarity)
    ion_mode = "POSITIVE" if pol_norm == "+" else "NEGATIVE"
    base_url = "https://massbank.eu/MassBank-api/records/search"

    query_attempts: List[Dict[str, str]] = []
    if inchikey and len(inchikey) >= 14:
        query_attempts.append({"inchikey": inchikey, "ion_mode": ion_mode, "ms_type": "MS2"})
        if len(inchikey) > 14:
            query_attempts.append({"inchikey": inchikey[:14], "ion_mode": ion_mode, "ms_type": "MS2"})
    if compound_name:
        query_attempts.append({"compound_name": compound_name, "ion_mode": ion_mode, "ms_type": "MS2"})

    raw_records: List[dict] = []
    for params in query_attempts:
        try:
            r = requests.get(base_url, params=params, headers=HEADERS, timeout=timeout)
            if r.status_code != 200:
                continue
            payload = r.json()
            data = payload.get("data", payload) if isinstance(payload, dict) else payload
            if isinstance(data, list) and len(data) > 0:
                raw_records = data[:max_records]
                break
        except Exception:
            continue

    spectra: List[ReferenceSpectrum] = []
    for rec in raw_records:
        try:
            # Handle both full record objects and summary objects requiring accession fetch
            acc = rec.get("accession") or rec.get("id") or ""
            peak_block = rec.get("peak")
            if not peak_block and acc:
                r2 = requests.get(f"https://massbank.eu/MassBank-api/records/{acc}", headers=HEADERS, timeout=timeout)
                if r2.status_code == 200:
                    rec = r2.json()
                    peak_block = rec.get("peak")

            peaks_list = []
            if isinstance(peak_block, dict):
                inner = peak_block.get("peak", peak_block)
                if isinstance(inner, dict):
                    peaks_list = inner.get("values", [])
                elif isinstance(inner, list):
                    peaks_list = inner
            elif isinstance(peak_block, list):
                peaks_list = peak_block

            if not peaks_list:
                continue

            mzs = np.array([float(p["mz"]) for p in peaks_list if "mz" in p], dtype=np.float64)
            ints = np.array(
                [float(p.get("rel", p.get("intensity", 0))) for p in peaks_list if "mz" in p],
                dtype=np.float64,
            )
            if len(mzs) == 0 or float(np.max(ints)) <= 0:
                continue
            ints = ints / float(np.max(ints)) * 100.0

            ms_block = rec.get("mass_spectrometry", {}) or {}
            ac_block = rec.get("acquisition", {}) or {}
            inst_type = str(ms_block.get("instrument_type") or rec.get("instrument_type") or "HRAM")
            ce_str = str(ms_block.get("collision_energy") or ac_block.get("collision_energy") or "")
            if isinstance(ce_str, list):
                ce_str = ", ".join(str(x) for x in ce_str)
            prec = ms_block.get("precursor_mz") or rec.get("precursor_mz")
            prec_val = float(prec) if prec is not None else None
            title = str(rec.get("title") or f"MassBank {acc}")
            ik = str(rec.get("inchikey") or inchikey or "")

            spectra.append(
                ReferenceSpectrum(
                    source="MassBank",
                    accession=str(acc),
                    title=title,
                    polarity=pol_norm,
                    collision_energy_str=ce_str,
                    collision_energy_val=_parse_ce_number(ce_str),
                    instrument_type=inst_type,
                    precursor_mz=prec_val,
                    inchikey=ik,
                    mzs=mzs,
                    intensities=ints,
                )
            )
        except Exception:
            continue

    return spectra


def fetch_mona_spectra(
    inchikey: str = "",
    compound_name: str = "",
    polarity: str = "+",
    timeout: float = 12.0,
    max_records: int = 12,
) -> List[ReferenceSpectrum]:
    """Query MoNA (MassBank of North America) REST API for MS2 spectra."""
    pol_norm = _norm_pol_str(polarity)
    pol_word = "positive" if pol_norm == "+" else "negative"
    base_url = "https://mona.fiehnlab.ucdavis.edu/rest/spectra/search"

    queries: List[str] = []
    if inchikey and len(inchikey) >= 14:
        queries.append(
            f'compound.metaData=q=\'name=="InChIKey" and value=="{inchikey}"\' '
            f'and metaData=q=\'name=="ionization mode" and value=="{pol_word}"\''
        )
        if len(inchikey) > 14:
            queries.append(
                f'compound.metaData=q=\'name=="InChIKey" and value=match="{inchikey[:14]}.*"\' '
                f'and metaData=q=\'name=="ionization mode" and value=="{pol_word}"\''
            )
    if compound_name:
        safe_name = compound_name.replace('"', "")
        queries.append(
            f'compound.names=q=\'name=="{safe_name}"\' '
            f'and metaData=q=\'name=="ionization mode" and value=="{pol_word}"\''
        )

    raw_items: List[dict] = []
    for q_str in queries:
        try:
            r = requests.get(
                base_url,
                params={"query": q_str, "size": max_records},
                headers=HEADERS,
                timeout=timeout,
            )
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, list) and len(data) > 0:
                    raw_items = data[:max_records]
                    break
        except Exception:
            continue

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
            ce_str = meta.get("collision energy", "")
            inst = meta.get("instrument type") or meta.get("instrument") or "MoNA"
            prec_s = meta.get("precursor m/z", "")
            prec_val = float(prec_s) if prec_s and re.match(r"^\d+(\.\d+)?$", prec_s.strip()) else None

            ik = inchikey
            for comp in item.get("compound", []):
                for cm in comp.get("metaData", []):
                    if str(cm.get("name", "")).lower() == "inchikey":
                        ik = str(cm.get("value", ""))

            spectra.append(
                ReferenceSpectrum(
                    source="MoNA",
                    accession=acc,
                    title=f"MoNA {acc} ({inst})",
                    polarity=pol_norm,
                    collision_energy_str=ce_str,
                    collision_energy_val=_parse_ce_number(ce_str),
                    instrument_type=inst,
                    precursor_mz=prec_val,
                    inchikey=ik,
                    mzs=mzs,
                    intensities=ints,
                )
            )
        except Exception:
            continue

    return spectra


def parse_msp_bytes(msp_bytes: bytes) -> List[ReferenceSpectrum]:
    """Parse an uploaded local .msp library file (MassBank / MoNA / GNPS / NIST export format)."""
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
        inst = meta.get("instrumenttype") or meta.get("instrument_type") or meta.get("instrument") or "Local MSP"
        ik = meta.get("inchikey", "")
        prec_s = meta.get("precursormz") or meta.get("precursor_mz") or meta.get("precursor m/z") or ""
        try:
            prec_val = float(re.findall(r"\d+(?:\.\d+)?", prec_s)[0]) if prec_s else None
        except Exception:
            prec_val = None

        spectra.append(
            ReferenceSpectrum(
                source="Local MSP",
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


def match_local_msp(
    local_spectra: List[ReferenceSpectrum],
    inchikey: str = "",
    en_name: str = "",
    precursor_mz: Optional[float] = None,
    polarity: str = "+",
    mz_tol: float = 0.02,
) -> List[ReferenceSpectrum]:
    """Filter uploaded local MSP spectra matching a target compound."""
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
            # Weak fallback only if no name/IK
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
) -> List[ReferenceSpectrum]:
    """Collect MS/MS reference spectra from local MSP, MassBank Europe, and MoNA."""
    results: List[ReferenceSpectrum] = []
    if local_msp:
        results.extend(match_local_msp(local_msp, inchikey, en_name, precursor_mz, polarity))
    if use_massbank:
        results.extend(fetch_massbank_spectra(inchikey=inchikey, compound_name=en_name, polarity=polarity))
    if use_mona and len(results) < 8:
        results.extend(fetch_mona_spectra(inchikey=inchikey, compound_name=en_name, polarity=polarity))
    return results


def build_mzcloud_url(en_name: str = "", inchikey: str = "") -> str:
    """Return mzCloud quick-lookup URL (SOP section 4.3)."""
    return "https://www.mzcloud.org/"
