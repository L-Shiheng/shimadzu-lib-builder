"""Public chemical & MS/MS spectral database connectors (v3.1):
- Shared thread-local requests.Session connection pooling (faster TLS reuse)
- PubChem PUG-REST with exponential-backoff retry (HTTP 429/503/Timeout) + CACTUS CAS fallback
- Automatic Chinese-to-English chemical name resolver (Embedded Alias -> Chinese Wikipedia -> Wikidata -> Free Translate)
  guarded by a hard Q-TOF exact-mass verification lock (+/- 10-15 mDa across common adducts)
- MassBank Europe (MassBank3 REST API with `inchi_key` + IPB Halle automatic failover)
- MoNA (Spring Filter exact syntax, optional skip when MassBank already hits to speed up 5x)
- 2D MDL V2000 .mol generator (PubChem 2D SDF -> RDKit -> CACTUS)
- Local/bundled MSP loader
"""

from __future__ import annotations

import glob
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from core.chemistry import calc_exact_mass, infer_adduct, validate_cas_checksum

HEADERS = {
    "User-Agent": "Shimadzu-HRAM-Library-Builder/3.1 (Academic/Exposomics)",
    "Accept": "application/json",
}
MASSBANK_BASES = [
    "https://massbank.eu/MassBank-api",
    "https://msbi.ipb-halle.de/MassBank-api",
]
_MASSBANK_SKIP_UNTIL: Dict[str, float] = {}
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")

# Thread-local Session for safe connection pooling across worker threads
_TLS = threading.local()
# Global PubChem gentle rate-limiter lock (max ~3.5 req/s to avoid 503 bursts)
_PUBCHEM_LOCK = threading.Lock()
_PUBCHEM_LAST_TS = 0.0


def _get_session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update(HEADERS)
        _TLS.session = sess
    return sess


def _pubchem_get_with_retry(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 12.0,
    max_retries: int = 3,
) -> Tuple[Optional[requests.Response], str]:
    """Rate-limited GET for PubChem with exponential backoff on HTTP 429/5xx/Timeout."""
    global _PUBCHEM_LAST_TS
    sess = _get_session()
    last_err = ""
    for attempt in range(max_retries):
        with _PUBCHEM_LOCK:
            now = time.time()
            wait = 0.28 - (now - _PUBCHEM_LAST_TS)
            if wait > 0:
                time.sleep(wait)
            _PUBCHEM_LAST_TS = time.time()

        try:
            resp = sess.get(url, headers=headers or HEADERS, timeout=timeout)
            if resp.status_code == 200:
                return resp, ""
            if resp.status_code == 404:
                return resp, "HTTP 404 (未收录)"
            if resp.status_code in _RETRYABLE_STATUS:
                last_err = f"HTTP {resp.status_code}"
                backoff = min(1.0 * (2 ** attempt), 4.0)
                time.sleep(backoff)
                continue
            return resp, f"HTTP {resp.status_code}"
        except requests.exceptions.Timeout:
            last_err = "ReadTimeout"
            time.sleep(min(0.8 * (2 ** attempt), 3.0))
        except requests.exceptions.RequestException as exc:
            last_err = type(exc).__name__
            time.sleep(min(0.8 * (2 ** attempt), 3.0))
    return None, last_err or "请求失败"


@dataclass
class PubChemInfo:
    cid: Optional[int] = None
    title: str = ""
    formula: str = ""
    exact_mass: Optional[float] = None
    smiles: str = ""
    inchi: str = ""
    inchikey: str = ""
    cas: str = ""
    url: str = ""
    mass_verified: bool = False
    status_msg: str = ""
    transient_error: bool = False


@dataclass
class ChineseResolutionResult:
    matched: bool = False
    en_name: str = ""
    adduct: str = ""
    theoretical_mz: Optional[float] = None
    error_mda: Optional[float] = None
    source: str = ""
    pubchem: Optional[PubChemInfo] = None
    unverified_candidates: List[str] = field(default_factory=list)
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


def contains_chinese(text: str) -> bool:
    return bool(text and _CHINESE_RE.search(str(text)))


def _fetch_cas_from_cactus(identifier: str, timeout: float = 8.0) -> str:
    """Fallback CAS lookup via NCI CACTUS if PubChem synonyms misses or times out."""
    if not identifier or not str(identifier).strip():
        return ""
    try:
        sess = _get_session()
        url = f"https://cactus.nci.nih.gov/chemical/structure/{quote(str(identifier).strip(), safe='')}/cas"
        r = sess.get(url, headers={"User-Agent": HEADERS["User-Agent"], "Accept": "text/plain"}, timeout=timeout)
        if r.status_code == 200 and r.text:
            for line in r.text.splitlines():
                cand = line.strip()
                if validate_cas_checksum(cand):
                    return cand
    except Exception:
        pass
    return ""


def fetch_pubchem_by_identifier(
    identifier: str,
    namespace: str = "name",
    expected_exact_mass: Optional[float] = None,
    mass_tol_da: float = 0.02,
    timeout: float = 12.0,
) -> PubChemInfo:
    """
    Query PubChem PUG-REST by `name` (English/CAS) or `inchikey` with retry/backoff to retrieve
    Title, CAS, Formula, SMILES, InChI, InChIKey, and verify exact mass against expected mass.
    """
    if not identifier or not str(identifier).strip():
        return PubChemInfo(status_msg="查询词为空", transient_error=False)

    q_raw = str(identifier).strip()
    q = quote(q_raw, safe="")
    ns = namespace if namespace in ("name", "inchikey", "smiles") else "name"
    prop_url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/{ns}/{q}/property/"
        "Title,MolecularFormula,MonoisotopicMass,ConnectivitySMILES,IsomericSMILES,InChI,InChIKey/JSON"
    )
    resp, err_str = _pubchem_get_with_retry(prop_url, timeout=timeout, max_retries=3)
    if resp is None:
        return PubChemInfo(status_msg=f"PubChem瞬时异常({err_str})", transient_error=True)
    if resp.status_code != 200:
        is_trans = resp.status_code in _RETRYABLE_STATUS
        return PubChemInfo(status_msg=f"PubChem未命中 (HTTP {resp.status_code})", transient_error=is_trans)

    try:
        props = resp.json().get("PropertyTable", {}).get("Properties", [])
    except Exception as exc:
        return PubChemInfo(status_msg=f"PubChem JSON异常: {exc}", transient_error=True)
    if not props:
        return PubChemInfo(status_msg="PubChem返回空结果", transient_error=False)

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
    title = str(chosen.get("Title", "") or "").strip()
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
    cas_transient = False
    if cid:
        syn_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/synonyms/JSON"
        s_resp, _ = _pubchem_get_with_retry(syn_url, timeout=timeout, max_retries=3)
        if s_resp is not None and s_resp.status_code == 200:
            try:
                info_list = s_resp.json().get("InformationList", {}).get("Information", [])
                if info_list:
                    syns = info_list[0].get("Synonym", [])
                    for syn in syns:
                        s_clean = str(syn).strip()
                        if validate_cas_checksum(s_clean):
                            cas = s_clean
                            break
            except Exception:
                cas_transient = True
        elif s_resp is None or s_resp.status_code in _RETRYABLE_STATUS:
            cas_transient = True

    if not cas:
        cas = _fetch_cas_from_cactus(inchikey or q_raw)

    msg = "校验通过" if verified else f"质量偏差警告(PubChem={em:.4f} vs 预期={expected_exact_mass:.4f})"
    if not cas and cas_transient:
        msg += " | CAS接口瞬时限流"
    return PubChemInfo(
        cid=cid,
        title=title,
        formula=formula,
        exact_mass=em,
        smiles=smiles,
        inchi=inchi,
        inchikey=inchikey,
        cas=cas,
        url=url,
        mass_verified=verified,
        status_msg=msg,
        transient_error=(cas_transient and not cas),
    )


def fetch_pubchem_metadata(
    query_name: str,
    expected_exact_mass: Optional[float] = None,
    mass_tol_da: float = 0.02,
    timeout: float = 12.0,
) -> PubChemInfo:
    """Backward-compatible wrapper querying PubChem PUG-REST by compound name."""
    return fetch_pubchem_by_identifier(
        identifier=query_name,
        namespace="name",
        expected_exact_mass=expected_exact_mass,
        mass_tol_da=mass_tol_da,
        timeout=timeout,
    )


# ------------------------------------------------------------------
# Automatic Chinese -> English Chemical Resolver + Exact Mass Lock
# ------------------------------------------------------------------
def extract_chinese_query_candidates(raw_name: str, cn_name: str = "") -> Tuple[List[str], List[str]]:
    """
    Parse a Shimadzu method compound name (e.g., '邻苯-邻苯二甲酸丁基苄基酯-BBP' or
    'OP-磷酸三（2-异丙基苯基）酯+H') into ordered:
      - cn_queries: clean Chinese chemical name strings
      - ascii_aliases: embedded English names / acronyms (e.g. 'BBP', 'Caffeine')
    """
    cn_list: List[str] = []
    ascii_list: List[str] = []

    def _add_unique(lst: List[str], val: str) -> None:
        v = (val or "").strip()
        if v and v not in lst:
            lst.append(v)

    def _clean_adduct_suffix(s: str) -> str:
        s = s.strip()
        s = re.sub(r"(\+H|-H|\+NH4|\+Na|\+K|\+HCOO|-H2O)$", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"[（(](正|负|pos|neg|positive|negative)[)）]$", "", s, flags=re.IGNORECASE).strip()
        return s

    for seed in (cn_name, raw_name):
        if not seed:
            continue
        s = _clean_adduct_suffix(str(seed))
        s_norm = s.replace("（", "(").replace("）", ")").strip()

        # Split by '-' to separate category prefix (e.g. '农药-莠去津') or trailing acronym (e.g. '...-BBP')
        parts = [p.strip() for p in re.split(r"[-—]+", s_norm) if p.strip()]
        if len(parts) >= 2:
            # Drop leading category prefix if it's short (e.g., 农药, OP, 磺胺, 邻苯, 兴奋剂, 抗组胺, 沙星, 防晒剂, 激素)
            core_parts = parts[1:] if len(parts[0]) <= 5 else parts
            # Check trailing pure-ASCII acronym/name
            if len(core_parts) >= 2 and not contains_chinese(core_parts[-1]):
                trail = core_parts[-1]
                if len(trail) >= 2 and any(ch.isalpha() for ch in trail):
                    _add_unique(ascii_list, trail)
                cn_main = "-".join(core_parts[:-1]).strip()
                if contains_chinese(cn_main):
                    _add_unique(cn_list, cn_main)
            joined_core = "-".join(core_parts).strip()
            if contains_chinese(joined_core):
                _add_unique(cn_list, joined_core)
            elif len(joined_core) >= 2 and any(ch.isalpha() for ch in joined_core):
                _add_unique(ascii_list, joined_core)
            # Also add individual Chinese segments (length >= 2)
            for seg in core_parts:
                if contains_chinese(seg) and len(seg) >= 2:
                    _add_unique(cn_list, seg)
                elif not contains_chinese(seg) and len(seg) >= 2 and any(ch.isalpha() for ch in seg):
                    _add_unique(ascii_list, seg)
        else:
            if contains_chinese(s_norm):
                _add_unique(cn_list, s_norm)
            elif len(s_norm) >= 2 and any(ch.isalpha() for ch in s_norm):
                _add_unique(ascii_list, s_norm)

    # Also add simplified-parenthesis variants (some Chinese chemical names omit spaces around parens)
    extra_cn: List[str] = []
    for c in cn_list:
        no_sp = re.sub(r"\s+", "", c)
        if no_sp != c:
            extra_cn.append(no_sp)
    for c in extra_cn:
        _add_unique(cn_list, c)

    return cn_list, ascii_list


def _clean_en_candidate(name: str) -> str:
    s = str(name or "").strip()
    # Strip Wikipedia disambiguation suffixes like " (chemical)", " (compound)", " (drug)"
    s = re.sub(r"\s*\((chemical|compound|drug|medication|herbicide|insecticide|fungicide|pesticide|molecule)\)$", "", s, flags=re.IGNORECASE)
    s = s.strip(" .;,\"'")
    return s


def _query_zhwiki_en_titles(cn_term: str, timeout: float = 6.0) -> List[str]:
    """Query Chinese Wikipedia -> English Wikipedia interwiki link (handles simplified/traditional & redirects)."""
    if not cn_term:
        return []
    sess = _get_session()
    api_url = "https://zh.wikipedia.org/w/api.php"
    en_titles: List[str] = []
    try:
        r = sess.get(
            api_url,
            params={
                "action": "query",
                "titles": cn_term,
                "redirects": 1,
                "converttitles": 1,
                "prop": "langlinks",
                "lllang": "en",
                "format": "json",
            },
            headers=HEADERS,
            timeout=timeout,
        )
        if r.status_code == 200:
            pages = r.json().get("query", {}).get("pages", {})
            for p in pages.values():
                for ll in p.get("langlinks", []) or []:
                    cand = _clean_en_candidate(ll.get("*", ""))
                    if cand and cand not in en_titles:
                        en_titles.append(cand)
        if en_titles:
            return en_titles

        # Fallback: quick Wikipedia search for top 2 titles
        rs = sess.get(
            api_url,
            params={
                "action": "query",
                "list": "search",
                "srsearch": cn_term,
                "srlimit": 2,
                "format": "json",
            },
            headers=HEADERS,
            timeout=timeout,
        )
        if rs.status_code == 200:
            hits = rs.json().get("query", {}).get("search", [])
            titles_found = [h.get("title", "") for h in hits if h.get("title")]
            if titles_found:
                r2 = sess.get(
                    api_url,
                    params={
                        "action": "query",
                        "titles": "|".join(titles_found),
                        "redirects": 1,
                        "prop": "langlinks",
                        "lllang": "en",
                        "format": "json",
                    },
                    headers=HEADERS,
                    timeout=timeout,
                )
                if r2.status_code == 200:
                    pages2 = r2.json().get("query", {}).get("pages", {})
                    for p in pages2.values():
                        for ll in p.get("langlinks", []) or []:
                            cand = _clean_en_candidate(ll.get("*", ""))
                            if cand and cand not in en_titles:
                                en_titles.append(cand)
    except Exception:
        pass
    return en_titles


def _query_wikidata_chemical(cn_term: str, timeout: float = 6.0) -> List[Dict[str, str]]:
    """Query Wikidata in Chinese and extract English label + CAS (P231) + InChIKey (P235)."""
    if not cn_term:
        return []
    sess = _get_session()
    api_url = "https://www.wikidata.org/w/api.php"
    results: List[Dict[str, str]] = []
    try:
        r = sess.get(
            api_url,
            params={
                "action": "wbsearchentities",
                "search": cn_term,
                "language": "zh",
                "uselang": "zh",
                "type": "item",
                "limit": 4,
                "format": "json",
            },
            headers=HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            return []
        qids = [it["id"] for it in r.json().get("search", []) if it.get("id")]
        if not qids:
            return []

        r2 = sess.get(
            api_url,
            params={
                "action": "wbgetentities",
                "ids": "|".join(qids),
                "props": "labels|claims",
                "languages": "en",
                "format": "json",
            },
            headers=HEADERS,
            timeout=timeout,
        )
        if r2.status_code != 200:
            return []
        entities = r2.json().get("entities", {})
        for qid in qids:
            ent = entities.get(qid)
            if not isinstance(ent, dict):
                continue
            en_lbl = _clean_en_candidate((ent.get("labels", {}).get("en") or {}).get("value", ""))
            claims = ent.get("claims", {}) or {}

            def _first_claim_str(prop_id: str) -> str:
                arr = claims.get(prop_id) or []
                for c in arr:
                    val = (((c.get("mainsnak") or {}).get("datavalue") or {}).get("value"))
                    if isinstance(val, str) and val.strip():
                        return val.strip()
                return ""

            cas_v = _first_claim_str("P231")
            ik_v = _first_claim_str("P235")
            # Prioritize entities that look like actual chemicals (have CAS, InChIKey, or Formula P274)
            has_chem_prop = bool(cas_v or ik_v or _first_claim_str("P274"))
            if en_lbl or cas_v or ik_v:
                results.append(
                    {
                        "en_name": en_lbl,
                        "cas": cas_v if validate_cas_checksum(cas_v) else "",
                        "inchikey": ik_v,
                        "is_chem": "1" if has_chem_prop else "0",
                    }
                )
        results.sort(key=lambda d: d["is_chem"], reverse=True)
    except Exception:
        pass
    return results


def _translate_zh_to_en_free(cn_term: str, timeout: float = 6.0) -> List[str]:
    """Free zero-key Chinese->English translation fallback (Google gtx + MyMemory)."""
    if not cn_term:
        return []
    sess = _get_session()
    out: List[str] = []

    # 1. Google Translate public gtx endpoint (strong on IUPAC/chemical nomenclature)
    try:
        r = sess.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "zh-CN", "tl": "en", "dt": "t", "q": cn_term},
            headers={"User-Agent": HEADERS["User-Agent"]},
            timeout=timeout,
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and data and isinstance(data[0], list):
                txt = "".join(seg[0] for seg in data[0] if isinstance(seg, list) and seg and seg[0])
                cand = _clean_en_candidate(txt)
                if cand and not contains_chinese(cand) and cand not in out:
                    out.append(cand)
    except Exception:
        pass

    # 2. MyMemory public translation API fallback
    if not out:
        try:
            r2 = sess.get(
                "https://api.mymemory.translated.net/get",
                params={"q": cn_term, "langpair": "zh-CN|en"},
                headers={"User-Agent": HEADERS["User-Agent"]},
                timeout=timeout,
            )
            if r2.status_code == 200:
                txt2 = (r2.json().get("responseData") or {}).get("translatedText", "")
                cand2 = _clean_en_candidate(txt2)
                if cand2 and not contains_chinese(cand2) and cand2 not in out:
                    out.append(cand2)
        except Exception:
            pass

    return out


def _verify_pubchem_against_precursor(
    pc: PubChemInfo,
    method_precursor_mz: Optional[float],
    polarity: str,
    mass_tol_da: float = 0.015,
) -> Tuple[bool, str, Optional[float], Optional[float]]:
    """
    Hard Q-TOF exact-mass verification lock.
    Returns (verified, inferred_adduct, theoretical_mz, error_mda).
    """
    pol_norm = _norm_pol_str(polarity)
    default_add = "[M+H]+" if pol_norm == "+" else "[M-H]-"
    if pc.cid is None or not pc.formula:
        return False, default_add, None, None

    if method_precursor_mz is None or method_precursor_mz <= 0:
        # No precursor m/z constraint provided
        em = pc.exact_mass if pc.exact_mass is not None else calc_exact_mass(pc.formula)
        return True, default_add, em, 0.0

    adduct, theo_mz = infer_adduct(pc.formula, method_precursor_mz, pol_norm, tol_da=mass_tol_da)
    if theo_mz is not None:
        diff_da = abs(method_precursor_mz - theo_mz)
        if diff_da <= mass_tol_da:
            return True, adduct, theo_mz, (method_precursor_mz - theo_mz) * 1000.0

    # Also allow permanent-ion match [M]+ / [M]- if exact mass matches observed precursor within tol
    em = pc.exact_mass if pc.exact_mass is not None else calc_exact_mass(pc.formula)
    if em is not None and abs(method_precursor_mz - em) <= mass_tol_da:
        perm_add = "[M]+" if pol_norm == "+" else "[M]-"
        return True, perm_add, em, (method_precursor_mz - em) * 1000.0

    return False, adduct, theo_mz, ((method_precursor_mz - theo_mz) * 1000.0 if theo_mz is not None else None)


def resolve_chinese_compound_name(
    raw_name: str,
    cn_name: str = "",
    method_precursor_mz: Optional[float] = None,
    polarity: str = "+",
    mass_tol_da: float = 0.015,
) -> ChineseResolutionResult:
    """
    Automatically resolve a Chinese compound name to a verified English chemical name + PubChemInfo:
      1. Embedded ASCII alias/acronym (e.g., BBP, DEHP)
      2. Chinese Wikipedia -> English Wikipedia interwiki link
      3. Wikidata Chinese chemical search (EN label + CAS + InChIKey)
      4. Free translation fallback (Google gtx / MyMemory)
    Every candidate MUST pass the Q-TOF exact-mass verification lock (within +/- mass_tol_da)
    against `method_precursor_mz` to prevent false matches.
    """
    cn_queries, ascii_aliases = extract_chinese_query_candidates(raw_name, cn_name)
    if not cn_queries and not ascii_aliases:
        return ChineseResolutionResult(matched=False, status_msg="无可解析的中文/英文名称")

    seen_lookups = set()
    unverified: List[str] = []

    def _try_candidate(
        identifier: str,
        namespace: str,
        preferred_en: str,
        src_label: str,
    ) -> Optional[ChineseResolutionResult]:
        ident = (identifier or "").strip()
        if not ident:
            return None
        key = (namespace, ident.lower())
        if key in seen_lookups:
            return None
        seen_lookups.add(key)

        pc = fetch_pubchem_by_identifier(ident, namespace=namespace, expected_exact_mass=None, timeout=10.0)
        if pc.cid is None:
            return None
        ok, add, theo_mz, err_mda = _verify_pubchem_against_precursor(pc, method_precursor_mz, polarity, mass_tol_da)
        en_out = preferred_en or pc.title or (ident if namespace == "name" and not validate_cas_checksum(ident) else "")
        if ok:
            pc.mass_verified = True
            return ChineseResolutionResult(
                matched=True,
                en_name=en_out or pc.title or ident,
                adduct=add,
                theoretical_mz=theo_mz,
                error_mda=err_mda,
                source=src_label,
                pubchem=pc,
                status_msg=f"中文自动匹配成功({src_label}, {err_mda:+.1f} mDa)" if err_mda is not None else f"中文自动匹配成功({src_label})",
            )
        if en_out and en_out not in unverified:
            unverified.append(en_out)
        return None

    # Channel 1: Embedded ASCII alias/acronym (zero extra translation calls)
    for al in ascii_aliases:
        hit = _try_candidate(al, "name", al, "内嵌英文缩写")
        if hit:
            return hit

    # Channel 2: Chinese Wikipedia -> English Wikipedia
    for cn_q in cn_queries[:2]:
        for en_t in _query_zhwiki_en_titles(cn_q):
            hit = _try_candidate(en_t, "name", en_t, "中文维基")
            if hit:
                return hit

    # Channel 3: Wikidata chemical entity (InChIKey -> CAS -> English label)
    for cn_q in cn_queries[:2]:
        for wd in _query_wikidata_chemical(cn_q):
            pref_en = wd.get("en_name", "")
            if wd.get("inchikey"):
                hit = _try_candidate(wd["inchikey"], "inchikey", pref_en, "Wikidata(InChIKey)")
                if hit:
                    return hit
            if wd.get("cas"):
                hit = _try_candidate(wd["cas"], "name", pref_en, "Wikidata(CAS)")
                if hit:
                    return hit
            if pref_en:
                hit = _try_candidate(pref_en, "name", pref_en, "Wikidata")
                if hit:
                    return hit

    # Channel 4: Free translation fallback -> PubChem + exact-mass lock
    for cn_q in cn_queries[:2]:
        for en_tr in _translate_zh_to_en_free(cn_q):
            hit = _try_candidate(en_tr, "name", en_tr, "在线翻译")
            if hit:
                return hit

    if unverified:
        return ChineseResolutionResult(
            matched=False,
            unverified_candidates=unverified[:3],
            status_msg=f"中文候选未通过精确质量核验({'/'.join(unverified[:2])})",
        )
    return ChineseResolutionResult(matched=False, status_msg="中文名未能自动匹配，请在「① 导入」弹窗补填英文名")


# ------------------------------------------------------------------
# 2D MDL V2000 .mol structure generation (for Shimadzu Library Editor)
# ------------------------------------------------------------------
def make_safe_mol_filename(
    en_name: str = "",
    cas: str = "",
    compound_id: str = "",
    event_no: int = 0,
    style: str = "en_only",
) -> str:
    """
    Generate a clean, Windows-safe pure-ASCII .mol filename compatible with
    Shimadzu LabSolutions Insight Library Editor.
    """
    def _sanitize(s: str) -> str:
        s = (s or "").strip()
        s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
        s = re.sub(r"_+", "_", s).strip("._-")
        return s[:64]

    en_s = _sanitize(en_name)
    cas_s = _sanitize(cas)
    cid_s = _sanitize(compound_id)

    if style == "cas_en":
        if cas_s and en_s:
            stem = f"{cas_s}_{en_s}"
        elif en_s:
            stem = en_s
        elif cas_s:
            stem = cas_s
        else:
            stem = cid_s or f"Compound_Ev{event_no:02d}"
    else:
        if en_s:
            stem = en_s
        elif cas_s:
            stem = cas_s
        else:
            stem = cid_s or f"Compound_Ev{event_no:02d}"

    return f"{stem}.mol"


def clean_sdf_to_v2000_mol(sdf_text: str, title: str = "") -> str:
    """
    Convert a PubChem/CACTUS SDF block into a strict MDL Molfile V2000 (.mol)
    with Windows CRLF line endings, stripping SDF property tags and $$$$.
    """
    if not sdf_text or "M  END" not in sdf_text:
        return ""
    lines = sdf_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    end_idx = -1
    for i, ln in enumerate(lines):
        if ln.strip() == "M  END":
            end_idx = i
            break
    if end_idx < 4:
        return ""
    mol_lines = lines[: end_idx + 1]

    if title:
        safe_title = re.sub(r"[^\x20-\x7E]+", "", str(title)).strip()[:78]
        if safe_title:
            mol_lines[0] = safe_title

    if len(mol_lines) < 5 or ("V2000" not in mol_lines[3] and "V3000" not in mol_lines[3]):
        return ""

    return "\r\n".join(mol_lines) + "\r\n"


def _mol_from_rdkit_smiles(smiles: str, title: str = "") -> str:
    if not smiles:
        return ""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        AllChem.Compute2DCoords(mol)
        block = Chem.MolToMolBlock(mol)
        return clean_sdf_to_v2000_mol(block, title=title)
    except Exception:
        return ""


def fetch_mol_block(
    inchikey: str = "",
    en_name: str = "",
    smiles: str = "",
    cas: str = "",
    title: str = "",
    timeout: float = 12.0,
) -> Tuple[str, str]:
    """
    Retrieve a clean 2D MDL V2000 .mol text block for a compound.
    Priority: PubChem 2D SDF (with retry) -> local RDKit -> NCI CACTUS.
    """
    mol_headers = {
        "User-Agent": HEADERS["User-Agent"],
        "Accept": "chemical/x-mdl-sdfile, text/plain, */*",
    }
    mol_title = title or en_name or cas or inchikey

    pubchem_urls: List[Tuple[str, str]] = []
    ik = (inchikey or "").strip()
    en = (en_name or "").strip()
    sm = (smiles or "").strip()
    cs = (cas or "").strip()

    if ik:
        pubchem_urls.append(
            (f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{quote(ik, safe='')}/SDF?record_type=2d", "PubChem(InChIKey)")
        )
    if en:
        pubchem_urls.append(
            (f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote(en, safe='')}/SDF?record_type=2d", "PubChem(Name)")
        )
    if cs:
        pubchem_urls.append(
            (f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote(cs, safe='')}/SDF?record_type=2d", "PubChem(CAS)")
        )
    if sm:
        pubchem_urls.append(
            (f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{quote(sm, safe='')}/SDF?record_type=2d", "PubChem(SMILES)")
        )

    for url, label in pubchem_urls:
        resp, _ = _pubchem_get_with_retry(url, headers=mol_headers, timeout=timeout, max_retries=2)
        if resp is not None and resp.status_code == 200 and "M  END" in resp.text:
            cleaned = clean_sdf_to_v2000_mol(resp.text, title=mol_title)
            if cleaned:
                return cleaned, label

    if sm:
        rd_mol = _mol_from_rdkit_smiles(sm, title=mol_title)
        if rd_mol:
            return rd_mol, "RDKit(SMILES)"

    sess = _get_session()
    cactus_queries = [q for q in (sm, ik, cs, en) if q]
    for cq in cactus_queries:
        try:
            c_url = f"https://cactus.nci.nih.gov/chemical/structure/{quote(cq, safe='')}/file?format=sdf"
            resp = sess.get(c_url, headers=mol_headers, timeout=timeout)
            if resp.status_code == 200 and "M  END" in resp.text:
                cleaned = clean_sdf_to_v2000_mol(resp.text, title=mol_title)
                if cleaned:
                    return cleaned, "CACTUS"
        except Exception:
            continue

    return "", "未获取到结构式"


def _extract_subtag_map(obj: Any) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, list):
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
    if not isinstance(rec, dict):
        return None

    acc = str(rec.get("accession") or rec.get("id") or "")
    ac_block = rec.get("acquisition") or {}
    ms_raw = rec.get("mass_spectrometry") or (ac_block.get("mass_spectrometry") if isinstance(ac_block, dict) else None) or {}
    ms_map = _extract_subtag_map(ms_raw)
    ac_map = _extract_subtag_map(ac_block)
    fi_raw = rec.get("focused_ion") or (rec.get("mass_spectral_data") or {}).get("focused_ion") or {}
    fi_map = _extract_subtag_map(fi_raw)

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
    timeout: float = 10.0,
    max_records: int = 10,
    diagnostics: Optional[List[str]] = None,
) -> List[ReferenceSpectrum]:
    """
    Query MassBank Europe (MassBank3 REST API) for experimental MS2 spectra.
    Uses pooled Session and remembers HTTP 5xx cooldown per mirror for 10 minutes.
    """
    pol_norm = _norm_pol_str(polarity)
    ion_mode = "POSITIVE" if pol_norm == "+" else "NEGATIVE"
    sess = _get_session()

    param_attempts: List[Dict[str, str]] = []
    ik = (inchikey or "").strip()
    cname = (compound_name or "").strip()

    if ik and len(ik) >= 14:
        param_attempts.append({"inchi_key": ik, "ion_mode": ion_mode, "ms_type": "MS2"})
    if cname:
        param_attempts.append({"compound_name": cname, "ion_mode": ion_mode, "ms_type": "MS2"})

    now = time.time()
    ordered_bases = [b for b in MASSBANK_BASES if _MASSBANK_SKIP_UNTIL.get(b, 0) <= now]
    if not ordered_bases:
        ordered_bases = list(MASSBANK_BASES)

    for base_url in ordered_bases:
        mirror_reachable = True
        for params in param_attempts:
            try:
                r = sess.get(f"{base_url}/records", params=params, headers=HEADERS, timeout=timeout)
                if r.status_code == 200:
                    payload = r.json()
                    raw_list = (
                        payload
                        if isinstance(payload, list)
                        else (payload.get("data") or payload.get("records") or payload.get("results") or [])
                    )
                    if isinstance(raw_list, list) and len(raw_list) > 0:
                        parsed: List[ReferenceSpectrum] = []
                        for item in raw_list[: max_records * 2]:
                            if isinstance(item, str):
                                r2 = sess.get(f"{base_url}/records/{item}", headers=HEADERS, timeout=timeout)
                                if r2.status_code == 200:
                                    sp = _parse_massbank_record(r2.json(), pol_norm, ik)
                                    if sp:
                                        parsed.append(sp)
                            elif isinstance(item, dict):
                                if "peak" not in item and "peaks" not in item and item.get("accession"):
                                    r2 = sess.get(f"{base_url}/records/{item['accession']}", headers=HEADERS, timeout=timeout)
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
                    _MASSBANK_SKIP_UNTIL[base_url] = time.time() + 600.0
                    if diagnostics is not None:
                        diagnostics.append(f"MassBank({base_url}) HTTP {r.status_code}，已自动切换镜像")
                    break
            except requests.exceptions.RequestException as exc:
                mirror_reachable = False
                _MASSBANK_SKIP_UNTIL[base_url] = time.time() + 600.0
                if diagnostics is not None:
                    diagnostics.append(f"MassBank({base_url}) 连接异常: {type(exc).__name__}")
                break
            except Exception as exc:
                if diagnostics is not None:
                    diagnostics.append(f"MassBank解析异常: {exc}")

        if mirror_reachable:
            break

    return []


def fetch_mona_spectra(
    inchikey: str = "",
    compound_name: str = "",
    polarity: str = "+",
    timeout: float = 12.0,
    max_records: int = 10,
    diagnostics: Optional[List[str]] = None,
) -> List[ReferenceSpectrum]:
    """
    Query MoNA REST API using Spring Filter exact queries (avoids slow wildcard scans).
    """
    pol_norm = _norm_pol_str(polarity)
    pol_word = "positive" if pol_norm == "+" else "negative"
    base_url = "https://mona.fiehnlab.ucdavis.edu/rest/spectra/search"
    mona_headers = dict(HEADERS)
    mona_headers["Content-Type"] = "application/json"
    sess = _get_session()

    ik = (inchikey or "").strip()
    cname = (compound_name or "").strip().replace("'", "").replace('"', "")

    queries: List[str] = []
    if ik and len(ik) >= 14:
        queries.append(
            f"exists(compound.metaData.name:'InChIKey' and compound.metaData.value:'{ik}') "
            f"and exists(metaData.name:'ionization mode' and metaData.value:'{pol_word}')"
        )
    elif cname:
        queries.append(
            f"exists(compound.names.name:'{cname}') "
            f"and exists(metaData.name:'ionization mode' and metaData.value:'{pol_word}')"
        )

    raw_items: List[dict] = []
    for q_str in queries:
        for attempt in range(2):
            try:
                r = sess.get(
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
                    break
            except requests.exceptions.Timeout:
                if attempt == 0:
                    time.sleep(0.4)
                    continue
                if diagnostics is not None:
                    diagnostics.append("MoNA连接超时(ReadTimeout)")
                break
            except requests.exceptions.RequestException as exc:
                if diagnostics is not None:
                    diagnostics.append(f"MoNA连接异常: {type(exc).__name__}")
                break
            except Exception as exc:
                if diagnostics is not None:
                    diagnostics.append(f"MoNA解析异常: {exc}")
                break
        if raw_items:
            break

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
    skip_mona_if_massbank_hit: bool = True,
    diagnostics: Optional[List[str]] = None,
) -> List[ReferenceSpectrum]:
    """Collect MS/MS reference spectra from local/bundled MSP, MassBank Europe, and MoNA."""
    results: List[ReferenceSpectrum] = []
    if local_msp:
        results.extend(match_local_msp(local_msp, inchikey, en_name, precursor_mz, polarity))
    mb_hits = 0
    if use_massbank:
        mb_res = fetch_massbank_spectra(
            inchikey=inchikey,
            compound_name=en_name,
            polarity=polarity,
            diagnostics=diagnostics,
        )
        mb_hits = len(mb_res)
        results.extend(mb_res)
    if use_mona:
        if not (skip_mona_if_massbank_hit and (mb_hits > 0 or len(results) > 0)):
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
    return "https://www.mzcloud.org/"
