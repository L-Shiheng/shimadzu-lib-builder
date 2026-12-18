"""Chemistry utilities: exact mass, adduct inference, and fast subformula validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# IUPAC monoisotopic atomic masses
MONO_MASS: Dict[str, float] = {
    "H": 1.00782503223,
    "D": 2.01410177812,
    "C": 12.0,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "Na": 22.9897692820,
    "P": 30.97376199842,
    "S": 31.9720711744,
    "Cl": 34.968852682,
    "K": 38.9637064864,
    "Br": 78.9183376,
    "I": 126.9044719,
    "Si": 27.97692653465,
    "B": 11.00930536,
}

ELECTRON_MASS = 0.000548579909
PROTON_MASS = MONO_MASS["H"] - ELECTRON_MASS

ADDUCT_DELTAS: Dict[str, Tuple[str, Dict[str, int], float]] = {
    "[M+H]+": ("+", {"H": 1}, PROTON_MASS),
    "[M+NH4]+": ("+", {"N": 1, "H": 4}, MONO_MASS["N"] + 4 * MONO_MASS["H"] - ELECTRON_MASS),
    "[M+Na]+": ("+", {"Na": 1}, MONO_MASS["Na"] - ELECTRON_MASS),
    "[M+K]+": ("+", {"K": 1}, MONO_MASS["K"] - ELECTRON_MASS),
    "[M]+": ("+", {}, 0.0),  # Formula already represents permanent cation (e.g., C20H28NO+)
    "[M-H2O+H]+": ("+", {"H": -1, "O": -1}, -MONO_MASS["O"] - MONO_MASS["H"] - ELECTRON_MASS),
    "[M-H]-": ("-", {"H": -1}, -PROTON_MASS),
    "[M+HCOO]-": ("-", {"C": 1, "H": 1, "O": 2}, MONO_MASS["C"] + MONO_MASS["H"] + 2 * MONO_MASS["O"] + ELECTRON_MASS),
    "[M+FA-H]-": ("-", {"C": 1, "H": 1, "O": 2}, MONO_MASS["C"] + MONO_MASS["H"] + 2 * MONO_MASS["O"] + ELECTRON_MASS),
    "[M+CH3COO]-": ("-", {"C": 2, "H": 3, "O": 2}, 2 * MONO_MASS["C"] + 3 * MONO_MASS["H"] + 2 * MONO_MASS["O"] + ELECTRON_MASS),
    "[M+Cl]-": ("-", {"Cl": 1}, MONO_MASS["Cl"] + ELECTRON_MASS),
    "[M]-": ("-", {}, 0.0),
}

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


@dataclass
class SubformulaHit:
    formula: str
    theoretical_mz: float
    error_mda: float
    error_ppm: float
    rdbe: float


def parse_formula(formula: str) -> Optional[Dict[str, int]]:
    """Parse an ASCII molecular formula (supports D and trailing +/- charge)."""
    if not formula or not isinstance(formula, str):
        return None
    s = formula.strip()
    if not s or s.lower() == "nan":
        return None
    if s.endswith("+") or s.endswith("-"):
        s = s[:-1]
    tokens = _FORMULA_TOKEN_RE.findall(s)
    if not tokens or "".join(el + cnt for el, cnt in tokens) != s:
        return None
    counts: Dict[str, int] = {}
    for el, cnt in tokens:
        if el not in MONO_MASS:
            return None
        counts[el] = counts.get(el, 0) + (int(cnt) if cnt else 1)
    return counts


def format_formula_hill(counts: Dict[str, int], charge: str = "") -> str:
    """Format element counts in Hill notation."""
    parts: List[str] = []
    ordered_keys: List[str] = []
    if "C" in counts and counts["C"] > 0:
        ordered_keys.append("C")
        if "H" in counts and counts["H"] > 0:
            ordered_keys.append("H")
        if "D" in counts and counts["D"] > 0:
            ordered_keys.append("D")
        ordered_keys.extend(sorted(k for k in counts if k not in ("C", "H", "D") and counts[k] > 0))
    else:
        ordered_keys.extend(sorted(k for k in counts if counts[k] > 0))
    for k in ordered_keys:
        c = counts[k]
        parts.append(k if c == 1 else f"{k}{c}")
    return "".join(parts) + charge


def calc_exact_mass(formula: str) -> Optional[float]:
    """Calculate neutral monoisotopic mass (or cation mass if formula ends with +)."""
    if not formula or not isinstance(formula, str):
        return None
    s = formula.strip()
    is_cation = s.endswith("+")
    is_anion = s.endswith("-")
    counts = parse_formula(s)
    if counts is None:
        return None
    mass = sum(MONO_MASS[el] * cnt for el, cnt in counts.items())
    if is_cation:
        mass -= ELECTRON_MASS
    elif is_anion:
        mass += ELECTRON_MASS
    return mass


def calc_precursor_mz(formula: str, adduct: str = "[M+H]+") -> Optional[float]:
    """Calculate theoretical precursor m/z from formula and adduct."""
    em = calc_exact_mass(formula)
    if em is None:
        return None
    adduct = (adduct or "[M+H]+").strip()
    if adduct in ADDUCT_DELTAS:
        _, _, delta = ADDUCT_DELTAS[adduct]
        return em + delta
    # Fallback by polarity hint
    if adduct.endswith("-"):
        return em - PROTON_MASS
    return em + PROTON_MASS


def infer_adduct(formula: str, observed_mz: float, polarity: str = "+", tol_da: float = 0.02) -> Tuple[str, Optional[float]]:
    """Infer best adduct matching observed precursor m/z."""
    em = calc_exact_mass(formula)
    if em is None:
        return ("[M+H]+" if polarity == "+" else "[M-H]-"), None
    pol_norm = "-" if str(polarity).strip() in ("-", "负", "negative", "NEG") else "+"
    best_adduct = "[M+H]+" if pol_norm == "+" else "[M-H]-"
    best_diff = 1e9
    best_mz = None
    for add, (add_pol, _, delta) in ADDUCT_DELTAS.items():
        if add_pol != pol_norm:
            continue
        # Only allow [M]+ / [M]- if formula carries explicit charge or matches closely
        if add == "[M]+" and not str(formula).strip().endswith("+"):
            continue
        if add == "[M]-" and not str(formula).strip().endswith("-"):
            continue
        theo = em + delta
        diff = abs(theo - observed_mz)
        if diff < best_diff:
            best_diff = diff
            best_adduct = add
            best_mz = theo
    if best_diff <= tol_da:
        return best_adduct, best_mz
    default_add = "[M+H]+" if pol_norm == "+" else "[M-H]-"
    return default_add, calc_precursor_mz(formula, default_add)


def precursor_atom_budget(formula: str, adduct: str = "[M+H]+") -> Optional[Dict[str, int]]:
    """Return maximum available atom counts in the ionized precursor."""
    base = parse_formula(formula)
    if base is None:
        return None
    budget = dict(base)
    if adduct in ADDUCT_DELTAS:
        _, atom_delta, _ = ADDUCT_DELTAS[adduct]
        for el, d in atom_delta.items():
            budget[el] = max(0, budget.get(el, 0) + d)
    return {k: v for k, v in budget.items() if v > 0}


def calc_rdbe(counts: Dict[str, int]) -> float:
    """Ring and Double Bond Equivalent (RDBE) for fragment ions."""
    c = counts.get("C", 0) + counts.get("Si", 0)
    h_eq = (
        counts.get("H", 0)
        + counts.get("D", 0)
        + counts.get("F", 0)
        + counts.get("Cl", 0)
        + counts.get("Br", 0)
        + counts.get("I", 0)
    )
    n_eq = counts.get("N", 0) + counts.get("P", 0)
    return c - 0.5 * h_eq + 0.5 * n_eq + 1.0


def find_valid_subformulas(
    fragment_mz: float,
    parent_formula: str,
    adduct: str = "[M+H]+",
    polarity: str = "+",
    ppm_tol: float = 10.0,
    min_da_tol: float = 0.005,
    max_hits: int = 8,
) -> List[SubformulaHit]:
    """
    Enumerate chemically valid ion subformulas within tolerance of fragment_mz.
    Uses branch-and-bound DFS solving H count analytically at leaves (fast pure Python).
    """
    budget = precursor_atom_budget(parent_formula, adduct)
    if not budget or fragment_mz <= 0:
        return []

    pol_norm = "-" if str(polarity).strip() in ("-", "负", "negative", "NEG") else "+"
    # Neutral atomic mass equivalent of the fragment ion
    target_neutral = fragment_mz + ELECTRON_MASS if pol_norm == "+" else fragment_mz - ELECTRON_MASS
    tol_da = max(fragment_mz * ppm_tol * 1e-6, min_da_tol)

    max_h = budget.get("H", 0)
    heavy_elems = sorted(
        [(el, budget[el], MONO_MASS[el]) for el in budget if el != "H"],
        key=lambda x: x[2],
        reverse=True,
    )
    n_heavy = len(heavy_elems)
    # Suffix max mass for pruning
    suffix_max = [0.0] * (n_heavy + 1)
    suffix_max[n_heavy] = max_h * MONO_MASS["H"]
    for i in range(n_heavy - 1, -1, -1):
        suffix_max[i] = suffix_max[i + 1] + heavy_elems[i][1] * heavy_elems[i][2]

    m_h = MONO_MASS["H"]
    hits: List[SubformulaHit] = []
    current: Dict[str, int] = {}

    def dfs(idx: int, rem_mass: float) -> None:
        if len(hits) >= 40:  # hard cap before sorting
            return
        if rem_mass < -tol_da:
            return
        if rem_mass > suffix_max[idx] + tol_da:
            return

        if idx == n_heavy:
            # Solve H directly
            if rem_mass < -tol_da:
                return
            h_est = int(round(rem_mass / m_h))
            if h_est < 0 or h_est > max_h:
                return
            diff = h_est * m_h - rem_mass  # (calc_neutral - target_neutral)
            if abs(diff) > tol_da:
                return
            counts = {k: v for k, v in current.items() if v > 0}
            if h_est > 0:
                counts["H"] = h_est
            if not counts:
                return
            # At least 1 heavy atom unless H+
            heavy_total = sum(v for k, v in counts.items() if k not in ("H", "D"))
            if heavy_total == 0:
                return
            rdbe = calc_rdbe(counts)
            # Standard MS/MS ion RDBE validity window
            if rdbe < -0.5:
                return
            theo_neutral = sum(MONO_MASS[el] * cnt for el, cnt in counts.items())
            theo_mz = theo_neutral - ELECTRON_MASS if pol_norm == "+" else theo_neutral + ELECTRON_MASS
            err_da = fragment_mz - theo_mz
            err_ppm = (err_da / theo_mz) * 1e6
            hits.append(
                SubformulaHit(
                    formula=format_formula_hill(counts, charge=pol_norm),
                    theoretical_mz=theo_mz,
                    error_mda=err_da * 1000.0,
                    error_ppm=err_ppm,
                    rdbe=rdbe,
                )
            )
            return

        el, max_cnt, m_el = heavy_elems[idx]
        upper = min(max_cnt, int((rem_mass + tol_da) // m_el))
        if upper < 0:
            return
        # Lower bound from suffix_max
        min_needed = rem_mass - suffix_max[idx + 1] - tol_da
        lower = max(0, int(min_needed // m_el))
        for cnt in range(lower, upper + 1):
            current[el] = cnt
            dfs(idx + 1, rem_mass - cnt * m_el)
        current.pop(el, None)

    dfs(0, target_neutral)
    hits.sort(key=lambda h: (abs(h.error_ppm), abs(h.rdbe - 0.5)))
    return hits[:max_hits]


def validate_cas_checksum(cas: str) -> bool:
    """Validate standard CAS Registry Number check digit."""
    if not cas or not isinstance(cas, str):
        return False
    m = re.match(r"^(\d{2,7})-(\d{2})-(\d)$", cas.strip())
    if not m:
        return False
    digits = m.group(1) + m.group(2)
    check = int(m.group(3))
    total = sum(int(d) * (idx + 1) for idx, d in enumerate(reversed(digits)))
    return (total % 10) == check
