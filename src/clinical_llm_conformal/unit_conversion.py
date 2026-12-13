"""Conservative unit conversion; never infer missing or ambiguous units."""
from __future__ import annotations
import math

ALIASES = {
    '°f':'degF', 'degf':'degF', 'fahrenheit':'degF',
    '°c':'degC', 'degc':'degC', 'celsius':'degC',
    'lb':'lb', 'lbs':'lb', 'lbs.':'lb', 'pounds':'lb',
    'kg':'kg', 'inch':'in', 'inches':'in', 'in':'in', 'cm':'cm',
    'mmhg':'mmHg', 'bpm':'bpm', 'insp/min':'insp/min', '%':'%',
    'l/min':'L/min', 'ml':'mL', 'cmh2o':'cmH2O', 'mm':'mm',
}
CONVERSIONS = {
    'fahrenheit_to_celsius': ('degF','degC',5/9,-32*5/9),
    'pounds_to_kg': ('lb','kg',0.45359237,0),
    'inches_to_cm': ('in','cm',2.54,0),
}
SUPPORTED = {'unverified','identity',*CONVERSIONS}

def normalize_numeric(value, raw_unit, canonical_unit, conversion):
    """Return (value, unit, status); callers retain original fields separately."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None, None, 'missing_or_nonnumeric'
    if not math.isfinite(x):
        return None, None, 'missing_or_nonnumeric'
    if conversion not in SUPPORTED:
        raise ValueError(f'Unknown conversion: {conversion}')
    if conversion == 'unverified' or not canonical_unit:
        return None, None, 'unit_unverified'
    if not isinstance(raw_unit, str) or not raw_unit.strip():
        return None, None, 'unit_missing'
    source = ALIASES.get(raw_unit.strip().lower())
    if conversion == 'identity':
        if source != canonical_unit:
            return None, None, 'unit_mismatch'
        return x, canonical_unit, 'normalized'
    expected, target, scale, offset = CONVERSIONS[conversion]
    if source != expected or target != canonical_unit:
        return None, None, 'unit_mismatch'
    return x*scale+offset, target, 'normalized'
