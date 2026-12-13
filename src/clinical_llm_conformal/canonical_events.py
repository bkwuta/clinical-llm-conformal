"""Lossless mapping of classified point observations; no predictor approval."""
from __future__ import annotations
import math
import pandas as pd
from .unit_conversion import normalize_numeric

# Explicit source-specific conventions, not inferred from numeric distributions.
# No implicit units for glucose or FiO2. pH is dimensionless.
PH_ITEMS = {220274, 223830}
GLUCOSE_ITEMS = {220621, 225664, 226537}
GCS_LIMITS = {220739: 4, 223900: 5, 223901: 6}
BP_ITEMS = {220179,220180,220181,220050,220051,220052,225309,225310,225312,227243,224167,224643,227242,224322}


def _numeric(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _normalize(table, itemid, mapping, value, unit, text):
    x = _numeric(value)
    u = unit.strip().lower() if isinstance(unit, str) else ''
    if mapping['mapping_status'] == 'unmapped':
        return None, None, 'unmapped', None
    if x is None:
        return None, None, 'text_preserved' if pd.notna(text) else 'missing_or_nonnumeric', None
    if table == 'chartevents':
        if itemid in PH_ITEMS:
            if u in ('units', 'ph', '1'):
                return x, '1', 'normalized', 'recorded_dimensionless_unit'
            return None, None, 'unit_missing' if not u else 'unit_mismatch', None
        if itemid in GLUCOSE_ITEMS:
            if u == 'mg/dl':
                return x, 'mg/dL', 'normalized', 'recorded_unit'
            return None, None, 'unit_missing' if not u else 'unit_unverified', None
        if itemid in (224689, 224422):
            if u == ('insp/min' if itemid == 224689 else 'bpm'):
                return x, 'insp/min', 'normalized', 'source_specific_rate_unit'
            return None, None, 'unit_missing' if not u else 'unit_mismatch', None
        if itemid == 226531 and not u:
            # The source label explicitly specifies pounds. Keep this separate
            # from conversions backed by a recorded unit.
            if mapping.get('expected_label') == 'Admission Weight (lbs.)':
                return x * 0.45359237, 'kg', 'normalized_label_unit', 'catalog_item_label'
        if itemid in GCS_LIMITS:
            # Preserve numeric score AND text, including intubation qualifiers.
            # Do not impute or interpret a recorded score as an assessed score.
            if u:
                return None, None, 'unit_unverified', None
            if x.is_integer() and 1 <= x <= GCS_LIMITS[itemid]:
                return x, '1', 'recorded_score_preserved', 'dimensionless_score'
            return None, None, 'score_encoding_unverified', None
    y, target, status = normalize_numeric(x, unit, mapping.get('canonical_unit'), mapping.get('conversion','unverified'))
    return y, target, status, 'recorded_unit' if status == 'normalized' else None


def canonicalize_events(events: pd.DataFrame, catalog) -> pd.DataFrame:
    required = {'source_table','itemid','subject_id','hadm_id','event_time','available_time','eligible_strict','eligible_with_proxy','valuenum'}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f'Missing fields: {sorted(missing)}')
    # Original fields (including timestamps, source method identifiers, and
    # temporal flags) are retained verbatim. Never deduplicate observations.
    result = events.copy()
    additions = ['feature_id','display_name','measurement_method','specimen_fluid','value_type','mapping_status','broad_group','fine_group','raw_value','raw_numeric_value','raw_unit','normalized_numeric_value','normalized_text_value','canonical_unit','catalog_canonical_unit','normalization_status','normalization_evidence','flag_value_review','predictor_approved_strict']
    if set(additions) & set(result.columns):
        raise ValueError('Canonical fields already present')
    rows = []
    cache = {}
    for table, itemid, value, unit, text in zip(result.source_table,result.itemid,result.valuenum,result.get('valueuom',pd.Series(None,index=result.index,dtype=object)),result.get('value',pd.Series(None,index=result.index,dtype=object))):
        key = (table, int(itemid)) if pd.notna(itemid) else (table,None)
        if key not in cache:
            cache[key] = catalog.lookup(*key)
        m = cache[key]
        y, target, status, evidence = _normalize(*key,m,value,unit,text)
        x = _numeric(value)
        # Deliberately broad engineering review bounds, not clinical exclusions.
        flag = bool(table == 'chartevents' and itemid in BP_ITEMS and x is not None and (x <= 0 or x > 300)) if pd.notna(itemid) else False
        rows.append((m.get('feature_id'),m.get('display_name'),m.get('method'),m.get('specimen_fluid'),m.get('value_type'),m['mapping_status'],m['broad_group'],m['fine_group'],text,value,unit,y,text if m.get('value_type') in ('mixed','categorical') and pd.notna(text) else None,target,m.get('canonical_unit'),status,evidence,flag,False))
    extra = pd.DataFrame(rows, columns=additions,index=result.index)
    for c in additions:
        if c in ('raw_numeric_value','normalized_numeric_value'):
            extra[c] = pd.to_numeric(extra[c],errors='raise').astype('Float64')
        elif c in ('flag_value_review','predictor_approved_strict'):
            extra[c] = extra[c].astype(bool)
        else:
            extra[c] = extra[c].astype('string')
    # Fail closed: this stage is not a clinical predictor approval mechanism.
    return pd.concat([result,extra],axis=1)
