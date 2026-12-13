"""Candidate chart expansion; no clinical approval and no changes to PRE-5 rules."""
import pandas as pd
from .lab_integration import canonicalize_release, number

UNITS={'cmh2o':'cmH2O','sec':'s','s':'s','ml':'mL','°c':'degC','degc':'degC','ml/min':'mL/min','bpm':'bpm','mmhg':'mmHg','l/min':'L/min','%':'%','ml/beat':'mL/beat','mm':'mm'}

def normalize_chart(value, raw_unit, rule):
    n=number(value)
    u=raw_unit.strip().lower() if isinstance(raw_unit,str) else ''
    if n is None: return None,None,'missing_or_nonnumeric',None
    if rule['kind']=='score':
        if u not in ('','1') or not n.is_integer() or not rule['minimum']<=n<=rule['maximum']:
            return None,None,'score_encoding_unverified',None
        return n,'1','recorded_score_preserved','named_scale_range_check'
    if rule['kind']!='unit': raise ValueError('Unknown chart rule')
    if not u: return None,None,'unit_missing',None
    if UNITS.get(u)!=rule['unit']: return None,None,'unit_mismatch',None
    return n,rule['unit'],'normalized','recorded_unit_chart_v1'

def canonicalize_chart_release(events,catalog):
    out=canonicalize_release(events,catalog)
    out['chart_value_review_status']=pd.Series('not_applicable',index=out.index,dtype='string')
    for (table,itemid),(name,source) in catalog.source_index.items():
        if table!='chartevents' or not source.get('chart_expansion_v1',False): continue
        idx=out.index[out.source_table.eq(table)&out.itemid.eq(itemid)]
        if not len(idx): continue
        numeric=out.loc[idx,'valuenum'].map(lambda v:number(v) is not None)
        ni=idx[numeric]; ti=idx[~numeric]
        out.loc[ti,'chart_value_review_status']='text_vocabulary_unreviewed'
        out.loc[ni,'chart_value_review_status']='numeric_encoding_unreviewed'
        rule=source.get('chart_release_rule')
        if rule and len(ni):
            vals=[normalize_chart(v,u,rule) for v,u in zip(out.loc[ni,'valuenum'],out.loc[ni,'valueuom'])]
            for j,col in enumerate(('normalized_numeric_value','canonical_unit','normalization_status','normalization_evidence')):
                out.loc[ni,col]=[v[j] for v in vals]
            valid=pd.Series([v[0] is not None for v in vals],index=ni)
            out.loc[ni[valid],'chart_value_review_status']='recorded_score_range_checked' if rule['kind']=='score' else 'recorded_unit_checked'
            out.loc[ni[~valid],'flag_value_review']=True
        # Do not use raw numeric encodings as quantitative candidates. Qualifiers are not exact results.
        qualified=out.loc[idx,'value'].astype('string').str.strip().str.match(r'^[<>≤≥]',na=False)
        qi=idx[qualified]
        if len(qi):
            for col in ('normalized_numeric_value','canonical_unit','normalization_evidence'): out.loc[qi,col]=pd.NA
            out.loc[qi,'normalization_status']='qualified_result_unreviewed'
            out.loc[qi,'chart_value_review_status']='qualified_result_unreviewed'
            out.loc[qi,'flag_value_review']=True
    out['numeric_candidate_available']=out.feature_id.notna()&out.mapping_status.eq('candidate')&out.normalized_numeric_value.notna()&~out.flag_value_review
    pd.testing.assert_frame_equal(out[events.columns],events)
    return out
