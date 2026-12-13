"""Candidate-only lab integration. No source deletion or predictor approval."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from .canonical_events import canonicalize_events

# Unit aliases for the explicit release rules only. No dimensional conversions.
UNIT_ALIASES = {u: u for u in ('mmHg','mEq/L','%','mmol/L','mg/dL','g/dL','IU/L','mg/L','ng/mL','pg/mL','K/uL','#/uL','ng/mL FEU','pg','fL','m/uL','s','#/hpf','#/lpf','mOsm/kg','uIU/mL','mL/min/1.73m2')}
UNIT_ALIASES.update({'mm Hg':'mmHg','g/dl':'g/dL','sec':'s'})
KEYS=['subject_id','hadm_id']


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def number(value):
    try:
        n=float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def release_normalize(table, itemid, rule, value, raw_unit, target):
    n=number(value)
    recorded=raw_unit.strip() if isinstance(raw_unit,str) else ''
    u=recorded.lower()
    if n is None:
        return None,None,'missing_or_nonnumeric',None
    if rule=='inr_dimensionless':
        require((table,itemid) in {('chartevents',227467),('labevents',51237)} and target=='1','Invalid INR rule')
        if u not in ('','ratio','1'):
            return None,None,'unit_mismatch',None
        if n<=0:
            return None,None,'value_review_required',None
        return n,'1','normalized','source_specific_dimensionless_ratio' if not u else 'recorded_dimensionless_unit'
    if rule=='ph_dimensionless':
        require(table=='labevents' and itemid in (50820,51491) and target=='1','Invalid pH rule')
        if u not in ('units','ph','1'):
            return None,None,'unit_missing' if not u else 'unit_mismatch',None
        return n,'1','normalized','recorded_dimensionless_unit'
    require(rule=='recorded_identity' and target in UNIT_ALIASES.values(),'Unknown release unit rule')
    if not u:
        return None,None,'unit_missing',None
    if UNIT_ALIASES.get(recorded)!=target:
        return None,None,'unit_mismatch',None
    return n,target,'normalized','recorded_unit_release_v1'


def canonicalize_release(events, catalog):
    out=canonicalize_events(events,catalog)
    # Keep the original canonicalizer unchanged; apply only explicitly declared release rules.
    numeric_mask=out.valuenum.map(lambda x: number(x) is not None)
    for (table,itemid), (_, source) in catalog.source_index.items():
        rule=source.get('lab_release_unit_rule')
        if not rule:
            continue
        m=catalog.lookup(table,itemid)
        mask=out.source_table.eq(table)&out.itemid.eq(itemid)&numeric_mask
        idx=out.index[mask]
        if len(idx):
            vals=[release_normalize(table,itemid,rule,v,u,m['canonical_unit']) for v,u in zip(out.loc[idx,'valuenum'],out.loc[idx,'valueuom'])]
            for j,col in enumerate(('normalized_numeric_value','canonical_unit','normalization_status','normalization_evidence')):
                out.loc[idx,col]=[x[j] for x in vals]
    # All rows retain original clinical fields; no comment becomes a result.
    is_lab=out.source_table.eq('labevents')
    comments=out.get('comments',pd.Series(pd.NA,index=out.index,dtype='string')).astype('string').str.strip()
    text=out['value'].astype('string').str.strip()
    numeric=out.valuenum.map(lambda x:number(x) is not None)
    has_text=text.notna()&text.ne('').fillna(False)
    has_comment=comments.notna()&comments.ne('').fillna(False)
    # A bounded result is NOT an exact value. Only classify shape, never parse comments.
    qualified=text.str.match(r'^[<>≤≥]',na=False) | (is_lab & comments.str.fullmatch(r'[<>≤≥]=?\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',na=False))
    # Keep chart non-lab behavior unchanged; qualification guard applies to lab-source candidates only.
    lab_related=is_lab | out.source_table.eq('chartevents')&out.itemid.isin([i for (s,i),(_,m) in catalog.source_index.items() if s=='chartevents' and m.get('lab_release_unit_rule')])
    qualified &= lab_related
    out['result_status']=pd.Series('not_applicable',index=out.index,dtype='string')
    out.loc[lab_related,'result_status']='missing_result'
    out.loc[lab_related&has_comment&~numeric&~has_text,'result_status']='comment_only_unreviewed'
    out.loc[lab_related&has_text&~numeric,'result_status']='text_preserved_unreviewed'
    out.loc[lab_related&numeric,'result_status']='numeric_recorded'
    out.loc[qualified,'result_status']='qualified_result_unreviewed'
    out.loc[qualified,'normalized_numeric_value']=pd.NA
    out.loc[qualified,'canonical_unit']=pd.NA
    out.loc[qualified,'normalization_evidence']=pd.NA
    out.loc[qualified&out.feature_id.notna(),'normalization_status']='qualified_result_unreviewed'
    out.loc[qualified,'flag_value_review']=True
    out.loc[lab_related&has_comment&~numeric&~has_text&out.feature_id.notna()&~qualified,'normalization_status']='comment_only_unreviewed'
    out['comment_review_status']=pd.Series('not_applicable',index=out.index,dtype='string')
    out.loc[is_lab,'comment_review_status']='no_nonblank_comment'
    out.loc[is_lab&has_comment,'comment_review_status']='unreviewed_private_comment'
    lookup={key:catalog.lookup(*key) for key in catalog.source_index}
    out['specimen_type_status']=pd.Series([lookup.get((s,int(i)),{}).get('specimen_type_status','not_resolved_or_not_applicable') for s,i in zip(out.source_table,out.itemid)],index=out.index,dtype='string')
    out['semantic_class']=pd.Series([lookup.get((s,int(i)),{}).get('semantic_class','existing_candidate' if (s,int(i)) in lookup else 'unmapped') for s,i in zip(out.source_table,out.itemid)],index=out.index,dtype='string')
    # This is a processing diagnostic, not predictor approval.
    out['numeric_candidate_available']=out.feature_id.notna()&out.mapping_status.eq('candidate')&out.normalized_numeric_value.notna()&~out.flag_value_review
    require(not out.predictor_approved_strict.any(),'Predictor approval not permitted')
    pd.testing.assert_frame_equal(out[events.columns],events)
    return out


def reconcile_strict(chart,lab,pairs,atol=1e-9):
    """Reciprocal unique exact matches among STRICT evidence only.

    Representative = earliest available record, ties favor lab. Never attach
    later-source metadata to the earlier record. Source records remain intact.
    """
    require(atol==1e-9,'Unexpected value tolerance')
    for frame,source in ((chart,'chartevents'),(lab,'labevents')):
        require(frame.eligible_strict.all() and frame.source_table.eq(source).all(),'Strict source required')
        require(frame.source_record_id.is_unique,'Nonunique source record ID')
    reports=[]; links=[]; statuses={}; suppressed=set(); used=set()
    cols=KEYS+['event_time','available_time','source_record_id','itemid','normalized_numeric_value','canonical_unit']
    for pair in pairs:
        ci=pair['chart_itemid']; lis=pair['lab_itemids']; unit=pair['canonical_unit']; name=pair['analyte']
        c0=chart.loc[chart.itemid.eq(ci)]; l0=lab.loc[lab.itemid.isin(lis)]
        for x in (c0,l0):
            for rid in x.source_record_id:
                require(rid not in used,'Overlapping pair policy'); used.add(rid); statuses[rid]='not_comparable'
        def eligible(f):
            return f.loc[f.numeric_candidate_available & f.canonical_unit.eq(unit).fillna(False),cols]
        c=eligible(c0); l=eligible(l0)
        for rid in [*c.source_record_id,*l.source_record_id]: statuses[rid]='no_reciprocal_exact_match'
        j=c.merge(l,on=KEYS+['event_time'],suffixes=('_c','_l'))
        j=j.loc[np.isclose(j.normalized_numeric_value_c.to_numpy(dtype=float),j.normalized_numeric_value_l.to_numpy(dtype=float),rtol=0,atol=atol)].copy()
        nc=j.source_record_id_c.value_counts(); nl=j.source_record_id_l.value_counts()
        unique=j.source_record_id_c.map(nc).eq(1)&j.source_record_id_l.map(nl).eq(1)
        for rid in [*j.loc[~unique,'source_record_id_c'],*j.loc[~unique,'source_record_id_l']]: statuses[rid]='ambiguous_exact_match'
        q=j.loc[unique]
        cfirst=lfirst=same=0
        for r in q.itertuples(index=False):
            require(pd.notna(r.available_time_c) and pd.notna(r.available_time_l),'Missing availability in strict pair')
            if r.available_time_c<r.available_time_l:
                keep,drop=r.source_record_id_c,r.source_record_id_l; cfirst+=1
            else:
                keep,drop=r.source_record_id_l,r.source_record_id_c
                if r.available_time_l<r.available_time_c: lfirst+=1
                else: same+=1
            require(keep not in suppressed and drop not in suppressed,'Pair overlap')
            suppressed.add(drop); statuses[keep]='matched_representative'; statuses[drop]='suppressed_duplicate_candidate'
            links.append({'analyte':name,'chart_record_id':r.source_record_id_c,'lab_record_id':r.source_record_id_l,'chart_itemid':int(r.itemid_c),'lab_itemid':int(r.itemid_l),'kept_record_id':keep,'suppressed_record_id':drop,'chart_available_time':r.available_time_c,'lab_available_time':r.available_time_l,'event_time':r.event_time})
        reports.append({'analyte':name,'chart_events':len(c0),'lab_events':len(l0),'chart_comparable':len(c),'lab_comparable':len(l),'equal_edges':len(j),'chart_with_equal_match':j.source_record_id_c.nunique(),'reciprocal_unique_pairs':len(q),'ambiguous_edges':len(j)-len(q),'chart_first':cfirst,'lab_first':lfirst,'same_availability':same})
    # Nullable integer source IDs avoid float coercion when stacking heterogeneous sources.
    copies=[]
    for frame in (chart,lab):
        f=frame.copy()
        for name in ('subject_id','hadm_id','itemid','stay_id','caregiver_id','warning','labevent_id','specimen_id'):
            if name in f: f[name]=f[name].astype('Int64')
        copies.append(f)
    stacked=pd.concat(copies,ignore_index=True,sort=False)
    require(stacked.source_record_id.is_unique,'Source IDs overlap')
    stacked['reconciliation_status']=stacked.source_record_id.map(statuses).fillna('not_in_pair_policy').astype('string')
    index=stacked[['source_record_id','source_table','itemid','reconciliation_status']].copy()
    kept=stacked.loc[~stacked.source_record_id.isin(suppressed)].copy().reset_index(drop=True)
    linkcols=['analyte','chart_record_id','lab_record_id','chart_itemid','lab_itemid','kept_record_id','suppressed_record_id','chart_available_time','lab_available_time','event_time']
    links=pd.DataFrame(links,columns=linkcols)
    require(len(links)==len(suppressed)==len(stacked)-len(kept),'Reconciliation count mismatch')
    require(kept.source_record_id.is_unique and kept.eligible_strict.all(),'Invalid reconciled strict view')
    require(set(links.kept_record_id)<=set(kept.source_record_id),'Missing representative')
    require(not set(links.suppressed_record_id)&set(kept.source_record_id),'Suppressed record leaked')
    require(not kept.predictor_approved_strict.any(),'Unexpected approved predictor')
    return kept,links,index,pd.DataFrame(reports)
