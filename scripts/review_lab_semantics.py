"""PRE-5.6c: aggregate diagnostics; no clinical values or identifiers exported."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from review_lab_source_overlap import PAIRS, KEYS, unit


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare(frame, ids, expected):
    f = frame.loc[frame.itemid.isin(ids)].copy()
    # Restrict to the event window, not availability: late results are diagnostic only.
    f = f.loc[f.landmark_eligible & f.event_time.ge(f.observation_start)
              & f.event_time.lt(f.prediction_time)]
    f = f.loc[np.isfinite(f.valuenum.astype(float))]
    u = unit(f.valueuom)
    # INR only: missing units accepted for this diagnostic, not normalization.
    ok = (u.isna() | u.eq('').fillna(False)) if expected is None else u.eq(expected.lower()).fillna(False)
    return f.loc[ok]


def compare(c, l, ci, lis, expected, name):
    a, b = prepare(c, [ci], expected), prepare(l, lis, expected)
    cols = KEYS + ['event_time','row','itemid','valuenum','eligible_strict','temporal_status','available_time']
    j = a[cols].merge(b[cols], on=KEYS+['event_time'], suffixes=('_c','_l'))
    j = j.loc[np.isclose(j.valuenum_c.astype(float), j.valuenum_l.astype(float), atol=1e-9, rtol=0)]
    # Count reciprocal uniqueness across ALL in-window candidates, including late records.
    nc, nl = j.groupby('row_c').size(), j.groupby('row_l').size()
    j = j.assign(unique=j.row_c.map(nc).eq(1)&j.row_l.map(nl).eq(1))
    out=[]
    for state, mask in [('both_strict',j.eligible_strict_c & j.eligible_strict_l),
                        ('chart_only_strict',j.eligible_strict_c & ~j.eligible_strict_l),
                        ('lab_only_strict',~j.eligible_strict_c & j.eligible_strict_l)]:
        m=j.loc[mask]; q=m.loc[m.unique]
        out.append(dict(analyte=name,chart_itemid=ci,lab_itemids=';'.join(map(str,lis)),state=state,
                        chart_strict_comparable=int(a.eligible_strict.sum()),lab_strict_comparable=int(b.eligible_strict.sum()),
                        equal_pairs=len(m),chart_matched=m.row_c.nunique(),lab_matched=m.row_l.nunique(),
                        reciprocal_unique_pairs=len(q),ambiguous_pairs=len(m)-len(q),
                        unique_chart_first=int(q.available_time_c.lt(q.available_time_l).sum()),
                        unique_lab_first=int(q.available_time_l.lt(q.available_time_c).sum()),
                        unique_same_availability=int(q.available_time_c.eq(q.available_time_l).sum()),
                        unique_missing_availability=int((q.available_time_c.isna()|q.available_time_l.isna()).sum())))
    return out


def comment_shapes(s):
    # Full-string patterns only; never export text or parse a clinical result.
    t=s.astype('string').str.strip()
    result=pd.Series('other_unreviewed',index=s.index,dtype='string')
    result.loc[t.isna()|t.eq('').fillna(False)]='blank_or_missing'
    result.loc[t.str.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)',na=False)]='numeric_shaped'
    result.loc[t.str.fullmatch(r'[<>]=?\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)',na=False)]='inequality_shaped'
    result.loc[t.str.fullmatch(r'(?i)(?:negative|positive|trace|normal|abnormal|none|rare|few|moderate|many|present|absent)',na=False)]='categorical_shaped'
    result.loc[t.str.fullmatch(r'(?i)(?:cancelled|canceled|not done|unable to report|clotted|hemolyzed|haemolysed|insufficient specimen)',na=False)]='status_shaped'
    result.loc[t.str.fullmatch(r'[_\s]+',na=False)]='placeholder_shaped'
    return result


def specimen_report(l):
    # Only strictly eligible specimen metadata; never use later results to label a specimen.
    strict=l.loc[l.eligible_strict].copy()
    keys=KEYS+['specimen_id']
    metadata=strict.loc[strict.itemid.eq(52033),keys+['value']].copy()
    v=metadata.value.astype('string').str.strip().str.lower()
    aliases={'art':'arterial','arterial':'arterial','ven':'venous','venous':'venous','mixed venous':'mixed_venous','capillary':'capillary'}
    metadata['kind']=v.map(aliases).fillna('unrecognized_or_missing')
    def resolve(x):
        kinds=set(x)
        return next(iter(kinds)) if len(kinds)==1 else 'conflicting_metadata'
    kinds=metadata.groupby(keys).kind.agg(resolve).rename('specimen_type_status').reset_index()
    # Additionally require metadata recorded no later than prediction (strict guarantees this).
    bg=strict.loc[strict.itemid.isin([50811,50818,50820,50821]),keys+['itemid']].merge(kinds,on=keys,how='left',validate='many_to_one')
    bg['specimen_type_status']=bg.specimen_type_status.fillna('no_strict_metadata')
    return bg.groupby(['itemid','specimen_type_status']).size().rename('events').reset_index()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mimic-root',type=Path,default=Path('/data/mimiciv'))
    p.add_argument('--cohort-name',default='clinicrealm_200'); p.add_argument('--cutoff-hours',type=float,default=24)
    p.add_argument('--overwrite',action='store_true'); a=p.parse_args()
    root=a.mimic_root/'derived/temporal_clinical'/f'{a.cohort_name}_{a.cutoff_hours:g}h'
    paths={s:root/f'{s}_expanded'/f'classified_{s}.parquet' for s in ('chartevents','labevents')}
    dest=root/'clinical_coverage/lab_semantics'; names=['exact_overlap_by_eligibility.csv','comment_shapes.csv','blood_gas_specimen_coverage.csv','summary.json']
    if not a.overwrite and any((dest/n).exists() for n in names): raise FileExistsError('Output exists; use --overwrite explicitly')
    cols=KEYS+['itemid','event_time','available_time','valuenum','valueuom','eligible_strict','source_table','temporal_status','landmark_eligible','observation_start','prediction_time']
    frames={}
    for s,path in paths.items():
        f=pd.read_parquet(path,columns=cols+(['specimen_id','value','comments'] if s=='labevents' else []))
        assert f.source_table.eq(s).all() and not f[KEYS].isna().any().any()
        f['row']=np.arange(len(f)); frames[s]=f
    c,l=frames['chartevents'],frames['labevents']
    rows=[]
    for ci,li,name,u in PAIRS:
        rows.extend(compare(c,l,ci,[li],u,name))
    rows.extend(compare(c,l,220228,[50811],'g/dL','hemoglobin_blood_gas'))
    rows.extend(compare(c,l,220228,[51222,50811],'g/dL','hemoglobin_combined_candidates'))
    overlap=pd.DataFrame(rows)
    missing=l.loc[l.eligible_strict & l.valuenum.isna() & l.value.isna(),['itemid','comments']].copy()
    missing['comment_shape']=comment_shapes(missing.comments)
    comments=missing.groupby(['itemid','comment_shape']).size().rename('events').reset_index()
    assert comments.events.sum()==len(missing)
    specimens=specimen_report(l)
    summary={'input_sha256':{s:digest(p) for s,p in paths.items()},'strict_chart_events':int(c.eligible_strict.sum()),'strict_lab_events':int(l.eligible_strict.sum()),'missing_both':len(missing),'comment_shape_counts':comments.groupby('comment_shape').events.sum().to_dict(),'match_tolerance_seconds':0,'value_atol':1e-9,'inr_missing_unit_diagnostic_only':True,'deduplication_applied':False,'comment_results_approved':False,'specimen_labels_provisional':True}
    dest.mkdir(parents=True,exist_ok=True)
    for name,frame in zip(names[:3],[overlap,comments,specimens]):
        tmp=dest/(name+'.partial'); frame.to_csv(tmp,index=False); tmp.replace(dest/name)
    tmp=dest/'summary.json.partial'; tmp.write_text(json.dumps(summary,indent=2)+'\n'); tmp.replace(dest/'summary.json')
    print(overlap[['analyte','state','chart_matched','reciprocal_unique_pairs','ambiguous_pairs']].to_string(index=False))
    print('\nComment shapes:',summary['comment_shape_counts']); print('\n',specimens.to_string(index=False)); print('Saved:',dest); print('PRE-5.6c diagnostics: PASS')

if __name__=='__main__': main()
