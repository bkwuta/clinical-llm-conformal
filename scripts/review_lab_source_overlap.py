"""PRE-5.6a: diagnostic overlap only; never deduplicate or approve predictors."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

# Candidate correspondences, not validated specimen equivalences.
PAIRS = [
 (227442,50971,'potassium','mEq/L'),(220602,50902,'chloride','mEq/L'),
 (220645,50983,'sodium','mEq/L'),(225624,51006,'bun','mg/dL'),
 (220615,50912,'creatinine','mg/dL'),(227443,50882,'bicarbonate','mEq/L'),
 (227073,50868,'anion_gap','mEq/L'),(220228,51222,'hemoglobin','g/dL'),
 (227457,51265,'platelets','K/uL'),(220546,51301,'wbc','K/uL'),
 (220635,50960,'magnesium','mg/dL'),(225677,50970,'phosphate','mg/dL'),
 (227465,51274,'pt','sec'),(227466,51275,'ptt','sec'),
 (227467,51237,'inr',None),
]
KEYS=['subject_id','hadm_id']
COLS=KEYS+['itemid','event_time','available_time','valuenum','valueuom','eligible_strict','source_table']

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def unit(s):
    return s.astype('string').str.strip().str.lower()

def compare(chart, lab, expected, minutes):
    # Missing/unknown units are not evidence of equivalence (including INR).
    a=chart.loc[np.isfinite(chart.valuenum.astype(float))].copy()
    b=lab.loc[np.isfinite(lab.valuenum.astype(float))].copy()
    if expected is None:
        a=a.iloc[:0]; b=b.iloc[:0]
    else:
        a=a.loc[unit(a.valueuom).eq(expected.lower()).fillna(False)]
        b=b.loc[unit(b.valueuom).eq(expected.lower()).fillna(False)]
    joined=a.merge(b,on=KEYS,suffixes=('_c','_l'))
    dt=(joined.event_time_c-joined.event_time_l).abs().dt.total_seconds()
    near=joined.loc[dt.le(minutes*60)].copy()
    equal=np.isclose(near.valuenum_c.astype(float),near.valuenum_l.astype(float),rtol=0,atol=1e-9)
    matches=near.loc[equal].copy()
    conflicts=near.loc[~equal]
    nc=matches.groupby('row_c').size(); nl=matches.groupby('row_l').size()
    unique=matches.loc[matches.row_c.map(nc).eq(1)&matches.row_l.map(nl).eq(1)]
    return dict(chart_events=len(chart),lab_events=len(lab),chart_comparable=len(a),lab_comparable=len(b),
                chart_with_near_candidate=near.row_c.nunique(),equal_pairs=len(matches),
                chart_with_equal_match=matches.row_c.nunique(),lab_with_equal_match=matches.row_l.nunique(),
                chart_with_multiple_equal_matches=int(nc.gt(1).sum()),lab_with_multiple_equal_matches=int(nl.gt(1).sum()),
                reciprocal_unique_equal_pairs=len(unique),chart_with_different_near_value=conflicts.row_c.nunique(),
                chart_with_near_but_no_equal=len(set(near.row_c)-set(matches.row_c)),
                unique_lab_available_first=int((unique.available_time_l<unique.available_time_c).sum()),
                unique_chart_available_first=int((unique.available_time_c<unique.available_time_l).sum()),
                unique_same_availability=int((unique.available_time_c==unique.available_time_l).sum()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mimic-root',type=Path,default=Path('/data/mimiciv'))
    p.add_argument('--cohort-name',default='clinicrealm_200'); p.add_argument('--cutoff-hours',type=float,default=24)
    p.add_argument('--overwrite',action='store_true'); args=p.parse_args()
    root=args.mimic_root/'derived/temporal_clinical'/f'{args.cohort_name}_{args.cutoff_hours:g}h'
    paths={s:root/f'{s}_expanded'/f'strict_{s}.parquet' for s in ['chartevents','labevents']}
    dest=root/'clinical_coverage'/'lab_source_overlap'; dest.mkdir(parents=True,exist_ok=True)
    outputs=[dest/'overlap.csv',dest/'summary.json']
    if not args.overwrite and any(x.exists() for x in outputs): raise FileExistsError('Output exists; use --overwrite explicitly')
    frames={}
    for s,path in paths.items():
        f=pd.read_parquet(path,columns=COLS).reset_index(drop=True)
        assert f.eligible_strict.all() and f.source_table.eq(s).all()
        assert f[['event_time','available_time',*KEYS]].notna().all().all()
        f['row']=np.arange(len(f)); frames[s]=f
    records=[]
    for ci,li,name,expected in PAIRS:
        a=frames['chartevents'].loc[frames['chartevents'].itemid.eq(ci)]
        b=frames['labevents'].loc[frames['labevents'].itemid.eq(li)]
        for t in [0,5,15,30,60]:
            records.append(dict(analyte=name,chart_itemid=ci,lab_itemid=li,expected_unit=expected,window_minutes=t,**compare(a,b,expected,t)))
    report=pd.DataFrame(records)
    assert (report.chart_with_equal_match<=report.chart_comparable).all()
    assert (report.reciprocal_unique_equal_pairs<=report.chart_with_equal_match).all()
    summary={'source_sha256':{s:digest(p) for s,p in paths.items()},'candidate_pairs':len(PAIRS),'windows_minutes':[0,5,15,30,60], 'value_atol':1e-9,'value_rtol':0,'deduplication_applied':False,'missing_unit_pairs_excluded':['inr'],'specimen_equivalence_verified':False,'strict_only':True}
    report.to_csv(outputs[0],index=False); outputs[1].write_text(json.dumps(summary,indent=2)+'\n')
    print(report.loc[report.window_minutes.isin([0,30]),['analyte','window_minutes','chart_events','lab_events','chart_with_equal_match','reciprocal_unique_equal_pairs','chart_with_near_but_no_equal']].to_string(index=False))
    print('Saved:',dest); print('PRE-5.6a diagnostic laboratory overlap: PASS')

if __name__=='__main__': main()
