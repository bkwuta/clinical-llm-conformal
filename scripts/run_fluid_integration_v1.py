"""PRE-E.2: verify acquisition, classify, aggregate and publish one versioned release."""
from pathlib import Path
import argparse, hashlib, json, tempfile
import pandas as pd
import yaml
from clinical_llm_conformal.event_eligibility import classify_events, SourcePolicy
from clinical_llm_conformal.interval_eligibility import classify_completed
from clinical_llm_conformal.fluid_rrt import KEYS, require, classify_fluid, aggregate, volume


def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def read_manifest_file(folder, filename, manifest, hash_key='output_sha256'):
    p=folder/filename
    require(digest(p)==manifest[hash_key],f'Checksum mismatch: {p}')
    return pd.read_parquet(p)


def self_test(cfg):
    t=pd.Timestamp('2100-01-01'); end=t+pd.Timedelta(hours=24)
    c=pd.DataFrame([dict(subject_id=1,hadm_id=1,observation_start=t,prediction_time=end,landmark_eligible=True)])
    def row(k,s,e,a,status='FinishedRunning',amount=100,unit='mL'):
        return dict(subject_id=1,hadm_id=1,stay_id=1,itemid=225158,orderid=k,starttime=t+pd.Timedelta(hours=s),endtime=t+pd.Timedelta(hours=e),storetime=t+pd.Timedelta(hours=a),statusdescription=status,amount=amount,amountuom=unit,ordercategoryname='02-Fluids (Crystalloids)')
    raw=pd.DataFrame([row(1,1,2,3),row(2,23,25,26),row(3,1,2,24),row(4,2,1,3),row(5,1,2,1),row(6,1,2,3,'Rewritten'),row(7,1,2,3,unit='mg'),row(8,1,2,3),row(8,1,2,3),row(9,1,2,3,amount=-2),row(10,1,24,24)])
    a=classify_completed(raw,c,'inputevents')
    require(a.eligible_strict.tolist()==[True,False,False,False,False,True,True,True,True,True,False],'Interval synthetic test')
    a=classify_fluid(a,'inputevents',cfg)
    require(a.volume_ml.notna().sum()==1 and a.volume_ml.sum()==100,'Volume/status/component synthetic test')
    o=pd.DataFrame([dict(subject_id=1,hadm_id=1,stay_id=1,itemid=k,charttime=t+pd.Timedelta(hours=2),storetime=t+pd.Timedelta(hours=3),value=v,valueuom='mL',label='synthetic') for k,v in [(226559,100),(227488,20),(227489,30)]])
    o=classify_events(o,c,policy=SourcePolicy('outputevents','charttime','storetime','documentation_timestamp'))
    o=classify_fluid(o,'outputevents',cfg)
    p=a.iloc[:0].assign(value=pd.Series(dtype=float)); z=o.iloc[:0].assign(valuenum=pd.Series(dtype=float))
    r=aggregate(c,a,o,p,z,cfg).set_index('window')
    require(r.loc['full','recorded_urine_ml']==110 and r.loc['full','recorded_partial_net_ml']==-10,'Irrigation test')
    require(pd.isna(r.loc['6h','recorded_partial_net_ml']),'Missing not zero test')
    print('Synthetic interval/fluid/irrigation checks: PASS')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cohort-name',default='clinicrealm_200'); ap.add_argument('--cutoff-hours',type=float,default=24)
    ap.add_argument('--data-root',type=Path,default=Path('/data/mimiciv'))
    args=ap.parse_args(); project=Path(__file__).resolve().parents[1]
    cfgpath=project/'configs/fluid_rrt_v1.yaml'; cfg=yaml.safe_load(cfgpath.read_text()); require(cfg['schema_version']==1,'Config version')
    self_test(cfg)
    root=args.data_root; raw=root/'raw_cohorts'/args.cohort_name
    derived=root/'derived/temporal_clinical'/f'{args.cohort_name}_{args.cutoff_hours:g}h'
    target=derived/'fluid_rrt_v1'; require(not target.exists(),f'Output already exists: {target}')
    original=root/'cohorts'/f'{args.cohort_name}.parquet'; cohortpath=derived/'cohort.parquet'
    cohort=pd.read_parquet(cohortpath); orig=pd.read_parquet(original)
    require(not cohort[KEYS].duplicated().any() and not cohort[KEYS].isna().any().any(),'Cohort keys')
    keys=set(cohort[KEYS].itertuples(index=False,name=None)); require(keys==set(orig[KEYS].itertuples(index=False,name=None)),'Cohort mismatch')
    require(cohort.loc[cohort.landmark_eligible,'prediction_time'].sub(cohort.loc[cohort.landmark_eligible,'icu_intime']).eq(pd.Timedelta(hours=args.cutoff_hours)).all(),'Landmark mismatch')
    dictionarypath=root/'reference/v3.1/dictionaries/d_items.parquet'; dictionary=pd.read_parquet(dictionarypath)
    require(not dictionary.itemid.duplicated().any(),'Dictionary duplicates')
    hashes={str(p):digest(p) for p in [original,cohortpath,dictionarypath,cfgpath,Path(__file__),project/'src/clinical_llm_conformal/interval_eligibility.py',project/'src/clinical_llm_conformal/fluid_rrt.py',project/'src/clinical_llm_conformal/event_eligibility.py']}
    data={}; stats={}; inventories=[]
    for source in ('inputevents','outputevents','procedureevents'):
        folder=raw/source; mp=folder/'manifest.json'; m=json.loads(mp.read_text()); fp=folder/f'{source}.parquet'
        require(m['cohort_sha256']==hashes[str(original)] and m['mimic_version']=='3.1' and m['source_table'].endswith('.'+source) and not m['observation_cutoff_applied'],'Manifest mismatch')
        d=read_manifest_file(folder,fp.name,m); require(len(d)==m['rows'] and d.itemid.nunique()==m['unique_itemids'],'Raw counts')
        require(set(d[KEYS].itertuples(index=False,name=None))<=keys,'Unexpected admission')
        d=d.reset_index(drop=True); d['fluid_source_record_id']=[f'{source}:{j}' for j in range(len(d))]
        d=d.merge(dictionary[['itemid','label','linksto','category']],on='itemid',how='left',validate='many_to_one',sort=False)
        require(d.linksto.eq(source).all(),'Dictionary link mismatch')
        if source=='outputevents':
            d=classify_events(d,cohort,policy=SourcePolicy(source,'charttime','storetime','documentation_timestamp'))
            expected=d.landmark_eligible.eq(True)&d.event_time.ge(d.observation_start)&d.event_time.lt(d.prediction_time)&d.available_time.ge(d.event_time)&d.available_time.lt(d.prediction_time)
            require(d.eligible_strict.eq(expected.fillna(False)).all(),'Output eligibility mismatch')
        else: d=classify_completed(d,cohort,source)
        require(len(d)==m['rows'] and d.fluid_source_record_id.is_unique,'Record preservation')
        if source!='procedureevents': d=classify_fluid(d,source,cfg)
        else:
            d['rrt_modality_candidate']=d.itemid.map(cfg['rrt_procedures']); d['predictor_approved_strict']=False
        data[source]=d; hashes[str(mp)]=digest(mp); hashes[str(fp)]=digest(fp)
        st=d.loc[d.eligible_strict]; stats[source]={'raw_rows':len(d),'strict_rows':len(st),'strict_admissions':len(st[KEYS].drop_duplicates()),'temporal_status_counts':d.temporal_status.value_counts().to_dict()}
        if 'fluid_status' in d: stats[source]['strict_fluid_status_counts']=st.fluid_status.value_counts().to_dict()
        cols=['itemid','label','category']+(['fluid_group','fluid_status'] if 'fluid_status' in d else [])
        inv=st.groupby(cols,dropna=False).size().rename('events').reset_index(); inv.insert(0,'source_table',source); inventories.append(inv)
    lab=derived/'canonical_measurements/lab_integration_v1'; lm=lab/'summary.json'; manifest=json.loads(lm.read_text())
    require(manifest['input_sha256'][str(cohortpath)]==hashes[str(cohortpath)],'Lab cohort mismatch')
    require(manifest['approved_predictors']==0,'Unexpected prior approval')
    cp=lab/'chartevents_strict.parquet'; rp=lab/'strict_reconciled.parquet'
    for p in (cp,rp): require(digest(p)==manifest['output_sha256'][p.name],f'Lab integration checksum: {p}'); hashes[str(p)]=digest(p)
    hashes[str(lm)]=digest(lm)
    chart=pd.read_parquet(cp); require(chart.eligible_strict.all() and len(chart)==manifest['source_strict']['chartevents']['events'],'Chart strict mismatch')
    chart=chart.loc[chart.itemid.isin(cfg['rrt_chart_ids'])].copy()
    features=aggregate(cohort,data['inputevents'],data['outputevents'],data['procedureevents'],chart,cfg)
    n=int(cohort.landmark_eligible.sum()); require(len(features)==n*(len(cfg['windows_hours'])+1) and not features.duplicated(KEYS+['window']).any(),'Feature coverage')
    require(not features.predictor_approved_strict.any(),'Unexpected approval')
    coverage={}
    for window,g in features.groupby('window'):
        coverage[window]={k:int(g[k].notna().sum()) for k in ['recorded_selected_intake_ml','recorded_selected_output_ml','recorded_partial_net_ml','recorded_urine_ml']}
        coverage[window].update(rrt_procedure_admissions=int(g.rrt_completed_procedure_rows.gt(0).sum()),rrt_chart_admissions=int(g.rrt_chart_evidence_rows.gt(0).sum()),unresolved_irrigation=int(g.unresolved_irrigation.sum()))
    summary={'release':'fluid_rrt_v1','eligible_admissions':n,'sources':stats,'feature_rows':len(features),'coverage_by_window':coverage,'approved_predictors':0,'prior_measurement_release':str(rp),'input_sha256':hashes,'limitations':['Selected documented volumes only; not complete fluid balance.','No ongoing or boundary-crossing interval prorating; status allowlist and strict end/store ordering.','Ambiguous same-order components excluded; unresolved component relations may remain.','Only selected output labels and reference urine IDs included; irrigation requires matching timestamp.','No weight-adjusted urine rate: collection duration not validated.','RRT procedure counts and chart evidence separate; completed interval union and separate latest removal observations; no summed removal.','All results candidates; no outcome labels; raw and lab outputs unchanged.']}
    with tempfile.TemporaryDirectory(prefix='.fluid_rrt_',dir=derived) as tmp:
        stage=Path(tmp)/'release'; stage.mkdir()
        for source,d in data.items(): d.to_parquet(stage/f'{source}_classified.parquet',index=False); d.loc[d.eligible_strict].to_parquet(stage/f'{source}_strict.parquet',index=False)
        features.to_parquet(stage/'admission_fluid_features.parquet',index=False)
        pd.concat(inventories,ignore_index=True).to_csv(stage/'item_inventory.csv',index=False)
        summary['output_sha256']={p.name:digest(p) for p in sorted(stage.iterdir())}
        for p in stage.glob('*.parquet'):
            import pyarrow.parquet as pq
            expected=len(features) if p.name.startswith('admission_') else (len(data[p.name.split('_')[0]]) if '_classified' in p.name else int(data[p.name.split('_')[0]].eligible_strict.sum()))
            require(pq.ParquetFile(p).metadata.num_rows==expected,'Saved row count mismatch')
        (stage/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        require(not target.exists(),'Output exists'); stage.rename(target)
    print(json.dumps(summary,indent=2)); print('Saved:',target); print('PRE-E.2 fluid/RRT integration: PASS')

if __name__=='__main__': main()
