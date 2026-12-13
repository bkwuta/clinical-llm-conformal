"""PRE-H: expanded chart catalog, strict/proxy normalization, strict reconciliation."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import pandas as pd
import yaml
from clinical_llm_conformal.clinical_catalog import load_clinical_catalog
from clinical_llm_conformal.chart_expansion import canonicalize_chart_release, normalize_chart
from clinical_llm_conformal.lab_integration import (KEYS, require, canonicalize_release,
    reconcile_strict, release_normalize)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def config(project):
    cfg=project/'configs'; src=project/'src/clinical_llm_conformal'
    policy_path=cfg/'lab_reconciliation_v1.yaml'
    policy=yaml.safe_load(policy_path.read_text())
    require(policy['schema_version']==1 and policy['value_atol']==1e-9,'Unknown reconciliation policy')
    paths=[cfg/'clinical_features.yaml',cfg/'clinical_groups.yaml',src/'clinical_catalog.py',src/'canonical_events.py',src/'unit_conversion.py']
    for p in paths:
        require(digest(p)==policy['baseline_sha256'][p.name],f'Baseline file differs from reviewed version: {p}')
    base=load_clinical_catalog(cfg/'clinical_features_lab_v1.yaml',cfg/'clinical_groups_lab_v1.yaml')
    paths += [cfg/'clinical_features_lab_v1.yaml',cfg/'clinical_groups_lab_v1.yaml']
    f,g=cfg/'clinical_features_chart_v1.yaml',cfg/'clinical_groups_chart_v1.yaml'
    cat=load_clinical_catalog(f,g)
    for key,(name,_) in base.source_index.items():
        require(key in cat.source_index and cat.source_index[key][0]==name,'Original mapping changed')
    require(all(cat.groups[k]==v for k,v in base.groups.items()),'Original groups changed')
    require(all(cat.features[k]==v for k,v in base.features.items()),'PRE-5 feature changed')
    require(all(v['mapping_status']!='approved' for v in cat.features.values()),'Catalog approval prohibited')
    seen=set()
    for p in policy['pairs']:
        keys=[('chartevents',p['chart_itemid'])]+[('labevents',i) for i in p['lab_itemids']]
        for key in keys:
            require(key not in seen,'Repeated pair key'); seen.add(key)
            m=cat.lookup(*key)
            require(m.get('canonical_unit')==p['canonical_unit'] and m.get('lab_release_unit_rule') and m['mapping_status']=='candidate','Pair policy/catalog mismatch')
    return base,cat,policy,paths+[f,g,policy_path,src/'lab_integration.py',src/'chart_expansion.py',Path(__file__)]


def self_test(cat):
    # Uses fabricated data only. Includes duplicate ambiguity, chart-first, lab-first,
    # unmatched, unit mismatch, bounded result, comment-only, INR and Hb method split.
    require(release_normalize('labevents',51237,'inr_dimensionless',1.2,None,'1')[:3]==(1.2,'1','normalized'),'INR convention failed')
    require(release_normalize('labevents',51237,'inr_dimensionless',1.2,'mg/dL','1')[2]=='unit_mismatch','INR incompatible unit accepted')
    require(release_normalize('labevents',50912,'recorded_identity',1.2,None,'mg/dL')[2]=='unit_missing','Missing unit inferred')
    require(release_normalize('labevents',50818,'recorded_identity',40,'mm Hg','mmHg')[:3]==(40.0,'mmHg','normalized'),'Unit alias failed')
    require(release_normalize('labevents',51249,'recorded_identity',34,'%','g/dL')[2]=='unit_mismatch','MCHC percent incorrectly converted')
    require(cat.lookup('chartevents',220228)['feature_id']!=cat.lookup('labevents',51222)['feature_id'],'Hemoglobin methods collapsed')
    require(cat.lookup('labevents',50811)['feature_id']!=cat.lookup('labevents',51222)['feature_id'],'Blood gas and CBC collapsed')
    now=pd.Timestamp('2100-01-01 08:00'); end=now+pd.Timedelta(hours=24)
    def row(s,i,ordinal,subject,num,unit,mins,text=None,comment=None):
        d=dict(source_table=s,itemid=i,subject_id=subject,hadm_id=subject,source_record_id=f'{s}:{ordinal}',event_time=now,available_time=now+pd.Timedelta(minutes=mins),eligible_strict=True,eligible_with_proxy=True,valuenum=num,valueuom=unit,value=text,observation_start=now,prediction_time=end,landmark_eligible=True)
        if s=='labevents': d.update(labevent_id=ordinal,specimen_id=subject,comments=comment)
        return d
    c=pd.DataFrame([row('chartevents',220615,1,1,1.2,'mg/dL',10),row('chartevents',220615,2,2,1.2,'mg/dL',20),row('chartevents',220615,3,3,1.2,'mg/dL',10),row('chartevents',220615,4,4,1.2,'mg/dL',10),row('chartevents',220615,5,5,1.2,'mg/dL',10),row('chartevents',220615,6,6,1.2,'mg/dL',10)])
    l=pd.DataFrame([row('labevents',50912,1,1,1.2,'mg/dL',20),row('labevents',50912,2,2,1.2,'mg/dL',10),row('labevents',50912,3,3,1.2,'mg/dL',10),row('labevents',50912,4,3,1.2,'mg/dL',15),row('labevents',50912,5,4,1.2,'mg/dL',10,text='<1.2'),row('labevents',50912,6,5,1.2,'mmol/L',10),row('labevents',51266,7,6,None,None,10,comment='synthetic comment'),row('labevents',50912,8,6,1.2,'mg/dL',10)])
    c,l=canonicalize_release(c,cat),canonicalize_release(l,cat)
    require(l.loc[l.labevent_id.eq(5),'normalized_numeric_value'].isna().all(),'Bounded result not blocked')
    require(l.loc[l.labevent_id.eq(7),'normalization_status'].eq('comment_only_unreviewed').all(),'Comment not deferred')
    kept,links,index,rep=reconcile_strict(c,l,[dict(analyte='creatinine',chart_itemid=220615,lab_itemids=[50912],canonical_unit='mg/dL')])
    require(len(links)==3 and len(kept)==len(c)+len(l)-3,'Synthetic pair count')
    require(set(links.kept_record_id)=={'chartevents:1','labevents:2','labevents:8'},'Representative selection failed')
    require(index.reconciliation_status.eq('ambiguous_exact_match').sum()==3,'Ambiguity not preserved')
    require(not kept.predictor_approved_strict.any(),'Synthetic approval leak')
    # Non-strict counterparts must never enter reconciliation.
    late=l.copy(); late.loc[0,'eligible_strict']=False
    try:
        reconcile_strict(c,late,[dict(analyte='creatinine',chart_itemid=220615,lab_itemids=[50912],canonical_unit='mg/dL')])
    except ValueError as exc:
        require('Strict source required' in str(exc),'Unexpected rejection')
    else:
        raise ValueError('Non-strict input accepted')
    # Independently exercise the source temporal validation with a chart proxy.
    tc=c.iloc[:2].copy(); tc['eligible_strict']=[True,False]
    tc.loc[tc.index[1],'available_time']=now-pd.Timedelta(minutes=10)
    tc['effective_available_time']=tc.available_time.where(tc.available_time.ge(tc.event_time),tc.event_time)
    tc['temporal_status']=['available_before_cutoff','proxy_available']
    cc=tc[KEYS+['observation_start','prediction_time','landmark_eligible']].copy()
    validate_temporal(tc,tc.loc[tc.eligible_strict],cc,'chartevents')
    # Availability exactly at the cutoff must fail.
    bad=tc.copy(); bad.loc[bad.index[0],'available_time']=end
    try:
        validate_temporal(bad,bad.loc[bad.eligible_strict],cc,'chartevents')
    except ValueError as exc:
        require('Temporal violation' in str(exc),'Unexpected boundary rejection')
    else:
        raise ValueError('Cutoff boundary accepted')
    print('Synthetic normalization/reconciliation/temporal checks: PASS')


def validate_temporal(proxy,strict,cohort,source):
    require(not proxy.empty and proxy.source_table.eq(source).all(),'Unexpected or empty source')
    require(not proxy[KEYS+['itemid']].isna().any().any(),'Missing source identifiers')
    require(not {'label','hospital_expire_flag','hospital_deathtime','hospital_dischtime'}&set(proxy),'Outcome columns present')
    require(proxy.eligible_with_proxy.eq(True).all(),'Nonproxy event in proxy view')
    # All cohort timing must agree with the authoritative temporal cohort.
    landmarks=KEYS+['observation_start','prediction_time','landmark_eligible']
    joined=proxy[landmarks].merge(cohort[landmarks],on=KEYS,how='left',validate='many_to_one',suffixes=('_event','_cohort'))
    for col in landmarks[2:]:
        require(joined[f'{col}_event'].eq(joined[f'{col}_cohort']).fillna(False).all(),f'Cohort mismatch: {col}')
    e,a,t=proxy.event_time,proxy.available_time,proxy.prediction_time
    valid=(proxy.landmark_eligible.eq(True)&e.ge(proxy.observation_start)&e.lt(t)&a.notna()&a.lt(t)&proxy.effective_available_time.lt(t))
    require(valid.fillna(False).all(),'Temporal violation in source view')
    require(proxy.eligible_strict.eq(a.ge(e)).all(),'Strict flag differs from timestamp order')
    require(proxy.effective_available_time.eq(a.where(a.ge(e),e)).all(),'Effective availability mismatch')
    require(proxy.temporal_status.eq('available_before_cutoff').eq(proxy.eligible_strict).all(),'Strict status mismatch')
    extra=proxy.loc[~proxy.eligible_strict]
    require(extra.temporal_status.eq('proxy_available').all(),'Unexpected proxy status')
    require((extra.event_time-extra.available_time).dt.total_seconds().le(3600).all(),'Chart proxy tolerance exceeded')
    if source=='labevents':
        require(extra.empty and proxy.labevent_id.is_unique and proxy.specimen_id.notna().all(),'Lab proxy or ID violation')
    pd.testing.assert_frame_equal(proxy.loc[proxy.eligible_strict].reset_index(drop=True),strict.reset_index(drop=True))


def counts(frame,baseline):
    b=frame.itemid.map({i:baseline.lookup(frame.source_table.iloc[0],int(i)).get('feature_id') for i in frame.itemid.unique()}).notna()
    mapped=frame.feature_id.notna()
    return {'events':len(frame),'items':int(frame.itemid.nunique()),'admissions':int(frame[KEYS].drop_duplicates().shape[0]),'baseline_mapped_events':int(b.sum()),'baseline_mapped_itemids':int(frame.loc[b,'itemid'].nunique()),'release_mapped_events':int(mapped.sum()),'release_mapped_itemids':int(frame.loc[mapped,'itemid'].nunique()),'excluded_predictor_events':int(frame.mapping_status.eq('excluded_predictor').sum()),'numeric_candidate_events':int(frame.numeric_candidate_available.sum()),'normalization_counts':{str(k):int(v) for k,v in frame.normalization_status.value_counts().items()},'result_status_counts':{str(k):int(v) for k,v in frame.result_status.value_counts().items()}}


def chart_self_test(cat):
    require(normalize_chart(3,None,{'kind':'score','unit':'1','minimum':1,'maximum':3})[:3]==(3.0,'1','recorded_score_preserved'),'Score check failed')
    require(normalize_chart(4,None,{'kind':'score','unit':'1','minimum':1,'maximum':3})[0] is None,'Invalid score accepted')
    require(normalize_chart(4.5,None,{'kind':'score','unit':'1','minimum':1,'maximum':8})[0] is None,'Fractional score accepted')
    require(normalize_chart(10,'sec',{'kind':'unit','unit':'s'})[:3]==(10.0,'s','normalized'),'Unit alias failed')
    require(normalize_chart(10,None,{'kind':'unit','unit':'s'})[0] is None,'Missing unit accepted')
    now=pd.Timestamp('2100-01-01')
    rows=[]
    for i,v,u,t in [(224059,3,None,'3'),(224059,4,None,'4'),(229381,2,None,'2'),(223989,None,None,'Clear'),(224697,12,'cmH2O','12'),(224697,12,None,'12')]:
        rows.append(dict(source_table='chartevents',itemid=i,subject_id=1,hadm_id=1,event_time=now,available_time=now,eligible_strict=True,eligible_with_proxy=True,valuenum=v,valueuom=u,value=t))
    out=canonicalize_chart_release(pd.DataFrame(rows),cat)
    require(out.numeric_candidate_available.tolist()==[True,False,False,False,True,False],'Chart normalization regression')
    require(out.normalized_text_value.iloc[3]=='Clear','Text not preserved')
    require(not out.predictor_approved_strict.any(),'Approval leak')
    print('Synthetic chart score/unit/text checks: PASS')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mimic-root',type=Path,default=Path('/data/mimiciv'))
    p.add_argument('--cohort-name',default='clinicrealm_200'); p.add_argument('--cutoff-hours',type=float,default=24)
    p.add_argument('--self-test',action='store_true',help='Test synthetic data only; no MIMIC input/output')
    args=p.parse_args(); project=Path(__file__).resolve().parents[1]
    base,cat,policy,configs=config(project); self_test(cat); chart_self_test(cat)
    if args.self_test: return
    import pyarrow.parquet as pq
    root=args.mimic_root/'derived/temporal_clinical'/f'{args.cohort_name}_{args.cutoff_hours:g}h'
    prior=root/'canonical_measurements/lab_integration_v1'
    prior_summary=json.loads((prior/'summary.json').read_text())
    for name,h in prior_summary['output_sha256'].items():
        require(digest(prior/name)==h,f'PRE-5 output checksum mismatch: {name}')
    for path in configs:
        expected=prior_summary['config_and_code_sha256'].get(str(path))
        if expected is not None: require(digest(path)==expected,f'PRE-5 code/config mismatch: {path}')
    dest=root/'canonical_measurements/chart_integration_v1'
    require(not dest.exists(),f'Output exists: {dest}; move it aside to rerun, no overwrite')
    dictionaries={s:args.mimic_root/'reference/v3.1/dictionaries'/n for s,n in [('chartevents','d_items.parquet'),('labevents','d_labitems.parquet')]}
    ds={s:pd.read_parquet(path).set_index('itemid',verify_integrity=True) for s,path in dictionaries.items()}
    cat.validate_dictionaries(ds)
    cohort_path=root/'cohort.parquet'; cohort=pd.read_parquet(cohort_path)
    require(cohort.cutoff_hours.eq(args.cutoff_hours).all() and not cohort[KEYS].isna().any().any() and not cohort.duplicated(KEYS).any(),'Invalid temporal cohort')
    eligible=int(cohort.landmark_eligible.sum()); require(eligible>0,'No eligible admissions')
    input_hashes={str(cohort_path):digest(cohort_path),**{str(v):digest(v) for v in dictionaries.values()},str(prior/'summary.json'):digest(prior/'summary.json')}
    for name,h in prior_summary['output_sha256'].items(): input_hashes[str(prior/name)]=h
    canonical={}; stats={}; proxy_counts={}; aggregate=[]
    dest.parent.mkdir(parents=True,exist_ok=True)
    # Atomic release directory. No existing output is ever overwritten intentionally.
    with tempfile.TemporaryDirectory(prefix='.lab_v1_',dir=dest.parent) as temp:
        stage=Path(temp)/'release'; stage.mkdir()
        def write(name,frame):
            path=stage/name; frame.to_parquet(path,index=False,compression='zstd')
            require(pq.ParquetFile(path).metadata.num_rows==len(frame),f'Parquet row count mismatch: {name}')
        for s in ('chartevents','labevents'):
            folder=root/f'{s}_expanded'; sp=folder/f'strict_{s}.parquet'; pp=folder/f'proxy_inclusive_{s}.parquet'; sm=folder/'summary.json'
            meta=json.loads(sm.read_text())
            for path in (sp,pp,sm):
                h=digest(path); input_hashes[str(path)]=h
                expected=meta.get('output_sha256',{}).get(path.name)
                if expected is not None: require(h==expected,f'Source checksum mismatch: {path}')
            if 'cohort_sha256' in meta: require(meta['cohort_sha256']==input_hashes[str(cohort_path)],'Temporal summary cohort hash mismatch')
            proxy=pd.read_parquet(pp); strict=pd.read_parquet(sp)
            require(len(proxy)==meta['total_proxy_inclusive_events'] and len(strict)==meta['total_strict_events'],'Source manifest count mismatch')
            validate_temporal(proxy,strict,cohort,s); del strict
            proxy['source_record_id']=[f'{s}:{i}' for i in range(len(proxy))]
            out=canonicalize_chart_release(proxy,cat); del proxy
            previous=pd.read_parquet(prior/f'{s}_proxy_inclusive.parquet')
            require(len(previous)==len(out) and previous.source_record_id.equals(out.source_record_id),'PRE-5 row identity changed')
            unchanged=previous.feature_id.notna() if s=='chartevents' else pd.Series(True,index=previous.index)
            pd.testing.assert_frame_equal(previous.loc[unchanged],out.loc[unchanged,previous.columns])
            del previous
            strict=out.loc[out.eligible_strict].copy().reset_index(drop=True)
            require(len(strict)==meta['total_strict_events'],'Canonical strict count mismatch')
            stats[s]=counts(strict,base); proxy_counts[s]=len(out)
            write(f'{s}_strict.parquet',strict); write(f'{s}_proxy_inclusive.parquet',out)
            report=strict.groupby(['itemid','feature_id','mapping_status','normalization_status'],dropna=False).size().rename('events').reset_index(); report.insert(0,'source_table',s); aggregate.append(report)
            stats[s]['chart_value_review_counts']={str(k):int(v) for k,v in strict.chart_value_review_status.value_counts().items()}
            canonical[s]=strict; del out
            print(f'{s}: strict={len(strict):,}; mapped={stats[s]["release_mapped_events"]:,}; numeric candidates={stats[s]["numeric_candidate_events"]:,}',flush=True)
        kept,links,index,overlap=reconcile_strict(canonical['chartevents'],canonical['labevents'],policy['pairs'],policy['value_atol'])
        pd.testing.assert_frame_equal(pd.read_parquet(prior/'strict_reconciliation_links.parquet'),links)
        require(len(kept)==prior_summary['strict_events_after_reconciliation'],'PRE-5 reconciliation changed')
        write('strict_reconciled.parquet',kept); write('strict_reconciliation_links.parquet',links); write('strict_reconciliation_index.parquet',index)
        overlap.to_csv(stage/'overlap_summary.csv',index=False)
        pd.concat(aggregate,ignore_index=True).to_csv(stage/'normalization_summary.csv',index=False)
        total=sum(v['events'] for v in stats.values())
        require(total==len(index)==len(kept)+len(links),'Strict reconciliation accounting mismatch')
        require(len(links)==overlap.reciprocal_unique_pairs.sum(),'Pair summary mismatch')
        require(not kept.predictor_approved_strict.any(),'Predictor approval in final data')
        summary={'release':'chart_integration_v1','cohort_admissions':len(cohort),'eligible_admissions':eligible,'source_strict':stats,'source_proxy_inclusive_events':proxy_counts,'strict_events_before_reconciliation':total,'strict_reciprocal_pairs':len(links),'strict_events_after_reconciliation':len(kept),'strict_chart_first_pairs':int(overlap.chart_first.sum()),'strict_lab_first_pairs':int(overlap.lab_first.sum()),'strict_same_availability_pairs':int(overlap.same_availability.sum()),'ambiguous_exact_edges':int(overlap.ambiguous_edges.sum()),'reconciled_mapped_events':int(kept.feature_id.notna().sum()),'reconciled_numeric_candidate_events':int(kept.numeric_candidate_available.sum()),'reconciled_eligible_admissions_with_events':int(kept[KEYS].drop_duplicates().shape[0]),'approved_predictors':0,'catalog_features_baseline':len(base.features),'catalog_features_release':len(cat.features),'catalog_sources_baseline':len(base.source_index),'catalog_sources_release':len(cat.source_index),'input_sha256':input_hashes,'config_and_code_sha256':{str(x):digest(x) for x in configs},'output_sha256':{x.name:digest(x) for x in sorted(stage.iterdir())},'limitations':['Candidate representation only, not approved for LLM prediction. New text vocabularies and unresolved encoded scores need screening before prompts. Remaining charted labs are not reconciled; no new cross-source pairs.','Only reciprocal unique exact matches among strict evidence, for 15 predefined analytes; no fuzzy matching.','Keep earliest source, prefer laboratory on availability ties; do not transfer metadata.','Proxy views are normalized but not reconciled.','Raw comments are private and uninterpreted. Blood gas specimen type unresolved.','Explicit admission linkage only; null hadm_id excluded upstream.']}
        (stage/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        require(not dest.exists(),'Release destination appeared during processing')
        stage.rename(dest)
    print(json.dumps(summary,indent=2)); print('Saved:',dest); print('PRE-H chart expansion: PASS')

if __name__=='__main__': main()
