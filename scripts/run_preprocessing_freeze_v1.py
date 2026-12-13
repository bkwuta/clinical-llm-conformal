"""PRE-J: read-only audit of PRE-A..I and freeze a development-only release."""
import argparse
from collections import Counter, defaultdict
import hashlib
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd
import yaml
from clinical_llm_conformal.unified_representation import render
from clinical_llm_conformal.fluid_rrt import aggregate

KEY = ['subject_id', 'hadm_id']
VIEWS = {'strict': {'strict'}, 'baseline': {'strict', 'context'},
         'expanded': {'strict', 'context', 'history_proxy', 'initiation_proxy'}}
SOURCES = {'measurement': 'strict', 'fluid': 'strict', 'medication': 'strict',
           'procedure': 'strict', 'context': 'context', 'history': 'history_proxy',
           'medication_proxy': 'initiation_proxy'}
# Conservative screen of rendered labels, not a clinical semantic validator.
FORBIDDEN = re.compile(r'\b(?:mortality|death|deceased|expired|discharge[ds]?|disposition|autopsy|hospice|palliative|dnr|dni|code status|comfort measures|organ donor|hospital_expire_flag|subject_id|hadm_id|ground truth|outcome label)\b', re.I)
# Cross-group related concepts: report rather than silently change established groups.
OVERLAP = {
    'respiratory_support': r'\b(?:ventilat\w*|intubat\w*|extubat\w*|tracheostom\w*|cpap|bipap|peep|airway)\b',
    'renal_replacement': r'\b(?:dialysis|hemodialysis|rrt|crrt|cvvh\w*|renal replacement|ultrafiltrat\w*)\b',
    'urine': r'\b(?:urine|urinary)\b',
    'vasoactive_support': r'\b(?:vasopressor\w*|norepinephrine|epinephrine|vasopressin|phenylephrine|dopamine|dobutamine|milrinone)\b',
    'sedation': r'\b(?:sedat\w*|propofol|dexmedetomidine|midazolam|lorazepam|ketamine)\b',
    'glucose_control': r'\b(?:glucose|insulin|glycemic)\b',
}

def require(condition, message):
    if not bool(condition):
        raise RuntimeError(message)

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

def keys(df):
    require(not df[KEY].isna().any().any(), 'Null admission key')
    return set(df[KEY].itertuples(index=False, name=None))

def temporal(df, eligible, event, available, start=None):
    cols = KEY + list(dict.fromkeys([event, available] + ([start] if start else [])))
    t = df[cols].merge(eligible[KEY + ['observation_start', 'prediction_time']], on=KEY, how='left', validate='many_to_one')
    e, a = pd.to_datetime(t[event]), pd.to_datetime(t[available])
    ok = e.notna() & a.notna() & t.observation_start.notna() & t.prediction_time.notna()
    ok &= e.ge(t.observation_start) & e.lt(t.prediction_time) & a.ge(e) & a.lt(t.prediction_time)
    if start:
        s = pd.to_datetime(t[start]); ok &= s.notna() & s.ge(t.observation_start) & s.le(e)
    require(ok.fillna(False).all(), f'Temporal violation in {event}/{available}: {int((~ok.fillna(False)).sum())} rows')
    return len(t)

def independent_render(blocks, view, retain=None, fine=False):
    groups = defaultdict(list)
    for b in blocks:
        if b['layer'] not in VIEWS[view]: continue
        g = b['broad'] + '/' + b['fine'] if fine else b['broad']
        if retain is None or g in retain:
            groups[g].append(b['text'])
    return '\n\n'.join(f'[{g}]\n' + '\n'.join(groups[g]) for g in sorted(groups))

def audit_records(records, eligible_keys):
    rec_keys = set(); block_index = {}; overlaps = Counter(); duplicate_across = 0
    groups = set(); checks = 0; layers = Counter(); coverage = Counter()
    for r in records:
        require(set(r) == {'subject_id','hadm_id','blocks'}, 'Unexpected record field')
        k = (r['subject_id'], r['hadm_id'])
        require(k not in rec_keys, 'Duplicate record'); rec_keys.add(k)
        texts = defaultdict(set); concepts = defaultdict(set)
        require(isinstance(r['blocks'], list) and len(r['blocks']) > 0, 'Empty record')
        for b in r['blocks']:
            require(set(b) == {'block_id','layer','broad','fine','text','source'}, 'Unexpected block field')
            require(SOURCES.get(b['source']) == b['layer'], 'Source/layer mismatch')
            require(re.fullmatch(r'b\d{5,}', b['block_id']) is not None, 'Invalid block ID')
            require(all(re.fullmatch(r'[A-Za-z0-9_]+', b[x]) for x in ['broad','fine']), 'Invalid group token')
            idx = (*k,b['block_id']); require(idx not in block_index, 'Duplicate block ID'); block_index[idx] = b
            text = b['text']; require(isinstance(text,str) and text.strip() and '\n' not in text and '\r' not in text, 'Unexpected block text')
            require(not FORBIDDEN.search(text), 'Potential forbidden content in rendered block; inspect locally before release')
            require(not any(re.search(r'(?<!\d)' + str(x) + r'(?!\d)', text) for x in k), 'Identifier in prompt')
            layers[b['layer']] += 1
            texts[' '.join(text.lower().split())].add(b['broad'])
            for name, pat in OVERLAP.items():
                if re.search(pat, text, re.I): concepts[name].add(b['broad'])
        duplicate_across += sum(len(gs)>1 for gs in texts.values())
        for name, gs in concepts.items():
            if len(gs)>1: overlaps[(name,'|'.join(sorted(gs)))] += 1
        for view, allowed in VIEWS.items():
            for fine in (False,True):
                granularity = 'fine' if fine else 'broad'
                present = {b['broad'] + '/' + b['fine'] if fine else b['broad'] for b in r['blocks'] if b['layer'] in allowed}
                groups.update((view,granularity,g) for g in present)
                for g in present: coverage[(view,granularity,g)] += 1
                full = independent_render(r['blocks'],view,fine=fine)
                require(render(r,view,granularity=granularity) == full, 'Full rendering mismatch')
                require(render(r,view,retain=present,granularity=granularity) == full, 'Retain all mismatch')
                require(render(r,view,retain=set(),granularity=granularity) == '', 'Empty retention leaked')
                checks += 3
                for g in present:
                    for retain in ({g},present-{g}):
                        require(render(r,view,retain=retain,granularity=granularity) == independent_render(r['blocks'],view,retain,fine), 'Perturbation mismatch')
                        checks += 1
    require(rec_keys == eligible_keys, 'Representation cohort mismatch')
    require(duplicate_across == 0, 'Identical block text appears in multiple broad groups')
    return block_index, layers, checks, overlaps, coverage

def pilot_partitions(labels, seed):
    # Stratify by subject-level any positive, never split repeat admissions.
    strata = labels.groupby('subject_id').label.max()
    assignment = {}
    for y, values in strata.groupby(strata):
        ids = sorted(values.index, key=lambda s: (hashlib.sha256(f'{seed}:{int(s)}'.encode()).hexdigest(), int(s)))
        n = max(1,min(len(ids)-1,round(.2*len(ids)))) if len(ids)>1 else 0
        assignment.update({s: 'pilot_holdout' if j<n else 'pilot_development' for j,s in enumerate(ids)})
    out = labels[KEY].copy(); out['partition'] = out.subject_id.map(assignment)
    require(out.partition.notna().all() and out.groupby('subject_id').partition.nunique().eq(1).all(), 'Subject crossed partitions')
    return out

def selftest():
    t = pd.Timestamp('2200-01-01'); c = pd.DataFrame([dict(subject_id=1,hadm_id=2,observation_start=t,prediction_time=t+pd.Timedelta(hours=24))])
    d = pd.DataFrame([dict(subject_id=1,hadm_id=2,e=t,a=t)])
    require(temporal(d,c,'e','a')==1,'Synthetic valid timestamp')
    try: temporal(d.assign(a=t+pd.Timedelta(hours=24)),c,'e','a')
    except RuntimeError: pass
    else: raise RuntimeError('Synthetic cutoff failure')
    r = {'subject_id':12345678,'hadm_id':23456789,'blocks':[{'block_id':'b00000','source':'measurement','layer':'strict','broad':'respiratory','fine':'oxygen','text':'Oxygen 98%'},{'block_id':'b00001','source':'history','layer':'history_proxy','broad':'medical_history','fine':'history','text':'Prior coded history: renal disease'}]}
    audit_records([r],{(12345678,23456789)})
    bad=json.loads(json.dumps(r)); bad['blocks'][1]['layer']='strict'
    try: audit_records([bad],{(12345678,23456789)})
    except RuntimeError: pass
    else: raise RuntimeError('Synthetic proxy layer failure')
    bad=json.loads(json.dumps(r)); bad['blocks'].append(dict(bad['blocks'][0],block_id='b00002',broad='hemodynamics'))
    try: audit_records([bad],{(12345678,23456789)})
    except RuntimeError: pass
    else: raise RuntimeError('Synthetic duplicate group failure')
    d = pd.DataFrame({'subject_id':[1,1,2,3,4,5],'hadm_id':[1,2,3,4,5,6],'label':[0,1,1,0,0,0]})
    p=pilot_partitions(d,20261213); require(p.equals(pilot_partitions(d,20261213)),'Nondeterministic split')
    require(p.groupby('subject_id').partition.nunique().max()==1,'Split synthetic test')
    print('Synthetic cutoff, layer, rendering and subject partition checks: PASS')

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cohort-name',default='clinicrealm_200'); ap.add_argument('--cutoff-hours',type=int,default=24)
    ap.add_argument('--data-root',type=Path,default=Path('/data/mimiciv')); ap.add_argument('--self-test',action='store_true')
    a=ap.parse_args(); selftest()
    if a.self_test: return
    require(re.fullmatch(r'[A-Za-z0-9_-]+',a.cohort_name) and a.cutoff_hours>0,'Invalid arguments')
    root=a.data_root.resolve(); project=Path(__file__).resolve().parents[1]; os.chdir(project)
    if root.is_relative_to(Path('/data')):
        mount=subprocess.check_output(['findmnt','-rn','-M','/data','-o','UUID,OPTIONS'],text=True).strip().split(maxsplit=1)
        require(len(mount)==2 and mount[0]=='9dbd1d4e-62da-42ed-bf34-4eecf71da5cd' and 'rw' in mount[1].split(',') and not set(mount[1].split(',')) & {'emergency_ro','shutdown'},'Unexpected SSD mount')
    base=root/'derived/temporal_clinical'/f'{a.cohort_name}_{a.cutoff_hours}h'; out=base/'preprocessing_freeze_v1'; require(not out.exists(),'Output already exists')
    cp=base/'cohort.parquet'; original=root/'cohorts'/f'{a.cohort_name}.parquet'; raw=root/'raw_cohorts'/a.cohort_name
    verified={}; checks={}; reports={}
    def verify(path, expected=None):
        p=Path(path).resolve(); key=str(p)
        if key not in verified: verified[key]=sha(p)
        require(expected is None or verified[key]==expected,f'Checksum mismatch: {p}')
        return verified[key]
    folders={'lab':base/'canonical_measurements/lab_integration_v1','chart':base/'canonical_measurements/chart_integration_v1','fluid':base/'fluid_rrt_v1','history':base/'history_integration_v1','meds':base/'medication_integration_v1','unified':base/'unified_representation_v1'}
    ch=verify(cp); orig_hash=verify(original)
    for name,folder in folders.items():
        sp=folder/'summary.json'; verify(sp); m=read_json(sp); reports[name]=m
        require(m['approved_predictors']==0,'Unexpected upstream approval')
        require(m['input_sha256'].get(str(cp))==ch,'Upstream cohort mismatch: '+name)
        for field in ('input_sha256','config_and_code_sha256'):
            for path,digest in m.get(field,{}).items(): verify(path,digest)
        for filename,digest in m['output_sha256'].items():
            require(Path(filename).name==filename,'Invalid output name'); verify(folder/filename,digest)
    # Verify all acquisition manifests, including chart/lab raw data and expanded temporal releases.
    acquisitions = [(raw/name,name) for name in ('chartevents','labevents','inputevents','outputevents','procedureevents')]
    acquisitions += [(raw/'history_v1'/name,name) for name in ('admissions','diagnoses_icd','procedures_icd','patients')]
    acquisitions += [(raw/'medications_v1'/name,name) for name in ('prescriptions','pharmacy','emar','emar_detail')]
    for folder,name in acquisitions:
        mp=folder/'manifest.json'; verify(mp); manifest=read_json(mp)
        require(manifest['cohort_sha256']==orig_hash and manifest['mimic_version']=='3.1' and manifest['observation_cutoff_applied'] is False,'Raw acquisition scope mismatch: '+name)
        require(manifest['source_table'].endswith('.'+name),'Raw source mismatch: '+name)
        verify(folder/(name+'.parquet'),manifest['output_sha256'])
    checks['raw_acquisition_manifests']=len(acquisitions)
    for name in ('chartevents','labevents'):
        folder=base/(name+'_expanded'); sp=folder/'summary.json'; verify(sp); meta=read_json(sp)
        if 'cohort_sha256' in meta: require(meta['cohort_sha256']==ch,'Expanded temporal cohort mismatch')
        if 'source_sha256' in meta: verify(raw/name/(name+'.parquet'),meta['source_sha256'])
        if 'policy_sha256' in meta: verify(meta['policy_config'],meta['policy_sha256'])
        for filename,digest in meta.get('output_sha256',{}).items():
            require(Path(filename).name==filename,'Invalid temporal output name'); verify(folder/filename,digest)
    # Include the medication runner's separate code hash and exact pinned Charlson SQL.
    verify(project/'scripts/run_medication_integration_v1.py',reports['meds']['code_sha256'])
    hr=reports['history']; sql=subprocess.check_output(['git','-C',str(Path.home()/'reference-repos/mimic-code'),'show',f"{hr['reference_commit']}:{hr['reference_path']}"])
    require(hashlib.sha256(sql).hexdigest()==hr['reference_sha256'],'Charlson reference mismatch')
    cohort=pd.read_parquet(cp); orig=pd.read_parquet(original); require(keys(cohort)==keys(orig) and not cohort.duplicated(KEY).any() and not orig.duplicated(KEY).any(),'Cohort mismatch')
    c=cohort.loc[cohort.landmark_eligible].copy(); ks=keys(c)
    require(len(c)>0 and c.observation_start.lt(c.prediction_time).all() and c.prediction_time.sub(c.icu_intime).eq(pd.Timedelta(hours=a.cutoff_hours)).all(),'Landmark mismatch')
    require(all(m['eligible_admissions']==len(c) for m in reports.values()),'Upstream eligible count mismatch')
    def load(domain,name): return pd.read_parquet(folders[domain]/(name+'.parquet'))
    # Outcome labels isolated from rendering; independently confirm target admission and cutoff.
    admissions=pd.read_parquet(raw/'history_v1/admissions/admissions.parquet'); target=c[KEY+['observation_start','prediction_time']].merge(admissions[KEY+['admittime','dischtime','deathtime','hospital_expire_flag']],on=KEY,validate='one_to_one',how='left')
    require(target.admittime.eq(target.observation_start).all() and target.dischtime.gt(target.prediction_time).all(),'Admission/cutoff mismatch')
    require((target.deathtime.isna()|target.deathtime.gt(target.prediction_time)).all(),'Death at/before prediction landmark')
    labels=target[KEY+['hospital_expire_flag']].rename(columns={'hospital_expire_flag':'label'}); require(labels.label.isin([0,1]).all(),'Invalid outcome')
    labels['label']=labels.label.astype('int64'); labels=labels.sort_values(KEY).reset_index(drop=True)
    for d in (orig,cohort):
        if 'label' in d:
            j=labels.merge(d[KEY+['label']],on=KEY,validate='one_to_one',suffixes=('_raw','_cohort'),how='left')
            require(j.label_raw.eq(j.label_cohort).fillna(False).all(),'Outcome mismatch')
    # Independently check all source time inequalities, not merely eligibility flags.
    m=load('chart','strict_reconciled'); require(m.eligible_strict.all() and m.source_record_id.is_unique,'Invalid reconciled strict data')
    checks['strict_measurements']=temporal(m,c,'event_time','available_time')
    for source in ('chartevents','labevents'):
        d=load('chart',source+'_strict'); require(d.eligible_strict.all(),'Non-strict source row'); checks[source]=temporal(d,c,'event_time','available_time')
        require(pd.to_datetime(d.charttime).eq(pd.to_datetime(d.event_time)).all() and pd.to_datetime(d.storetime).eq(pd.to_datetime(d.available_time)).all(),'Measurement timestamp provenance mismatch')
    fluid={s:load('fluid',s+'_strict') for s in ('inputevents','outputevents','procedureevents')}
    for s,d in fluid.items():
        require(d.eligible_strict.all(),'Non-strict fluid source row'); checks[s]=temporal(d,c,'charttime' if s=='outputevents' else 'endtime','storetime',None if s=='outputevents' else 'starttime')
    pr=load('history','current_icu_procedure_candidates'); checks['current_procedures']=temporal(pr,c,'endtime','storetime','starttime')
    require(set(pr.fluid_source_record_id)<=set(fluid['procedureevents'].fluid_source_record_id),'Procedure lineage mismatch')
    me=load('meds','strict_medication_evidence'); checks['strict_medications']=temporal(me,c,'event_time','available_time')
    proxy=load('meds','initiation_proxy_evidence'); checks['initiation_proxies']=temporal(proxy,c,'starttime','storetime')
    # Verify strict/proxy medication projections against source audits and independently check interval starts.
    ea=load('meds','emar_audit'); ia=load('meds','inputevents_audit')
    e=ea.loc[ea.administration_candidate]; i=ia.loc[ia.administration_candidate]; p=ia.loc[ia.initiation_proxy_candidate]
    require(e.eligible_strict.all() and i.eligible_strict.all() and not p.administration_candidate.any(),'Medication evidence mismatch')
    temporal(e,c,'charttime','storetime'); temporal(i,c,'endtime','storetime','starttime'); temporal(p,c,'starttime','storetime')
    cols=KEY+['medication_group','medication_identity','event_time','available_time','source_table']; pc=KEY+['medication_group','medication_identity','starttime','storetime']
    require(Counter(me[cols].itertuples(index=False,name=None))==Counter(pd.concat([e[cols],i[cols]]).itertuples(index=False,name=None)),'Strict medication projection mismatch')
    require(Counter(proxy[pc].itertuples(index=False,name=None))==Counter(p[pc].itertuples(index=False,name=None)),'Initiation proxy projection mismatch')
    # Recompute fluid windows with the frozen PRE-E aggregation on only independently audited strict records.
    cfg=yaml.safe_load((project/'configs/fluid_rrt_v1.yaml').read_text()); chart=load('lab','chartevents_strict'); chart=chart.loc[chart.itemid.isin(cfg['rrt_chart_ids'])]
    temporal(chart,c,'event_time','available_time'); f=load('fluid','admission_fluid_features')
    rebuilt=aggregate(cohort,fluid['inputevents'],fluid['outputevents'],fluid['procedureevents'],chart,cfg)
    order=KEY+['window']; pd.testing.assert_frame_equal(f.sort_values(order).reset_index(drop=True),rebuilt[f.columns].sort_values(order).reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-8)
    checks['fluid_windows_recomputed']=len(f)
    # Independently reconstruct per-target historical linkage from admissions; ICD codes remain proxies.
    links=load('history','prior_encounter_links'); potential=c[KEY+['observation_start']].merge(admissions[KEY+['admittime','dischtime']].rename(columns={'hadm_id':'prior_hadm_id'}),on='subject_id')
    eligible_prior=potential.loc[potential.hadm_id.ne(potential.prior_hadm_id)&potential.admittime.le(potential.dischtime)&potential.dischtime.lt(potential.observation_start)]
    hk=KEY+['prior_hadm_id']; require(not links.duplicated(hk).any() and set(links[hk].itertuples(index=False,name=None))==set(eligible_prior[hk].itertuples(index=False,name=None)),'Historical linkage mismatch')
    for name in ('prior_diagnosis_evidence','prior_procedure_evidence'):
        h=load('history',name); require(set(h[hk].itertuples(index=False,name=None))<=set(links[hk].itertuples(index=False,name=None)),'Historical ICD leakage'); checks[name]=len(h)
    checks['prior_encounter_links']=len(links)
    # Cross-check history counts and frozen comorbidity flags against prior coded evidence.
    import run_history_integration_v1 as history_runner
    hist=load('history','historical_proxy_features'); require(keys(hist)==ks and not hist.duplicated(KEY).any(),'History feature cohort mismatch')
    linked_counts=links.groupby(KEY).size().rename('prior_count').reset_index()
    j=hist.merge(linked_counts,on=KEY,how='left',validate='one_to_one')
    require(j.observed_prior_admissions.eq(j.prior_count.fillna(0)).all(),'Prior encounter count mismatch')
    rules,rhash=history_runner.load_rules(Path.home()/'reference-repos/mimic-code'); require(rhash==hr['reference_sha256'],'Charlson rule hash mismatch')
    dx=load('history','prior_diagnosis_evidence'); flags=history_runner.charlson_flags(dx,rules)
    comp=list(history_runner.COMPONENTS)
    expected=c[KEY].merge(flags,on=KEY,how='left',validate='one_to_one')
    for name in comp:
        pd.testing.assert_series_equal(hist.sort_values(KEY)[name].astype('Int64').reset_index(drop=True),expected.sort_values(KEY)[name].astype('Int64').reset_index(drop=True),check_names=False)
    checks['historical_comorbidity_recomputed']=len(hist)
    # Validate every record, measurement lineage, and every single-group retention/removal.
    un=folders['unified']; records=[json.loads(x) for x in (un/'patient_records.jsonl').read_text().splitlines()]
    block_index,layers,perturbations,overlap,coverage=audit_records(records,ks)
    lin=load('unified','measurement_summary_lineage'); lk=KEY+['block_id']; require(not lin.duplicated(lk+['source_record_id']).any(),'Duplicate measurement lineage row')
    require(set(lin[lk].itertuples(index=False,name=None))=={k for k,b in block_index.items() if b['source']=='measurement'},'Measurement block lineage coverage mismatch')
    require(not lin.source_record_id.duplicated().any(),'Same measurement contributes to multiple blocks')
    src=m[KEY+['source_record_id']].merge(lin[KEY+['source_record_id']],on=KEY+['source_record_id'],how='inner',validate='one_to_one'); require(len(src)==len(lin),'Missing or cross-admission measurement lineage')
    for row in lin[lk+['broad','fine','source']].drop_duplicates().itertuples(index=False,name=None):
        b=block_index[tuple(row[:3])]; require(tuple(row[3:])==(b['broad'],b['fine'],b['source']),'Lineage group mismatch')
    checks['measurement_lineage_rows']=len(lin)
    del m,src,fluid,chart,rebuilt,f,ea,ia,e,i,p,dx,records,block_index
    gc.collect()
    # Exact deterministic PRE-I replay in a private temporary directory; installed source untouched.
    # Only change the destination assignment in a temporary source copy, with an exact-match guard.
    runner=project/'scripts/run_unified_representation_v1.py'; verify(runner)
    source=runner.read_text(); anchor="output=base/'unified_representation_v1'; require(not output.exists(),'Output already exists')"
    require(source.count(anchor)==1,'Unsupported PRE-I runner version for replay')
    with tempfile.TemporaryDirectory(prefix='.pre11_',dir=base) as tmp:
        td=Path(tmp); replay=td/'replay'; replay_script=td/'replay_pre10.py'
        replay_script.write_text(source.replace(anchor,f"output=Path({str(replay)!r}); require(not output.exists(),'Output already exists')"))
        cmd=[sys.executable,str(replay_script),'--cohort-name',a.cohort_name,'--cutoff-hours',str(a.cutoff_hours),'--data-root',str(root)]
        env=os.environ.copy(); env['PYTHONPATH']=str(project/'src')+os.pathsep+env.get('PYTHONPATH','')
        subprocess.run(cmd,cwd=project,env=env,check=True,stdout=subprocess.DEVNULL)
        require(sha(replay/'patient_records.jsonl')==sha(un/'patient_records.jsonl'),'PRE-I deterministic record replay mismatch')
        pd.testing.assert_frame_equal(pd.read_parquet(replay/'measurement_summary_lineage.parquet'),lin)
        require(sha(replay/'group_coverage.csv')==sha(un/'group_coverage.csv'),'Group coverage replay mismatch')
        checks['deterministic_replay']=True
        # Development only: no formal calibration or test designation. Outcomes never stored in records.
        partitions=pilot_partitions(labels,20261213); counts=labels.merge(partitions,on=KEY,validate='one_to_one').groupby('partition').agg(admissions=('label','size'),subjects=('subject_id','nunique'),deaths=('label','sum')).reset_index()
        stage=td/'release'; stage.mkdir(mode=0o700)
        shutil.copyfile(un/'patient_records.jsonl',stage/'patient_records.jsonl'); shutil.copyfile(un/'measurement_summary_lineage.parquet',stage/'measurement_summary_lineage.parquet')
        labels.to_parquet(stage/'pilot_outcomes.parquet',index=False); partitions.to_parquet(stage/'pilot_partitions.parquet',index=False)
        pd.DataFrame([(v,g,n,k) for (v,g,n),k in sorted(coverage.items())],columns=['view','granularity','group','admissions']).to_csv(stage/'group_coverage.csv',index=False)
        pd.DataFrame([(name,gs,n) for (name,gs),n in sorted(overlap.items())],columns=['concept','broad_groups','admissions']).to_csv(stage/'potential_group_overlap.csv',index=False)
        protocol={'schema_version':1,'status':'development_only','task':'in-hospital mortality after the fixed ICU landmark','positive_label':1,'cutoff_hours':a.cutoff_hours,'primary_view':'baseline','sensitivity_views':['strict','expanded'],'primary_granularity':'broad','sensitivity_granularity':'fine','group_definition':'frozen PRE-I; possible concept redundancy across groups; ablation is information removal, not a causal intervention','split_seed':20261213,'pilot_holdout_fraction_approx':0.2,'partition_unit':'subject_id','formal_calibration_test':'not created; fresh subject-disjoint data required after model/prompt/selection policy freeze','predictor_approval':'none; research candidates only','prediction_model_and_sampling':'not frozen; determine in pilot','raw_data_export_allowed':False}
        (stage/'experiment_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
        verify(Path(__file__)); summary={'release':'preprocessing_freeze_v1','status':'PASS_DEVELOPMENT_ONLY','eligible_admissions':len(c),'subjects':int(c.subject_id.nunique()),'positive_outcomes':int(labels.label.sum()),'blocks_by_layer':dict(layers),'checks':checks,'rendering_checks':perturbations,'identical_text_cross_broad_groups':0,'potential_overlap_patterns':len(overlap),'pilot_partitions':counts.to_dict(orient='records'),'approved_predictors':0,'input_sha256':dict(sorted(verified.items())),'output_sha256':{x.name:sha(x) for x in sorted(stage.iterdir())},'limitations':['No clinical approval or exhaustive semantic leakage certification. Keyword screen is limited.','Cross-group concept overlaps are reported, not removed; related evidence and duplicate clinical concepts may persist.','Exact replay checks reproducibility, not independent algorithm correctness. Fluid recomputation uses frozen aggregation. Historical ICD availability is still proxy evidence.','Development cohort has influenced preprocessing; pilot holdout is not an untouched formal test set. No conformal guarantee is claimed.','No new data or model calls; model, sampling, DBSA selection and formal conformal protocol remain to be frozen.']}
        (stage/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); require(not out.exists(),'Output exists'); stage.rename(out)
    # Keep console aggregate-only and reasonably short; full manifest local.
    print(json.dumps({k:v for k,v in summary.items() if k not in ('input_sha256','output_sha256')},indent=2)); print('Saved:',out); print('PRE-J preprocessing freeze: PASS (development only)')

if __name__=='__main__': main()
