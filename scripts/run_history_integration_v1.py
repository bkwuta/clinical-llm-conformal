"""PRE-F.2: admission context, prior-encounter ICD proxy and completed ICU procedures."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
import tempfile
import pandas as pd

KEYS = ['subject_id', 'hadm_id']
COMMIT = 'e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2'
CHARLSON_PATH = 'mimic-iv/concepts/comorbidity/charlson.sql'
COMPONENTS = ('myocardial_infarct','congestive_heart_failure','peripheral_vascular_disease',
              'cerebrovascular_disease','dementia','chronic_pulmonary_disease','rheumatic_disease',
              'peptic_ulcer_disease','mild_liver_disease','diabetes_without_cc','diabetes_with_cc',
              'paraplegia','renal_disease','malignant_cancer','severe_liver_disease','metastatic_solid_tumor','aids')
STATUSES = {'finishedrunning','stopped','changed','paused'}


def require(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def keyset(df, keys=KEYS):
    require(not df[keys].isna().any().any(), 'Null linkage key')
    return set(df[keys].itertuples(index=False, name=None))


def load_rules(repo):
    # Use the immutable local Git object, not the working tree or a live web download.
    raw = subprocess.check_output(['git','-C',str(repo),'show',f'{COMMIT}:{CHARLSON_PATH}'])
    sql = re.sub(r'--[^\n]*', '', raw.decode())
    sql = re.sub(r'/\*.*?\*/', '', sql, flags=re.S)
    rules = dict((name.lower(), ' '.join(expr.split())) for expr, name in re.findall(
        r'MAX\s*\(\s*CASE\s+WHEN\s+(.*?)\s+THEN\s+1\s+ELSE\s+0\s+END\s*\)\s+AS\s+(\w+)', sql, re.I|re.S))
    require(set(rules)==set(COMPONENTS), 'Unexpected pinned Charlson expression structure; no fallback applied')
    # The extracted conditions must consist exclusively of code comparisons.
    for name, expr in rules.items():
        rest = re.sub(r"'[A-Za-z0-9]+'", '', expr)
        rest = re.sub(r'\b(?:SUBSTR|icd9_code|icd10_code|IN|BETWEEN|AND|OR|NOT)\b', '', rest, flags=re.I)
        require(re.fullmatch(r'[\s\d(),=<>!]*', rest) is not None, f'Unsupported Charlson expression: {name}')
    return rules, hashlib.sha256(raw).hexdigest()


def normalize_codes(frame, dictionary):
    d = frame.copy()
    d['icd_code'] = d.icd_code.astype('string').str.strip().str.upper().str.replace('.', '', regex=False)
    d['icd_version'] = pd.to_numeric(d.icd_version, errors='coerce').astype('Int64')
    dictionary = dictionary.copy()
    if not {'icd_code','icd_version'} <= set(dictionary.columns):
        dictionary = dictionary.reset_index()
    dictionary['icd_code'] = dictionary.icd_code.astype('string').str.strip().str.upper().str.replace('.', '', regex=False)
    dictionary['icd_version'] = pd.to_numeric(dictionary.icd_version, errors='coerce').astype('Int64')
    require(not dictionary[['icd_code','icd_version']].duplicated().any(), 'Duplicate ICD dictionary key')
    require(not dictionary[['icd_code','icd_version']].isna().any().any(), 'Null ICD dictionary key')
    d = d.merge(dictionary[['icd_code','icd_version','long_title']], on=['icd_code','icd_version'], how='left', validate='many_to_one')
    d['code_valid'] = d.icd_version.isin([9,10]) & d.icd_code.str.fullmatch(r'[A-Z0-9]+').fillna(False) & d.long_title.notna()
    return d


def prior_links(targets, admissions):
    a = admissions[KEYS+['admittime','dischtime']].rename(columns={'hadm_id':'prior_hadm_id','admittime':'prior_admittime','dischtime':'prior_dischtime'})
    links = targets[KEYS+['target_admittime']].merge(a, on='subject_id', how='inner', validate='many_to_many')
    mask = (links.hadm_id.ne(links.prior_hadm_id) & links.prior_admittime.notna() & links.prior_dischtime.notna()
            & links.prior_admittime.le(links.prior_dischtime) & links.prior_dischtime.lt(links.target_admittime))
    links = links.loc[mask].copy()
    require(not links[KEYS+['prior_hadm_id']].duplicated().any(), 'Duplicate history linkage')
    links['availability_evidence'] = 'prior_discharge_proxy_not_coding_timestamp'
    links['predictor_approved_strict'] = False
    return links


def attach_codes(links, codes, procedure=False):
    cols = KEYS+['seq_num','icd_code','icd_version','long_title','code_valid']+(['chartdate'] if procedure else [])
    right = codes[cols].rename(columns={'hadm_id':'prior_hadm_id'})
    result = links.merge(right, on=['subject_id','prior_hadm_id'], how='inner', validate='many_to_many')
    # A coded procedure date must fall within the prior admission (date precision only).
    if procedure:
        day = pd.to_datetime(result.chartdate, errors='coerce').dt.normalize()
        result['procedure_date_valid'] = day.ge(result.prior_admittime.dt.normalize()) & day.le(result.prior_dischtime.dt.normalize())
    require(result.prior_dischtime.lt(result.target_admittime).all(), 'Future historical encounter')
    require(result.hadm_id.ne(result.prior_hadm_id).all(), 'Current ICD leakage')
    return result


def charlson_flags(codes, rules):
    if not len(codes):
        return pd.DataFrame(columns=KEYS+list(COMPONENTS))
    d = codes.loc[codes.code_valid, KEYS+['icd_version','icd_code']].drop_duplicates().copy()
    if d.empty:
        return pd.DataFrame(columns=KEYS+list(COMPONENTS))
    d['icd9_code'] = d.icd_code.where(d.icd_version.eq(9))
    d['icd10_code'] = d.icd_code.where(d.icd_version.eq(10))
    with sqlite3.connect(':memory:') as db:
        d[KEYS+['icd9_code','icd10_code']].to_sql('history_codes', db, index=False)
        expressions = ', '.join(f'MAX(CASE WHEN {rules[k]} THEN 1 ELSE 0 END) AS {k}' for k in COMPONENTS)
        return pd.read_sql_query('SELECT subject_id, hadm_id, '+expressions+' FROM history_codes GROUP BY subject_id, hadm_id', db)


def score(flags):
    # Disease-only burden; age remains a separate demographic candidate.
    simple = ['myocardial_infarct','congestive_heart_failure','peripheral_vascular_disease','cerebrovascular_disease','dementia','chronic_pulmonary_disease','rheumatic_disease','peptic_ulcer_disease']
    return (flags[simple].sum(axis=1, min_count=len(simple))
            + flags[['mild_liver_disease','severe_liver_disease']].mul([1,3]).max(axis=1,skipna=False)
            + flags[['diabetes_without_cc','diabetes_with_cc']].mul([1,2]).max(axis=1,skipna=False)
            + flags[['malignant_cancer','metastatic_solid_tumor']].mul([2,6]).max(axis=1,skipna=False)
            + 2*flags.paraplegia + 2*flags.renal_disease + 6*flags.aids)


def self_test(rules):
    a = pd.DataFrame({'subject_id':[1,1,1,1,2], 'hadm_id':[10,11,12,13,20],
        'admittime':pd.to_datetime(['2100-01-01','2100-02-01','2100-03-01','2100-02-15','2100-01-01']),
        'dischtime':pd.to_datetime(['2100-01-02','2100-02-02','2100-03-02','2100-03-01','2100-01-02'])})
    t = a.loc[a.hadm_id.isin([11,12]),KEYS+['admittime']].rename(columns={'admittime':'target_admittime'})
    l = prior_links(t,a)
    require(set(zip(l.hadm_id,l.prior_hadm_id))=={(11,10),(12,10),(12,11)},'History boundary test')
    c = pd.DataFrame({'subject_id':[1,1,1,1], 'hadm_id':[10,11,12,13], 'seq_num':[1]*4,
                      'icd_version':[9,10,10,10], 'icd_code':['4100','N185','C780','I500'],
                      'long_title':['test']*4,'code_valid':[True]*4})
    x=charlson_flags(attach_codes(l,c),rules).set_index('hadm_id')
    require(x.loc[11,'myocardial_infarct']==1 and x.loc[11,'renal_disease']==0,'ICD9 and earlier-target test')
    require(x.loc[12,'renal_disease']==1 and x.loc[12,'metastatic_solid_tumor']==0 and x.loc[12,'congestive_heart_failure']==0,'ICD10, current and overlapping admission test')
    require(score(x).tolist()==[1,3], 'Charlson burden test')
    z=x.copy(); z.loc[11,['diabetes_without_cc','diabetes_with_cc','mild_liver_disease','severe_liver_disease','malignant_cancer','metastatic_solid_tumor']]=1
    require(score(z).loc[11]==12,'Hierarchical score test')
    print('Synthetic per-target history, ICD and Charlson checks: PASS')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort-name',default='clinicrealm_200'); p.add_argument('--cutoff-hours',type=float,default=24)
    p.add_argument('--data-root',type=Path,default=Path('/data/mimiciv'))
    p.add_argument('--mimic-code',type=Path,default=Path.home()/'reference-repos/mimic-code')
    args=p.parse_args()
    rules, reference_hash=load_rules(args.mimic_code); self_test(rules)
    root=args.data_root; base=root/'raw_cohorts'/args.cohort_name/'history_v1'
    derived=root/'derived/temporal_clinical'/f'{args.cohort_name}_{args.cutoff_hours:g}h'
    target=derived/'history_integration_v1'; require(not target.exists(),f'Output exists: {target}')
    original=root/'cohorts'/f'{args.cohort_name}.parquet'; cohortpath=derived/'cohort.parquet'
    cohort=pd.read_parquet(cohortpath); orig=pd.read_parquet(original)
    require(len(keyset(cohort))==len(cohort) and keyset(cohort)==keyset(orig) and len(orig)==len(cohort),'Cohort mismatch')
    require(cohort.landmark_eligible.notna().all(),'Unknown landmark eligibility')
    eligible=cohort.loc[cohort.landmark_eligible,KEYS+['observation_start','prediction_time','icu_intime']].copy()
    require(eligible.prediction_time.sub(eligible.icu_intime).eq(pd.Timedelta(hours=args.cutoff_hours)).all(),'Landmark mismatch')
    hashes={str(f):digest(f) for f in [original,cohortpath,Path(__file__)]}; data={}; stats={}
    for table in ['admissions','diagnoses_icd','procedures_icd','patients']:
        folder=base/table; mp=folder/'manifest.json'; fp=folder/f'{table}.parquet'; m=json.loads(mp.read_text())
        require(m['mimic_version']=='3.1' and m['source_table'].endswith('.'+table) and not m['observation_cutoff_applied'] and m['extraction_strategy']=='target_and_prior_completed_admissions','Manifest semantics mismatch')
        require(m['cohort_sha256']==hashes[str(original)] and digest(fp)==m['output_sha256'],'Manifest checksum mismatch')
        d=pd.read_parquet(fp); keys=['subject_id'] if table=='patients' else KEYS
        require(len(d)==m['rows'] and len(keyset(d,keys))==m['distinct_linkage_keys'],'Manifest count mismatch')
        require(set(d.subject_id)<=set(orig.subject_id),'Unexpected subject')
        if table in ['admissions','patients']: require(not d.duplicated(keys).any(),'Duplicate encounter or patient')
        data[table]=d; stats[table]={'raw_rows':len(d),'distinct_linkage_keys':len(keyset(d,keys))}
        hashes.update({str(mp):digest(mp),str(fp):digest(fp)})
    a=data['admissions'].copy(); patients=data['patients']
    require(keyset(orig)<=keyset(a) and set(patients.subject_id)==set(orig.subject_id),'Missing target admissions or patients')
    for col in ['admittime','dischtime']: a[col]=pd.to_datetime(a[col],errors='raise')
    require(a.admittime.notna().all(),'Missing admission start')
    for name, dic in [('diagnoses_icd','d_icd_diagnoses'),('procedures_icd','d_icd_procedures')]:
        require(keyset(data[name])<=keyset(a),'ICD linkage outside extracted encounters')
        dp=root/'reference/v3.1/dictionaries'/f'{dic}.parquet'; hashes[str(dp)]=digest(dp)
        data[name]=normalize_codes(data[name],pd.read_parquet(dp)); stats[name]['dictionary_valid_rows']=int(data[name].code_valid.sum())
    # Only explicitly allowlisted admission/patient context enters this candidate view.
    all_targets=orig[KEYS].merge(a[KEYS+['admittime']],on=KEYS,validate='one_to_one').rename(columns={'admittime':'target_admittime'})
    all_links=prior_links(all_targets,a)
    require(keyset(a)==keyset(orig)|set(zip(all_links.subject_id,all_links.prior_hadm_id)),'Extracted encounter outside target/prior scope')
    t=eligible.merge(a[KEYS+['admittime','admission_type','admission_location']],on=KEYS,validate='one_to_one').rename(columns={'admittime':'target_admittime'})
    require(t.target_admittime.eq(t.observation_start).all(),'Observation start differs from hospital admission')
    context=t[KEYS+['target_admittime','admission_type','admission_location']].merge(patients[['subject_id','gender','anchor_age','anchor_year']],on='subject_id',validate='many_to_one')
    age=pd.to_numeric(context.anchor_age,errors='coerce')+context.target_admittime.dt.year-pd.to_numeric(context.anchor_year,errors='coerce')
    context['age_at_admission_candidate']=age.where(age.between(0,120))
    context['age_topcoded_anchor']=context.anchor_age.eq(91).fillna(False)
    context=context[KEYS+['admission_type','admission_location','gender','age_at_admission_candidate','age_topcoded_anchor']].copy()
    context['availability_evidence']='admission_context_assumed_not_timestamp_verified'; context['predictor_approved_strict']=False
    links=prior_links(t,a); dx=attach_codes(links,data['diagnoses_icd']); px=attach_codes(links,data['procedures_icd'],True)
    flags=charlson_flags(dx,rules); flags['historical_charlson_disease_only_proxy']=score(flags)
    # One row per eligible admission; no prior codes means unknown comorbidities, not disease-free.
    hist=t[KEYS].copy()
    counts=links.groupby(KEYS).size().rename('observed_prior_admissions').reset_index()
    hist=hist.merge(counts,on=KEYS,how='left',validate='one_to_one'); hist['observed_prior_admissions']=hist.observed_prior_admissions.fillna(0).astype(int)
    recency=links.assign(days=(links.target_admittime-links.prior_dischtime).dt.total_seconds()/86400).groupby(KEYS).days.min().rename('days_since_observed_prior_discharge').reset_index()
    hist=hist.merge(recency,on=KEYS,how='left',validate='one_to_one')
    for name, d, valid in [('diagnosis',dx,dx.code_valid),('procedure',px,px.code_valid & px.procedure_date_valid)]:
        g=d.loc[valid].drop_duplicates(KEYS+['icd_version','icd_code']).groupby(KEYS).size().rename(f'observed_distinct_prior_{name}_codes').reset_index()
        hist=hist.merge(g,on=KEYS,how='left',validate='one_to_one')
        c=f'observed_distinct_prior_{name}_codes'; hist[c]=hist[c].fillna(0).astype(int)
    hist=hist.merge(flags,on=KEYS,how='left',validate='one_to_one')
    for c in COMPONENTS: hist[c]=hist[c].astype('Int64')
    hist['availability_evidence']='prior_discharge_proxy_not_coding_timestamp'; hist['predictor_approved_strict']=False
    # Reuse PRE-E's strict completed procedure records, without recomputing/relaxing eligibility.
    fluid=derived/'fluid_rrt_v1'; fm=fluid/'summary.json'; fp=fluid/'procedureevents_strict.parquet'; m=json.loads(fm.read_text())
    require(m['input_sha256'][str(cohortpath)]==hashes[str(cohortpath)] and digest(fp)==m['output_sha256'][fp.name] and m['approved_predictors']==0,'Prior fluid release mismatch')
    hashes.update({str(fm):digest(fm),str(fp):digest(fp)})
    proc=pd.read_parquet(fp); require(len(proc)==m['sources']['procedureevents']['strict_rows'] and proc.eligible_strict.all() and keyset(proc)<=keyset(eligible),'Strict procedure input mismatch')
    q=proc[KEYS+['stay_id','itemid','label','category','starttime','endtime','storetime','statusdescription','fluid_source_record_id']].merge(eligible,on=KEYS,validate='many_to_one')
    require((q.starttime.ge(q.observation_start)&q.endtime.ge(q.starttime)&q.storetime.ge(q.endtime)&q.storetime.lt(q.prediction_time)).all(),'Procedure leakage')
    require(q.fluid_source_record_id.is_unique,'Duplicate procedure source identity')
    # Status and broad label screening are candidate safeguards, not clinical approval.
    q['status_verified_candidate']=q.statusdescription.astype('string').str.strip().str.lower().isin(STATUSES)
    q['potential_outcome_or_goals_of_care']=q.label.astype('string').str.contains(r'death|expired|discharg|autopsy|withdraw|comfort|resuscitation|\bdnr\b|\bdni\b|code status|organ donor',case=False,regex=True,na=True)
    q['procedure_candidate']=q.status_verified_candidate & ~q.potential_outcome_or_goals_of_care
    q['duration_minutes']=(q.endtime-q.starttime).dt.total_seconds()/60
    q['predictor_approved_strict']=False
    pc=q.loc[q.procedure_candidate,KEYS+['stay_id','itemid','label','category','starttime','endtime','storetime','duration_minutes','fluid_source_record_id','predictor_approved_strict']].copy()
    pc['source_table']='procedureevents'
    current=eligible[KEYS].copy()
    for col, g in [('observed_strict_completed_procedure_rows',q),('observed_screened_procedure_candidate_rows',pc)]:
        c=g.groupby(KEYS).size().rename(col).reset_index()
        current=current.merge(c,on=KEYS,how='left',validate='one_to_one'); current[col]=current[col].fillna(0).astype(int)
    current['predictor_approved_strict']=False
    # Keep code evidence separate from general feature context and from strict procedure candidates.
    frames={'admission_context_candidates':context,'historical_proxy_features':hist,'prior_encounter_links':links,
            'prior_diagnosis_evidence':dx,'prior_procedure_evidence':px,'current_icu_procedure_audit':q,'current_icu_procedure_candidates':pc,
            'current_procedure_coverage':current}
    for name in ['admission_context_candidates','historical_proxy_features','current_procedure_coverage']:
        require(len(frames[name])==len(eligible) and keyset(frames[name])==keyset(eligible),'Admission feature coverage')
    forbidden={'deathtime','dod','hospital_expire_flag','discharge_location','mortality','outcome','anchor_year_group'}
    for name,d in frames.items():
        require(not forbidden.intersection(d.columns),f'Forbidden predictor fields in {name}')
        require(not d.predictor_approved_strict.any(),f'Unexpected approval: {name}')
    # Audit summaries contain aggregate counts only.
    inv=pc.groupby(['itemid','label','category'],dropna=False).size().rename('events').reset_index()
    summary={'release':'history_integration_v1','eligible_admissions':len(eligible),'sources':stats,
             'target_admissions':len(orig),'historical_encounters_unique':len(set(zip(links.subject_id,links.prior_hadm_id))),
             'prior_encounter_links':len(links),'admissions_with_prior_encounters':int(hist.observed_prior_admissions.gt(0).sum()),
             'admissions_with_valid_prior_diagnoses':int(hist.observed_distinct_prior_diagnosis_codes.gt(0).sum()),
             'admissions_with_valid_prior_procedures':int(hist.observed_distinct_prior_procedure_codes.gt(0).sum()),
             'historical_charlson_proxy_available':int(hist.historical_charlson_disease_only_proxy.notna().sum()),
             'prior_diagnosis_evidence_rows':len(dx),'prior_procedure_evidence_rows':len(px),
             'prior_procedure_invalid_date_rows':int((~px.procedure_date_valid).sum()),
             'age_candidate_available':int(context.age_at_admission_candidate.notna().sum()),
             'historical_component_positive_admissions':{c:int(hist[c].eq(1).sum()) for c in COMPONENTS},
             'current_icu_strict_procedures':len(q),'current_icu_procedure_candidates':len(pc),
             'current_icu_procedure_candidate_admissions':len(keyset(pc)),
             'current_icu_procedure_status_unverified':int((~q.status_verified_candidate).sum()),
             'current_icu_procedure_potential_outcome_or_goals_of_care':int(q.potential_outcome_or_goals_of_care.sum()),
             'current_target_icd_diagnosis_rows_excluded':len(data['diagnoses_icd'].merge(orig[KEYS],on=KEYS)),
             'current_target_icd_procedure_rows_excluded':len(data['procedures_icd'].merge(orig[KEYS],on=KEYS)),
             'approved_predictors':0,'reference_commit':COMMIT,'reference_path':CHARLSON_PATH,'reference_sha256':reference_hash,
             'input_sha256':hashes,'limitations':['Historical ICD coding availability is a prior-discharge proxy, never strict evidence.',
             'Disease-only historical Charlson candidate; no age component; no prior codes means unknown.',
             'Observed history is limited to captured MIMIC encounters, not lifetime disease absence.',
             'Admission context availability is assumed, not timestamp verified; anchor age is deidentified.',
             'Completed ICU procedures only; status and label screening are provisional, not final leakage approval.',
             'Current admission retrospective ICD codes excluded per target; other target admissions may qualify as prior history only for later encounters.']}
    with tempfile.TemporaryDirectory(prefix='.history_',dir=derived) as tmp:
        stage=Path(tmp)/'release'; stage.mkdir()
        import pyarrow.parquet as pq
        for name,d in frames.items():
            f=stage/f'{name}.parquet'; d.to_parquet(f,index=False); require(pq.ParquetFile(f).metadata.num_rows==len(d),'Parquet row count mismatch')
        inv.to_csv(stage/'current_procedure_inventory.csv',index=False)
        summary['output_sha256']={f.name:digest(f) for f in sorted(stage.iterdir())}
        (stage/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        require(not target.exists(),'Output already exists'); stage.rename(target)
    print(json.dumps(summary,indent=2)); print('Saved:',target); print('PRE-F.2 history integration: PASS')

if __name__=='__main__': main()
