"""PRE-G.2: conservative medication exposure candidates, never predictor approval."""
import argparse, hashlib, json, re, tempfile, subprocess, inspect
from pathlib import Path
import pandas as pd
from clinical_llm_conformal.event_eligibility import classify_events, SourcePolicy
from clinical_llm_conformal.interval_eligibility import classify_completed

KEY=['subject_id','hadm_id']; EKEY=['subject_id','emar_id','emar_seq']
# Explicit generic-name/brand tokens; not an exhaustive drug ontology.
GROUPS={
 'vasopressors':'norepinephrine|noradrenaline|levophed|vasopressin|phenylephrine|epinephrine|adrenaline|dopamine',
 'inotropes':'dobutamine|milrinone',
 'sedatives':'propofol|dexmedetomidine|precedex|midazolam|lorazepam|diazepam|ketamine',
 'analgesics':'fentanyl|morphine|hydromorphone|dilaudid|oxycodone|acetaminophen|hydrocodone|methadone|tramadol|remifentanil',
 'antimicrobials':'vancomycin|piperacillin|tazobactam|zosyn|cefepime|ceftriaxone|cefazolin|ceftazidime|meropenem|ertapenem|imipenem|metronidazole|ciprofloxacin|levofloxacin|azithromycin|doxycycline|ampicillin|amoxicillin|gentamicin|tobramycin|linezolid|daptomycin|fluconazole|micafungin|acyclovir|clindamycin|sulfamethoxazole|trimethoprim|oseltamivir',
 'anticoagulation':'heparin|enoxaparin|lovenox|warfarin|apixaban|rivaroxaban|argatroban|bivalirudin|fondaparinux|dabigatran',
 'glycemic_control':'insulin|metformin|glargine|lispro|aspart|glipizide|glyburide',
 'diuretics':'furosemide|lasix|bumetanide|torsemide|chlorothiazide|hydrochlorothiazide|metolazone|spironolactone',
 'corticosteroids':'hydrocortisone|methylprednisolone|prednisone|prednisolone|dexamethasone',
 'cardiovascular':'metoprolol|labetalol|esmolol|carvedilol|atenolol|amiodarone|diltiazem|verapamil|digoxin|nicardipine|nitroglycerin|hydralazine|amlodipine|lisinopril|losartan|clonidine|aspirin|clopidogrel|atorvastatin',
 'respiratory':'albuterol|salbutamol|ipratropium|levalbuterol|budesonide|fluticasone|tiotropium',
 'neurological':'levetiracetam|phenytoin|fosphenytoin|valproate|gabapentin|haloperidol|quetiapine',
 'gastrointestinal':'pantoprazole|omeprazole|famotidine|lansoprazole|ondansetron|metoclopramide|lactulose',
 'electrolytes':'potassium chloride|magnesium sulfate|calcium gluconate|calcium chloride|sodium bicarbonate|potassium phosphate|sodium phosphate',
 'neuromuscular_blockade':'cisatracurium|rocuronium|vecuronium|succinylcholine'}
ALIASES={'levophed':'norepinephrine','noradrenaline':'norepinephrine','adrenaline':'epinephrine','precedex':'dexmedetomidine','dilaudid':'hydromorphone','lasix':'furosemide','lovenox':'enoxaparin','salbutamol':'albuterol','zosyn':'piperacillin_tazobactam'}
PAT={g:re.compile(r'(?<![a-z0-9])(?:'+p+r')(?![a-z0-9])') for g,p in GROUPS.items()}
# Avoid interpreting line flushes/locks as systemic anticoagulation.
EXCLUDE=re.compile(r'\b(?:flush|lock|irrigation|test dose|placebo)\b')
GIVEN={'administered','applied'}; COMPLETE={'finishedrunning','stopped','changed','paused'}

def require(x,msg):
    if not bool(x): raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def keys(d,k=KEY):
    require(not d[k].isna().any().any(),'Null linkage key')
    return set(d[k].itertuples(index=False,name=None))
def norm(s): return s.astype('string').fillna('').str.strip().str.lower()
def classify_name(x):
    s=str(x).lower(); s=re.sub(r'[^a-z0-9]+',' ',s)
    if EXCLUDE.search(s): return ('excluded_context','')
    hits=[(g,m.group()) for g,p in PAT.items() for m in p.finditer(s)]
    gs={g for g,_ in hits}; drugs={ALIASES.get(v,v) for _,v in hits}
    if drugs=={'piperacillin','tazobactam'}: drugs={'piperacillin_tazobactam'}
    if len(gs)!=1 or len(drugs)!=1: return ('ambiguous' if hits else 'unmapped','')
    return (next(iter(gs)),next(iter(drugs)))
def tag(d,col):
    d=d.copy(); lookup={x:classify_name(x) for x in norm(d[col]).unique()}; pairs=norm(d[col]).map(lookup)
    d['medication_group']=[x[0] for x in pairs]; d['medication_identity']=[x[1] for x in pairs]; return d

def selftest():
    require(classify_name('Norepinephrine 4 mg')==('vasopressors','norepinephrine'),'Name')
    require(classify_name('heparin flush')[0]=='excluded_context','Flush')
    require(classify_name('insulin + fentanyl')[0]=='ambiguous','Ambiguity')
    require(classify_name('piperacillin-tazobactam')[1]=='piperacillin_tazobactam','Combination')
    t=pd.Timestamp('2200-01-01'); c=pd.DataFrame({'subject_id':[1],'hadm_id':[2],'observation_start':[t],'prediction_time':[t+pd.Timedelta(hours=24)],'landmark_eligible':[True]})
    e=pd.DataFrame({'subject_id':[1,1,1],'hadm_id':[2,2,2],'charttime':[t,t,t],'storetime':[t,t+pd.Timedelta(hours=24),t-pd.Timedelta(seconds=1)]})
    a=classify_events(e,c,policy=SourcePolicy('emar','charttime','storetime','documentation_timestamp'))
    require(a.eligible_strict.tolist()==[True,False,False],'Cutoff')
    print('Synthetic medication identity and temporal checks: PASS')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--cohort-name',default='clinicrealm_200'); p.add_argument('--cutoff-hours',type=float,default=24); p.add_argument('--root',type=Path,default=Path('/data/mimiciv')); p.add_argument('--self-test',action='store_true'); a=p.parse_args(); selftest()
    if a.self_test:return
    require(re.fullmatch(r'[A-Za-z0-9_-]+',a.cohort_name) and 0<a.cutoff_hours<10000,'Invalid arguments')
    root=a.root
    if root.resolve().is_relative_to(Path('/data')):
        mount=subprocess.check_output(['findmnt','-rn','-M','/data','-o','UUID,OPTIONS'],text=True).strip().split(maxsplit=1)
        require(len(mount)==2 and mount[0]=='9dbd1d4e-62da-42ed-bf34-4eecf71da5cd' and 'rw' in mount[1].split(',') and not set(mount[1].split(',')) & {'emergency_ro','shutdown'},'Unexpected or unhealthy SSD mount')
    raw=root/'raw_cohorts'/a.cohort_name; derived=root/'derived/temporal_clinical'/f'{a.cohort_name}_{a.cutoff_hours:g}h'; out=derived/'medication_integration_v1'; require(not out.exists(),'Output exists; preserve previous release')
    hashes={str(Path(inspect.getfile(f))):sha(Path(inspect.getfile(f))) for f in [classify_events,classify_completed]}
    def read(path,expected=None):
        h=sha(path); require(expected is None or h==expected,f'Checksum mismatch: {path}'); hashes[str(path)]=h; return pd.read_parquet(path)
    def manifest(path): hashes[str(path)]=sha(path); return json.loads(path.read_text())
    orig=root/'cohorts'/f'{a.cohort_name}.parquet'; targets=read(orig); cohort=read(derived/'cohort.parquet'); allowed=keys(targets); require(keys(cohort)==allowed and len(cohort)==len(allowed),'Cohort mismatch'); eligible=cohort.loc[cohort.landmark_eligible.eq(True),KEY+['observation_start','prediction_time']].copy()
    def acquire(name,folder):
        m=manifest(folder/'manifest.json'); require(m['cohort_sha256']==hashes[str(orig)] and m['observation_cutoff_applied'] is False and m['source_table'].endswith('.'+name),'Manifest mismatch'); d=read(folder/f'{name}.parquet',m['output_sha256']); require(len(d)==m['rows'],'Row count mismatch');
        if name!='emar_detail':require(keys(d)<=allowed,'Outside cohort')
        return d
    frames={n:acquire(n,raw/'medications_v1'/n) for n in ['prescriptions','pharmacy','emar','emar_detail']}; inp=acquire('inputevents',raw/'inputevents')
    e=frames['emar']; det=frames['emar_detail']; require(len(keys(e,EKEY))==len(e) and keys(det,EKEY)<=keys(e,EKEY),'Invalid detail linkage')
    dic=read(root/'reference/v3.1/dictionaries/d_items.parquet'); require(not dic.itemid.duplicated().any(),'Duplicate dictionary items'); inp=inp.merge(dic[['itemid','label','linksto']],on='itemid',how='left',validate='many_to_one'); require(inp.linksto.eq('inputevents').all(),'Input dictionary mismatch')
    # Parent eMAR only: detail fields lack independent availability timestamps.
    ea=tag(classify_events(e,cohort,policy=SourcePolicy('emar','charttime','storetime','documentation_timestamp')),'medication'); ea['administration_candidate']=ea.eligible_strict & norm(ea.event_txt).isin(GIVEN) & ea.medication_group.isin(GROUPS)
    ia=tag(classify_completed(inp,cohort,'inputevents'),'label'); ia['administration_candidate']=ia.eligible_strict & norm(ia.statusdescription).isin(COMPLETE) & ia.medication_group.isin(GROUPS) & pd.to_numeric(ia.amount,errors='coerce').gt(0)
    # Initiation documentation is a separate proxy, not proof of active therapy at cutoff.
    start=pd.to_datetime(ia.starttime,errors='coerce'); store=pd.to_datetime(ia.storetime,errors='coerce')
    ia['initiation_proxy_candidate']=(ia.landmark_eligible.eq(True)&start.ge(ia.observation_start)&start.le(store)&store.lt(ia.prediction_time)&ia.medication_group.isin(GROUPS)&~norm(ia.statusdescription).eq('rewritten')&~ia.administration_candidate)
    # Orders: only pharmacy entry timestamp, never use planned stop as actual exposure.
    ph=frames['pharmacy']; ph=tag(ph,'medication') if 'medication' in ph else ph.assign(medication_group='unmapped',medication_identity='')
    ph=classify_events(ph,cohort,policy=SourcePolicy('pharmacy','entertime','entertime','order_timestamp')) if 'entertime' in ph else ph.assign(eligible_strict=False)
    rx=tag(frames['prescriptions'],'drug'); rx['eligible_strict']=False
    # Diagnostic linkage only, no multiplication or borrowing of later fields.
    pk=KEY+['pharmacy_id']; phkeys=set(ph.loc[ph.pharmacy_id.notna(),pk].itertuples(index=False,name=None)); rx['pharmacy_link_present']=[k in phkeys for k in rx[pk].itertuples(index=False,name=None)]
    # Strict evidence is deliberately small allowlisted projection: no final amounts, doses, statuses or future metadata.
    cols=KEY+['medication_group','medication_identity','event_time','available_time','source_table']; evidence=pd.concat([ea.loc[ea.administration_candidate,cols],ia.loc[ia.administration_candidate,cols]],ignore_index=True); require(evidence.available_time.ge(evidence.event_time).all(),'Availability ordering')
    proxy=ia.loc[ia.initiation_proxy_candidate,KEY+['medication_group','medication_identity','starttime','storetime']].copy(); proxy['availability_evidence']='initiation_documentation_proxy_not_confirmed_administration'
    # Boolean group exposure union avoids double-counting source rows; no pooled counts/dose totals.
    rows=[]
    for r in eligible.itertuples(index=False):
        ev=evidence.loc[(evidence.subject_id==r.subject_id)&(evidence.hadm_id==r.hadm_id)]
        require(ev.available_time.lt(r.prediction_time).all() and ev.event_time.ge(r.observation_start).all(),'Evidence leakage')
        for w in ['6h','12h','24h','full']:
            lo=r.observation_start if w=='full' else max(r.observation_start,r.prediction_time-pd.Timedelta(hours=int(w[:-1])))
            v=ev.loc[ev.event_time.ge(lo)]; row={'subject_id':r.subject_id,'hadm_id':r.hadm_id,'window':w,'medication_evidence_present':bool(len(v))}
            for g in GROUPS: row['exposure_'+g]=True if v.medication_group.eq(g).any() else None
            rows.append(row)
    feat=pd.DataFrame(rows); require(len(feat)==4*len(eligible) and not feat.duplicated(KEY+['window']).any(),'Feature coverage')
    for g in GROUPS:feat['exposure_'+g]=feat['exposure_'+g].astype('boolean')
    for d in [ea,ia,ph,rx,evidence,proxy,feat]:d['predictor_approved_strict']=False
    summary={'release':'medication_integration_v1','eligible_admissions':len(eligible),'raw_rows':{**{n:len(d) for n,d in frames.items()},'inputevents':len(inp)},'strict_emar_temporal':int(ea.eligible_strict.sum()),'strict_input_completed_temporal':int(ia.eligible_strict.sum()),'emar_administration_candidates':int(ea.administration_candidate.sum()),'input_administration_candidates':int(ia.administration_candidate.sum()),'input_initiation_proxy_candidates':len(proxy),'pharmacy_order_timestamp_candidates':int(ph.eligible_strict.sum()),'prescription_pharmacy_links':int(rx.pharmacy_link_present.sum()),'feature_rows':len(feat),'emar_parents_with_details':len(keys(det,EKEY)),'emar_detail_component_rows':int(det.parent_field_ordinal.notna().sum()),'strict_emar_unmapped_or_ambiguous':int((ea.eligible_strict & ~ea.medication_group.isin(GROUPS)).sum()),'strict_input_unmapped_or_ambiguous':int((ia.eligible_strict & ~ia.medication_group.isin(GROUPS)).sum()),'coverage_by_window':{w:{'any_exposure':int(v.medication_evidence_present.sum()),**{g:int(v['exposure_'+g].sum()) for g in GROUPS}} for w,v in feat.groupby('window')},'approved_predictors':0,'input_sha256':hashes,'code_sha256':sha(Path(__file__)),'limitations':['Provisional name allowlist, not exhaustive drug classification.','Strict exposure uses parent eMAR and completed input intervals only. Ongoing initiation proxy separate, never confirmed active at cutoff.','No pooled counts or doses; group-level Boolean union avoids duplicate source counting.','No independently timed eMAR detail, dose normalization deferred.','Raw audit tables contain retrospective fields; not predictor inputs. Pharmacy orders separate from exposure. Absence of positive evidence is unknown.']}
    with tempfile.TemporaryDirectory(prefix='.medication_',dir=derived) as tmp:
        t=Path(tmp); outputs={'emar_audit':ea,'inputevents_audit':ia,'pharmacy_audit':ph,'prescriptions_audit':rx,'strict_medication_evidence':evidence,'initiation_proxy_evidence':proxy,'admission_medication_features':feat}
        for name,d in outputs.items():
            path=t/f'{name}.parquet'; d.to_parquet(path,index=False); require(len(pd.read_parquet(path))==len(d),'Output row mismatch')
        summary['output_sha256']={x.name:sha(x) for x in t.glob('*.parquet')}; (t/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); require(not out.exists(),'Output exists'); t.rename(out)
    print(json.dumps(summary,indent=2)); print('Saved:',out); print('PRE-G.2 medication integration: PASS')
if __name__=='__main__': main()
