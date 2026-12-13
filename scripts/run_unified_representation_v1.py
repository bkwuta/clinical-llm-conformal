"""PRE-I: build screened, local-only candidate records from validated releases."""
import argparse, hashlib, json, re, tempfile, subprocess
from pathlib import Path
from collections import Counter
import pandas as pd
import yaml
from clinical_llm_conformal.unified_representation import render,number,fmt,safe_token,selftest

KEY=['subject_id','hadm_id']
BAD=re.compile(r'death|expired|discharg|autopsy|withdraw|comfort|resuscitation|\bdnr\b|\bdni\b|code status|organ donor|hospice|palliative',re.I)
# Exact item-specific vocabularies; no substring matching, no raw text rendering.
VOCAB={**{i:['clear','diminished','absent','crackles','rales','rhonchi','wheezes','coarse','fine crackles','coarse crackles'] for i in [223986,223987,223988,223989]},224004:['present','absent','hypoactive','hyperactive','normal'],224027:['warm','cool','cold','hot'],224026:['intact','not intact'],224028:['pink','pale','cyanotic','flushed','mottled','jaundiced']}
FLUID=['recorded_selected_intake_ml','recorded_selected_output_ml','recorded_partial_net_ml','recorded_urine_ml','recorded_other_output_ml','rrt_completed_interval_minutes']
COMPONENTS='myocardial_infarct congestive_heart_failure peripheral_vascular_disease cerebrovascular_disease dementia chronic_pulmonary_disease rheumatic_disease peptic_ulcer_disease mild_liver_disease diabetes_without_cc diabetes_with_cc paraplegia renal_disease malignant_cancer severe_liver_disease metastatic_solid_tumor aids'.split()
MED='vasopressors inotropes sedatives analgesics antimicrobials anticoagulation glycemic_control diuretics corticosteroids cardiovascular respiratory neurological gastrointestinal electrolytes neuromuscular_blockade'.split()

def require(x,msg):
    if not x: raise ValueError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def keyset(d): return set(d[KEY].itertuples(index=False,name=None))
def temporal(d,c,event,avail):
    t=d[KEY+[event,avail]].merge(c,on=KEY,validate='many_to_one',how='left')
    require(t[event].notna().all() and t[avail].notna().all() and (t[event]>=t.observation_start).all() and (t[avail]>=t[event]).all() and (t[avail]<t.prediction_time).all(),'Temporal evidence violation')
def group(b,f):
    if b=='cardiovascular': return 'hemodynamics',f
    if b=='renal_fluid': return ('procedures_support' if f=='rrt_measurement' else 'fluid_status'),('rrt' if f=='rrt_measurement' else f)
    if b=='circulatory_support': return 'procedures_support',f
    if b=='care_support': return 'procedures_support',f
    if b=='neurological' and f=='sedation': return 'pain_sedation',f
    if b in ('skin_assessment','functional_status'): return 'skin_functional',f
    if b=='vital_signs': return ('temperature' if f=='temperature' else 'hemodynamics',f)
    if b=='laboratory':
        for name,fs in {'renal_function':'creatinine bun renal_function urine_chemistry urinalysis urine_microscopy','electrolytes':'sodium potassium chloride magnesium calcium phosphate','acid_base':'ph bicarbonate anion_gap base_excess calculated_total_co2 pco2','temperature':'temperature','respiratory':'po2 oxygen oxygen_saturation o2_flow required_o2 peep alveolar_arterial_gradient blood_gas_context','metabolic':'glucose lactate glycemic_control','hematology':'hemoglobin hematocrit platelet_count white_blood_cells pt ptt inr_pt red_blood_cells rdw red_cell_distribution rbc_morphology platelet_morphology'}.items():
            if f in fs.split(): return name,f
    return b,f

def main():
    selftest(); print('Synthetic renderer checks: PASS')
    p=argparse.ArgumentParser(); p.add_argument('--cohort-name',default='clinicrealm_200'); p.add_argument('--cutoff-hours',type=int,default=24); p.add_argument('--data-root',type=Path,default=Path('/data/mimiciv')); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: return
    require(re.fullmatch(r'[A-Za-z0-9_-]+',a.cohort_name) is not None and a.cutoff_hours>0,'Invalid arguments')
    if a.data_root.resolve().is_relative_to(Path('/data')):
        mount=subprocess.check_output(['findmnt','-rn','-M','/data','-o','UUID,OPTIONS'],text=True).strip().split(maxsplit=1)
        require(len(mount)==2 and mount[0]=='9dbd1d4e-62da-42ed-bf34-4eecf71da5cd' and 'rw' in mount[1].split(',') and not set(mount[1].split(',')) & {'emergency_ro','shutdown'},'Unexpected or unhealthy SSD mount')
    base=a.data_root/'derived/temporal_clinical'/f'{a.cohort_name}_{a.cutoff_hours}h'; cp=base/'cohort.parquet'; ch=sha(cp); hashes={str(cp):ch}; cohort=pd.read_parquet(cp); c=cohort.loc[cohort.landmark_eligible,KEY+['observation_start','prediction_time']].copy(); require(len(c)>0 and not c[KEY].isna().any().any() and not c.duplicated(KEY).any() and c.observation_start.lt(c.prediction_time).all(),'Invalid eligible cohort'); ks=keyset(c)
    output=base/'unified_representation_v1'; require(not output.exists(),'Output already exists')
    def load(folder,name):
        sp=folder/'summary.json'; m=json.loads(sp.read_text()); fp=folder/name
        ih=m.get('input_sha256',{}); require(ih.get(str(cp))==ch,'Cohort checksum mismatch '+str(folder)); require(m['approved_predictors']==0,'Unexpected approval'); require(sha(fp)==m['output_sha256'][name],'Checksum mismatch '+name); hashes[str(sp)]=sha(sp); hashes[str(fp)]=sha(fp); d=pd.read_parquet(fp); require(keyset(d)<=ks,'Unexpected admission'); require('predictor_approved_strict' not in d or d.predictor_approved_strict.eq(False).all(),'Unexpected approved rows'); return d
    chart=base/'canonical_measurements/chart_integration_v1'; fluid=base/'fluid_rrt_v1'; history=base/'history_integration_v1'; meds=base/'medication_integration_v1'
    m=load(chart,'strict_reconciled.parquet'); require(m.eligible_strict.all() and m.source_record_id.is_unique,'Not strict reconciled'); temporal(m,c,'event_time','available_time')
    f=load(fluid,'admission_fluid_features.parquet'); h=load(history,'historical_proxy_features.parquet'); ctx=load(history,'admission_context_candidates.parquet'); pr=load(history,'current_icu_procedure_candidates.parquet'); me=load(meds,'strict_medication_evidence.parquet'); proxy=load(meds,'initiation_proxy_evidence.parquet'); temporal(pr,c,'endtime','storetime'); temporal(me,c,'event_time','available_time'); temporal(proxy,c,'starttime','storetime')
    for d in [h,ctx]: require(keyset(d)==ks and not d.duplicated(KEY).any(),'Admission table mismatch')
    require(len(f)==4*len(c) and not f.duplicated(KEY+['window']).any() and set(f.window)=={'6h','12h','24h','full'},'Fluid window mismatch')
    cfg=Path('configs/clinical_features_chart_v1.yaml'); grp=Path('configs/clinical_groups_chart_v1.yaml'); cm=json.loads((chart/'summary.json').read_text());
    for path in [cfg,grp]:
        require(cm['config_and_code_sha256'].get(str(path.resolve()))==sha(path),'Catalog checksum mismatch'); hashes[str(path)]=sha(path)
    features=yaml.safe_load(cfg.read_text())['features']; groups=yaml.safe_load(grp.read_text())['feature_groups']; require(set(features)==set(groups),'Catalog group mismatch')
    rec={k:{'subject_id':int(k[0]),'hadm_id':int(k[1]),'blocks':[]} for k in sorted(ks)}; stats=Counter(); provenance=[]
    def add(k,layer,broad,fine,text,source,ids=None):
        block_id=f'b{len(rec[k]["blocks"]):05d}'
        rec[k]['blocks'].append(dict(block_id=block_id,layer=layer,broad=broad,fine=fine,text=text,source=source)); stats[layer]+=1
        if ids is not None: provenance.extend(dict(subject_id=int(k[0]),hadm_id=int(k[1]),block_id=block_id,broad=broad,fine=fine,source=source,source_record_id=str(i)) for i in ids)
    # Strict candidate values only; no clinical text, comments or raw numeric encodings.
    ok=m.numeric_candidate_available.fillna(False)&m.mapping_status.eq('candidate')&~m.flag_value_review.fillna(True)&m.normalization_status.isin(['normalized','normalized_label_unit','recorded_score_preserved'])
    ok &= ~m.raw_value.astype('string').str.strip().str.match(r'^[<>≤≥]',na=False)
    ok &= ~m.feature_id.map(lambda x: x not in features or BAD.search(features[x]['display_name']) is not None)
    n=m.loc[ok].copy(); n=n.loc[n.normalized_numeric_value.map(lambda x:number(x) is not None)]
    n=n.loc[~n.feature_id.map(lambda x: features[x].get('semantic_class')=='charted_history' or groups[x]['broad_group']=='charted_history')]
    # Keep measurement method, specimen and unit separate. Do not pool scores with continuous measurements.
    n['method_key']=n.measurement_method.fillna('unspecified'); n['specimen_key']=n.specimen_fluid.fillna('unspecified'); n['unit_key']=n.canonical_unit.fillna(''); n['score_key']=n.normalization_status.eq('recorded_score_preserved')
    n=n.loc[n.unit_key.ne('')]
    for (s,a,fid,method,specimen,unit,score),d in n.groupby(KEY+['feature_id','method_key','specimen_key','unit_key','score_key'],sort=True):
        if not all(safe_token(str(x)) for x in [method,specimen,unit]): continue
        k=(s,a); b,fg=group(**{'b':groups[fid]['broad_group'],'f':groups[fid]['fine_group']}); d=d.sort_values(['event_time','available_time','source_record_id']); v=d.normalized_numeric_value.astype(float); latest=v.iloc[-1]; age=(c.loc[(c.subject_id==s)&(c.hadm_id==a),'prediction_time'].iloc[0]-d.event_time.iloc[-1]).total_seconds()/3600
        text=f"{features[fid]['display_name']} ({method}; {specimen}): latest {'recorded score ' if score else ''}{fmt(latest)} {unit}, {fmt(age)} h before landmark"
        if len(v)>1 and not score: text+=f"; first {fmt(v.iloc[0])}, min {fmt(v.min())}, max {fmt(v.max())}, median {fmt(v.median())}"
        text+=f"; recorded observations {len(v)}"
        add(k,'strict',b,fg,text,'measurement',d.source_record_id)
    # Controlled text only; raw text never copied. Exact allowlist matches with no numeric encoding.
    tx=m.loc[m.source_table.eq('chartevents')&m.itemid.isin(VOCAB)&m.mapping_status.eq('candidate')&m.raw_numeric_value.isna()&~m.flag_value_review.fillna(True)].copy()
    tx['token']=tx.normalized_text_value.astype('string').str.strip().str.lower(); tx=tx.loc[[v in VOCAB[int(i)] if isinstance(v,str) else False for i,v in zip(tx.itemid,tx.token)]]
    for (s,a,fid),d in tx.groupby(KEY+['feature_id']):
        r=d.sort_values(['event_time','available_time','source_record_id']).iloc[-1]; b,fg=group(groups[fid]['broad_group'],groups[fid]['fine_group']); add((s,a),'strict',b,fg,f"{features[fid]['display_name']}: {r.token}",'measurement',[r.source_record_id])
    for r in f.itertuples(index=False):
        k=(r.subject_id,r.hadm_id)
        for col in FLUID:
            v=number(getattr(r,col));
            if v is not None: add(k,'strict','procedures_support' if col.startswith('rrt') else 'fluid_status', 'rrt' if col.startswith('rrt') else 'recorded_balance',f'{r.window}: {col.replace("_"," ")} {fmt(v)}','fluid')
    for (s,a,g),d in me.groupby(KEY+['medication_group']):
        require(g in MED,'Unknown medication group'); names=sorted({x.replace('_',' ') for x in d.medication_identity if isinstance(x,str) and re.fullmatch(r'[a-z_ ]+',x)})
        if names: add((s,a),'strict','medications',g,'Documented administration: '+', '.join(names),'medication')
    for (s,a,g),d in proxy.groupby(KEY+['medication_group']):
        require(g in MED,'Unknown proxy group'); add((s,a),'initiation_proxy','medications',g,f'Initiation documentation proxy: {g.replace("_"," ")}; active treatment not established','medication_proxy')
    for r in f.itertuples(index=False):
        if r.window=='full' and (r.rrt_completed_procedure_rows>0 or r.rrt_chart_evidence_rows>0):
            add((r.subject_id,r.hadm_id),'strict','procedures_support','rrt','Recorded renal replacement therapy-related observation or completed procedure (not proof of active treatment)','fluid')
    for (s,a,item),d in pr.groupby(KEY+['itemid']):
        label=str(d.label.iloc[0]);
        if safe_token(label) and not BAD.search(label): add((s,a),'strict','procedures_support','rrt' if re.search(r'dialysis|crrt|cvvh|scuf',label,re.I) else 'completed_procedures',f'Completed procedure documented: {label}','procedure')
    for r in ctx.itertuples(index=False):
        k=(r.subject_id,r.hadm_id); v=number(r.age_at_admission_candidate)
        if v is not None: add(k,'context','demographics_admission','demographics',f'Approximate admission age: {fmt(v)} years (deidentified)','context')
        if isinstance(r.gender,str) and r.gender in ('M','F'): add(k,'context','demographics_admission','demographics',f'Recorded sex: {r.gender}','context')
        # admission type/location are structured source fields; conservative character and label screening.
        for col in ('admission_type','admission_location'):
            v=getattr(r,col)
            if safe_token(v) and not BAD.search(v): add(k,'context','demographics_admission','admission_context',f'{col.replace("_"," ")}: {v}','context')
    for r in h.itertuples(index=False):
        k=(r.subject_id,r.hadm_id)
        for col in COMPONENTS:
            if number(getattr(r,col))==1: add(k,'history_proxy','medical_history','historical_comorbidity',f'Prior coded history (availability proxy): {col.replace("_"," ")}','history')
        if (number(r.observed_prior_admissions) or 0)>0: add(k,'history_proxy','medical_history','prior_encounters',f'Observed prior admissions: {r.observed_prior_admissions}','history')
    # No patient IDs in rendered prompt body; identifiers remain in private file envelope.
    coverage=Counter(); group_inventory=Counter(); lengths={v:[] for v in ['strict','baseline','expanded']}
    for k,r in rec.items():
        r['blocks'].sort(key=lambda b:(b['layer'],b['broad'],b['fine'],b['text']))
        for view in lengths:
            text=render(r,view); lengths[view].append(len(text)); require(str(k[0]) not in text and str(k[1]) not in text,'Identifier collision in rendered text')
            allowed={'strict':{'strict'},'baseline':{'strict','context'},'expanded':{'strict','context','history_proxy','initiation_proxy'}}[view]
            for b,g in {(b['broad'],b['fine']) for b in r['blocks'] if b['layer'] in allowed}: group_inventory[(view,b,g)]+=1
        for g in {b['broad'] for b in r['blocks'] if b['layer']=='strict'}: coverage[g]+=1
        require(render(r,retain=set())=='','Empty perturbation leaked')
    for r in rec.values():
        broad={b['broad'] for b in r['blocks'] if b['layer']=='strict'}
        fine={b['broad']+'/'+b['fine'] for b in r['blocks'] if b['layer']=='strict'}
        require(render(r,retain=broad)==render(r) and render(r,retain=fine,granularity='fine')==render(r,granularity='fine'),'Retain-all invariant')
    hashes[str(Path(__file__))]=sha(Path(__file__)); import clinical_llm_conformal.unified_representation as mod; hashes[mod.__file__]=sha(Path(mod.__file__))
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        stage=Path(tmp)/'release'; stage.mkdir(mode=0o700);
        with (stage/'patient_records.jsonl').open('w') as stream:
            for r in rec.values(): stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
        pd.DataFrame(provenance,columns=KEY+['block_id','broad','fine','source','source_record_id']).to_parquet(stage/'measurement_summary_lineage.parquet',index=False)
        pd.DataFrame([(v,b,g,n) for (v,b,g),n in sorted(group_inventory.items())],columns=['view','broad_group','fine_group','admissions']).to_csv(stage/'group_coverage.csv',index=False)
        summary=dict(release='unified_representation_v1',eligible_admissions=len(c),records=len(rec),numeric_measurement_rows_screened=len(n),measurement_lineage_rows=len(provenance),categorical_rows_matching_allowlist=len(tx),blocks_by_layer=dict(stats),strict_group_admission_coverage=dict(coverage),prompt_characters={v:{'min':min(x),'median':float(pd.Series(x).median()),'max':max(x)} for v,x in lengths.items()},approved_predictors=0,input_sha256=hashes,output_sha256={x.name:sha(x) for x in stage.iterdir()},limitations=['Research candidates only. Strict is timestamp verified, not clinically approved.','Small exact categorical allowlist; no raw free text or comment interpretation.','Measurement summaries by method/specimen/unit; no broad causal or clinical validation.','Fluid windows are partial recorded volumes; no active infusion inference or dose pooling.','Chart timestamp proxy observations are not included in this release. Historical and initiation proxies distinct from strict. Prompt lengths are characters, not tokens.','No outcomes or splits generated; final leakage audit and frozen experiment protocol pending.'])
        (stage/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); require(not output.exists(),'Output exists'); stage.rename(output)
    print(json.dumps(summary,indent=2)); print('Saved:',output); print('PRE-I unified representation: PASS')
if __name__=='__main__': main()
