#!/usr/bin/env python3
"""PRE-K configurable, development-only mortality experiment runner. No raw extraction."""
import argparse, csv, fcntl, json, os, re, sqlite3, statistics, subprocess, sys, time
from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
import numpy as np
from clinical_llm_conformal.experiments import core as A
from clinical_llm_conformal.experiments import sensitivity as B
from clinical_llm_conformal.experiments import runtime as C2
from clinical_llm_conformal import custom_groups as G

KEY=['subject_id','hadm_id']

def write_csv(path,rows,fields):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def load_frozen(base,view):
    f=base/'preprocessing_freeze_v1'; s=A.read_json(f/'summary.json'); p=A.read_json(f/'experiment_protocol.json')
    A.require(s['status']=='PASS_DEVELOPMENT_ONLY' and p['status']=='development_only' and p['positive_label']==1 and s.get('approved_predictors',0)==0,'Expected audited development freeze')
    A.require({'patient_records.jsonl','measurement_summary_lineage.parquet','pilot_partitions.parquet','pilot_outcomes.parquet','experiment_protocol.json'}<=set(s['output_sha256']),'Freeze missing required files')
    for name,h in s['output_sha256'].items(): A.require(Path(name).name==name and A.sha(f/name)==h,'Frozen artifact mismatch: '+name)
    def verify(path):
        path=Path(path).resolve(); A.require(s['input_sha256'].get(str(path))==A.sha(path),'Upstream freeze mismatch: '+path.name); return path
    verify(A.renderer.__file__)
    m=verify(base/'canonical_measurements/chart_integration_v1/strict_reconciled.parquet')
    catalog=verify(Path(__file__).resolve().parents[1]/'configs/clinical_features_chart_v1.yaml')
    features=G.read_schema(catalog)['features']
    records=A.unique_dict([json.loads(x) for x in (f/'patient_records.jsonl').read_text().splitlines()],'records')
    parts=A.unique_dict(pd.read_parquet(f/'pilot_partitions.parquet').to_dict('records'),'partitions')
    A.require(all(set(r)=={'subject_id','hadm_id','blocks'} for r in records.values()),'Invalid frozen record schema')
    A.require(set(parts)==set(records) and len(records)==s['eligible_admissions'] and all(x['partition'] in ('pilot_development','pilot_holdout') for x in parts.values()),'Partition mismatch')
    dev={k:r for k,r in records.items() if parts[k]['partition']=='pilot_development'}
    A.require(dev and not ({k[0] for k in dev}&{k[0] for k in records if k not in dev}),'Subject overlap')
    lin=pd.read_parquet(f/'measurement_summary_lineage.parquet'); src=pd.read_parquet(m,columns=KEY+['source_record_id','feature_id','source_table'])
    A.require(src.source_record_id.is_unique and lin.source_record_id.is_unique,'Nonunique measurement lineage')
    j=lin.merge(src,on=KEY+['source_record_id'],how='left',validate='one_to_one')
    A.require(j.feature_id.notna().all() and set(j.feature_id)<=set(features) and j.source_table.isin(['chartevents','labevents']).all(),'Unknown measurement lineage feature/source')
    idx=KEY+['block_id']; A.require(j.groupby(idx).feature_id.nunique().eq(1).all(),'Multiple features in one summary block')
    fmap={}
    for key, d in j.groupby(idx,sort=False):
        tables=set(d.source_table); fmap[key]={'feature_id':d.feature_id.iloc[0],'measurement_origin':next(iter(tables)) if len(tables)==1 else 'mixed'}
    blocks={(*k,b['block_id']):b for k,r in records.items() for b in r['blocks'] if b['source']=='measurement'}
    A.require(set(fmap)==set(blocks),'Measurement block coverage mismatch')
    for row in lin[idx+['broad','fine','source']].drop_duplicates().itertuples(index=False,name=None):
        b=blocks[tuple(row[:3])]; A.require(tuple(row[3:])==(b['broad'],b['fine'],b['source']),'Lineage group mismatch')
    # Audit exact legacy rendering on all records, all views, every single-group deletion.
    checks=0
    for v in G.VIEWS:
        for gran in ('broad','fine'):
            items,names,_=G.assign_records(records,fmap,v,gran,features)
            for k,rr in items.items():
                for keep in [None,set(),G.present(rr)]+[{g} for g in G.present(rr)]+[G.present(rr)-{g} for g in G.present(rr)]:
                    A.require(G.render(rr,keep)==A.renderer.render(records[k],v,keep,gran),'Legacy render mismatch'); checks+=1
    return f,s,p,dev,fmap,features,checks,{'canonical_sha256':A.sha(m),'catalog_sha256':A.sha(catalog),'freeze_sha256':A.sha(f/'summary.json')}

def catalog_rows(dev,fmap,features,view,items):
    count=Counter(); adm=defaultdict(set); signatures=Counter(); signature_adm=defaultdict(set); memberships={}; legacy=defaultdict(set)
    for k,r in dev.items():
        for b,gs in items[k]:
            a=G.attributes(b,fmap.get((*k,b['block_id']))); fid=a['feature_id']; sig=G.signature(a); signatures[sig]+=1; signature_adm[sig].add(k); memberships[sig]=gs
            if fid is not None: count[fid]+=1; adm[fid].add(k); legacy[fid].add(b['broad']+'/'+b['fine'])
    catalog=[{'feature_id':fid,'display_name':v['display_name'],'canonical_unit':v.get('canonical_unit',''),'observed_blocks':count[fid],'observed_admissions':len(adm[fid]),'observed_legacy_groups':'|'.join(sorted(legacy[fid]))} for fid,v in sorted(features.items())]
    fields=sorted(G.FIELDS); sigs=[{**dict(zip(fields,s)),'blocks':n,'admissions':len(signature_adm[s]),'assigned_groups':'|'.join(memberships[s])} for s,n in sorted(signatures.items(),key=lambda x:repr(x[0]))]
    return catalog,sigs

def messages(k,items,keep,hours):
    body=G.render(items,keep); A.require(not any(re.search(r'(?<!\d)'+str(x)+r'(?!\d)',body) for x in k),'Identifier collision')
    return [{'role':'system','content':A.SYSTEM},{'role':'user','content':A.TASK.format(hours=hours)+(body or '[No clinical information provided]')}]

def build_plan(items,names,method,retain,subsets,hours):
    conditions={}; tasks={}
    for k,rr in items.items():
        present=G.present(rr); full=messages(k,rr,None,hours); fh=A.digest(full)
        arms={'full':None}
        if method=='baseline' and retain is not None: arms={'selected':set(retain)}
        if method=='dbsa': arms.update({'delete:'+g:present-{g} for g in sorted(present)})
        if method=='retention': arms.update((name,subsets[name]) for name in sorted(subsets))
        for name,keep in arms.items():
            msg=messages(k,rr,keep,hours); ph=A.digest(msg); conditions[k,name]=ph; tasks[k,ph]=(msg,ph==fh)
    return conditions,tasks

def payload(c,k,ph,msg,isfull,j):
    p=A.make_payload(c,msg,k,'stochastic',j)
    if not isfull:p['seed']=A.call_seed(c['seed'],k,'retention:'+ph,j)
    return p

def summarize(db,items,conditions,config,labels,out):
    n=config['repeats']; rows={(s,h,ph,j):(p,pt) for s,h,ph,j,p,pt in db.execute('SELECT s,h,ph,rep,p,pt FROM samples')}
    def values(k,name):
        ph=conditions[k,name]; a=[rows.get((*k,ph,j)) for j in range(n)]; return None if any(x is None for x in a) else a
    complete=[k for k in items if all(values(k,name) is not None for kk,name in conditions if kk==k)]
    planned=len(set((k,ph) for (k,_),ph in conditions.items()))*n
    result={'status':'PASS_DEVELOPMENT_ONLY' if len(complete)==len(items) and len(rows)==planned else 'PARTIAL','expected_admissions':len(items),'complete_admissions':len(complete),'expected_slots':planned,'valid_slots':len(rows),'method':config['method'],'arms':[],'group_sensitivity':[],'candidate_global_order':None,'limitations':['Development only; no clinical or conformal validity.','DBSA is scalar group-deletion adaptation; importance is not causal or joint sufficiency.','Exact block exclusivity does not eliminate semantic redundancy.','Reported prompt tokens include template and cached tokens.','Permutation p-values assume exchangeable independent draws; Holm within admission only.','Overlapping schemas deliberately duplicate shared blocks in each header; deleting one group can leave shared content.','Generic runner uses prompt-digest seeds for reductions, not EXP-B group-name seeds.','Any retention gate is a descriptive diagnostic relative to the full custom schema, not a policy freeze or equivalence test.']}
    detail=[]; sensitivity=[]
    if config['method']=='dbsa':
        for k in complete:
            x=[p for p,_ in values(k,'full')]; local=[]
            for g in sorted(G.present(items[k])):
                y=[p for p,_ in values(k,'delete:'+g)]; e,pv=B.test(x,y,config['permutations'],A.call_seed(config['inference']['seed'],k,'perm:'+g,n)); z=np.r_[x,y]; null=2/n*float(np.abs(z[:,None]-z).sum()/(len(z)*(len(z)-1)))
                local.append({'subject_id':k[0],'hadm_id':k[1],'group':g,'energy':e,'null_adjusted_energy':e-null,'p_value':pv,'signed_shift':float(np.mean(y)-np.mean(x))})
            running=0.
            for i,r in enumerate(sorted(local,key=lambda r:r['p_value'])):
                running=max(running,min(1.,(len(local)-i)*r['p_value'])); r['holm_p']=running
            sensitivity.extend(local)
        for g in config['group_names']:
            rr=[r for r in sensitivity if r['group']==g]; available=sum(g in G.present(v) for v in items.values())
            if rr: result['group_sensitivity'].append({'group':g,'available_admissions':available,'evaluated_admissions':len(rr),'mean_energy':statistics.mean(r['energy'] for r in rr),'mean_null_adjusted_energy':statistics.mean(r['null_adjusted_energy'] for r in rr),'mean_signed_shift':statistics.mean(r['signed_shift'] for r in rr),'holm_significant_count':sum(r['holm_p']<=.05 for r in rr)})
        result['group_sensitivity'].sort(key=lambda r:(-r['mean_energy'],r['group']))
        if result['status']=='PASS_DEVELOPMENT_ONLY': result['candidate_global_order']=[r['group'] for r in result['group_sensitivity']]
        write_csv(out/'patient_sensitivity.csv',sensitivity,['subject_id','hadm_id','group','energy','null_adjusted_energy','p_value','signed_shift','holm_p'])
    arms=sorted({name for _,name in conditions if not name.startswith('delete:')})
    for name in arms:
        keys=[k for k in complete if (k,name) in conditions]; preds=[statistics.mean(p for p,_ in values(k,name)) for k in keys]
        pts=[pt for k in keys for _,pt in values(k,name)]; entry={'arm':name,'metrics':A.evaluate([labels[k] for k in keys],preds,len(items)),'mean_reported_prompt_tokens':statistics.mean(pts) if pts and all(t is not None for t in pts) else None}
        if name!='full' and all((k,'full') in conditions for k in keys) and keys:
            full=[statistics.mean(p for p,_ in values(k,'full')) for k in keys]; ft=[pt for k in keys for _,pt in values(k,'full')]; entry['mae_vs_full']=statistics.mean(abs(p-q) for p,q in zip(preds,full)); entry['reported_prompt_token_reduction']=1-sum(pts)/sum(ft) if all(t is not None for t in pts+ft) and sum(ft)>0 else None
            fm=A.evaluate([labels[k] for k in keys],full,len(items)); mm=entry['metrics']; delta={}
            for metric,outkey in [('auroc','auroc_drop'),('auprc_average_precision','auprc_drop')]:
                delta[outkey]=fm[metric]-mm[metric] if fm[metric] is not None and mm[metric] is not None else None
            delta['brier_increase']=mm['brier']-fm['brier']; delta['mae']=entry['mae_vs_full']; entry['differences_vs_full']=delta
            entry['meets_original_exploratory_gate']=None if result['status']!='PASS_DEVELOPMENT_ONLY' or delta['auroc_drop'] is None else bool(delta['mae']<=.05 and delta['auroc_drop']<=.03 and delta['brier_increase']<=.01)
        result['arms'].append(entry)
        detail.extend({'subject_id':k[0],'hadm_id':k[1],'arm':name,'probability':p,'label':labels[k]} for k,p in zip(keys,preds))
    write_csv(out/'admission_predictions.csv',detail,['subject_id','hadm_id','arm','probability','label']); return result

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--cohort-name',default='clinicrealm_200'); ap.add_argument('--cutoff-hours',type=int,default=24); ap.add_argument('--data-root',type=Path,default=Path('/data/mimiciv')); ap.add_argument('--group-schema',default='broad'); ap.add_argument('--view',choices=G.VIEWS,default='baseline'); ap.add_argument('--method',choices=['audit','baseline','dbsa','retention'],default='audit'); ap.add_argument('--retain',nargs='*'); ap.add_argument('--subsets',type=Path); ap.add_argument('--run-name',required=True); ap.add_argument('--max-patients',type=int); ap.add_argument('--repeats',type=int); ap.add_argument('--permutations',type=int,default=999); ap.add_argument('--max-new-calls',type=int); ap.add_argument('--analyze-only',action='store_true'); ap.add_argument('--reuse-exp-a',action='store_true'); ap.add_argument('--inference-reference',type=Path,help='Optional existing EXP-A manifest (default: current cohort)'); ap.add_argument('--runtime-reference',type=Path,help='Optional completed EXP-C2 runtime.json (default: current cohort)'); ap.add_argument('--benchmark',type=Path,default=Path(__file__).resolve().parents[1]/'benchmark_qwen4_results.json'); ap.add_argument('--export-assignments',action='store_true',help='Export private selected-admission block-to-group assignments without clinical values'); a=ap.parse_args()
    if a.repeats is None: a.repeats=10 if a.method in ('dbsa','audit') else 3
    os.umask(0o077); A.require(all(re.fullmatch('[A-Za-z0-9_-]+',x) for x in [a.cohort_name,a.run_name]) and a.cutoff_hours>0 and a.repeats>=2 and a.permutations>=99 and all(v is None or v>0 for v in (a.max_patients,a.max_new_calls)),'Invalid arguments'); A.require(a.retain is None or a.method=='baseline','--retain requires baseline'); A.require((a.subsets is not None)==(a.method=='retention'),'Retention requires --subsets'); A.require(not a.analyze_only or a.method!='audit','Audit already offline'); A.require(not a.reuse_exp_a or a.method!='audit','Reuse requires inference method')
    root=a.data_root.resolve()
    if root.is_relative_to(Path('/data')):
        m=subprocess.check_output(['findmnt','-rn','-M','/data','-o','UUID,OPTIONS'],text=True).strip().split(maxsplit=1); A.require(len(m)==2 and m[0]=='9dbd1d4e-62da-42ed-bf34-4eecf71da5cd' and 'rw' in m[1].split(',') and not set(m[1].split(','))&{'emergency_ro','shutdown'},'Unexpected SSD mount')
    base=root/'derived/temporal_clinical'/f'{a.cohort_name}_{a.cutoff_hours}h'; f,s,p,dev,fmap,features,checks,provenance=load_frozen(base,a.view); A.require(p['cutoff_hours']==a.cutoff_hours,'Landmark mismatch')
    schema=a.group_schema if a.group_schema in ('broad','fine') else G.read_schema(a.group_schema)
    items,names,validation=G.assign_records(dev,fmap,a.view,schema,features); cat,sigs=catalog_rows(dev,fmap,features,a.view,items)
    keys=sorted(items,key=lambda k:(A.digest([20261213,list(k)]),k)); keys=sorted(keys[:a.max_patients]); selected={k:items[k] for k in keys}
    subsets={}
    if a.subsets:
        raw=G.read_schema(a.subsets); A.require(isinstance(raw,dict) and raw,'Expected mapping of subset name to group list')
        for name,gs in raw.items():
            A.require(isinstance(name,str) and G.NAME.fullmatch(name) and name!='full' and isinstance(gs,list) and all(isinstance(g,str) for g in gs) and len(set(gs))==len(gs) and set(gs)<=set(names),'Invalid subset'); subsets[name]=set(gs)
    A.require(a.retain is None or len(set(a.retain))==len(a.retain) and set(a.retain)<=set(names),'Unknown or duplicate retained group')
    conditions,tasks=build_plan(selected,names,a.method,a.retain,subsets,a.cutoff_hours)
    config={'release':'pre_k_v1.0.1','method':a.method,'view':a.view,'schema':schema,'group_names':names,'retain':a.retain,'subsets':{n:sorted(v) for n,v in subsets.items()},'repeats':a.repeats,'permutations':a.permutations,'selected_keys_sha256':A.digest([list(k) for k in keys]),'selected_admissions':len(keys),'cutoff_hours':a.cutoff_hours,'provenance':provenance,'code_sha256':{Path(x).name:A.sha(x) for x in [__file__,G.__file__,A.__file__,B.__file__,C2.__file__]},'reuse_exp_a':a.reuse_exp_a}
    out=base/'experiments/custom_groups'/a.run_name; out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        c=None; runtime=None; old=None
        if a.method!='audit':
            ref=a.inference_reference or base/'experiments/exp_a/qwen4_baseline_v1/manifest.json'; prev=ref.parent; c=A.read_json(ref); A.require(c['renderer_sha256']==A.sha(A.renderer.__file__) and c['runner_sha256']==A.LEGACY_EXP_A_SHA256 and c['system_prompt']==A.SYSTEM and c['task_template']==A.TASK and c['send_seed'] and c['release']=='exp_a_baseline_v1' and c['thinking_requested'] is False,'EXP-A provenance mismatch')
            A.require(A.read_json(prev/'summary.json')['status']=='PASS_DEVELOPMENT_ONLY','Incomplete reference EXP-A')
            config['reference_manifest_sha256']=A.sha(ref)
            if a.reuse_exp_a:
                A.require(c['freeze_summary_sha256']==provenance['freeze_sha256'],'EXP-A reuse requires the same freeze'); config['reference_db_sha256']=A.sha(prev/'predictions.sqlite')
            bench=A.read_json(a.benchmark); A.require(bench['fastest_successful']=='A','Expected frozen benchmark A')
            config['inference']={k:c[k] for k in ('model','base_url','seed','send_seed','max_tokens','response_format','generation','advertised_model','system_prompt','task_template')}; config['inference_code_sha256']=A.sha(C2.__file__); config['benchmark_sha256']=A.digest(bench)
            if a.analyze_only:
                A.require((out/'manifest.json').exists(),'No existing run'); runtime=A.read_json(out/'manifest.json')['runtime']
            else: runtime=C2.runtime(c,Path.home()/'llm-bench/qwen4/run-qwen4-research.sh',bench)
            rtref=a.runtime_reference or base/'experiments/exp_c2/qwen4_refinement_v1/runtime.json'; A.require(A.read_json(rtref)==runtime,'Runtime differs from completed EXP-C2; restore frozen Configuration A')
            config['runtime']=runtime; config['runtime_reference_sha256']=A.sha(rtref)
            config['request_plan_sha256']=A.digest([[list(k),ph,j,A.digest(payload(c,k,ph,msg,full,j))] for (k,ph),(msg,full) in tasks.items() for j in range(a.repeats)])
        mf=out/'manifest.json'; dp=out/'predictions.sqlite'
        if a.analyze_only: A.require(mf.exists() and dp.exists(),'No existing checkpoint')
        if mf.exists(): A.require(A.read_json(mf)==config,'Run identity changed; choose a new --run-name')
        else: A.require(not dp.exists(),'Orphan checkpoint'); A.atomic_json(mf,config)
        write_csv(out/'feature_catalog.csv',cat,list(cat[0])); write_csv(out/'block_catalog.csv',sigs,sorted(G.FIELDS)+['blocks','admissions','assigned_groups']); cov=G.coverage(items,names); selected_cov={r['group']:r for r in G.coverage(selected,names)};
        for r in cov:r['selected_admissions']=selected_cov[r['group']]['admissions']; r['selected_blocks']=selected_cov[r['group']]['blocks']
        write_csv(out/'group_coverage.csv',cov,list(cov[0])); A.atomic_json(out/'group_audit.json',{'status':'PASS','view':a.view,'schema':schema,'development_admissions':len(dev),'selected_admissions':len(keys),'canonical_catalog_features':len(features),'observed_measurement_features':sum(r['observed_blocks']>0 for r in cat),'legacy_render_checks':checks,'validation':validation,'groups':cov,'dropped_blocks':sum(not gs for rr in items.values() for _,gs in rr),'remainder_blocks':sum('remainder' in gs for rr in items.values() for _,gs in rr),'overlapping_blocks':sum(len(gs)>1 for rr in items.values() for _,gs in rr),'planned_prediction_slots':0 if a.method=='audit' else len(tasks)*a.repeats,'estimated_dbsa_slots':a.repeats*len(build_plan(selected,names,'dbsa',None,{},a.cutoff_hours)[1]) if a.method=='audit' else None,'mean_full_body_chars':statistics.mean(len(G.render(rr)) for rr in selected.values()),'max_full_body_chars':max(len(G.render(rr)) for rr in selected.values())})
        if a.export_assignments:
            target=out/'group_assignments.jsonl'; temp=target.with_suffix('.jsonl.tmp')
            with temp.open('w') as stream:
                for k,rr in selected.items():
                    for b,gs in rr:
                        entry={'subject_id':k[0],'hadm_id':k[1],'block_id':b['block_id'],'groups':list(gs),**G.attributes(b,fmap.get((*k,b['block_id'])))}
                        stream.write(json.dumps(entry,sort_keys=True,allow_nan=False)+'\n')
            os.replace(temp,target)
        if a.method=='audit':
            print('PRE-K audit PASS; no LLM calls. Legacy render comparisons:',checks,flush=True); print('Groups:',', '.join(names),flush=True); print('Saved:',out); return 0
        db=sqlite3.connect(dp); db.execute('PRAGMA synchronous=FULL'); db.executescript('CREATE TABLE IF NOT EXISTS samples(s INTEGER,h INTEGER,ph TEXT,rep INTEGER,p REAL NOT NULL CHECK(p BETWEEN 0 AND 1),rh TEXT,pt INTEGER,ct INTEGER,origin TEXT,PRIMARY KEY(s,h,ph,rep)); CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY,s INTEGER,h INTEGER,ph TEXT,rep INTEGER,error TEXT,seconds REAL,pt INTEGER,ct INTEGER);')
        expected={(*k,ph,j):A.digest(payload(c,k,ph,msg,full,j)) for (k,ph),(msg,full) in tasks.items() for j in range(a.repeats)}
        for s0,h,ph,j,rh,origin in db.execute('SELECT s,h,ph,rep,rh,origin FROM samples'): A.require(expected.get((s0,h,ph,j))==rh and origin in ('new','exp_a') and (origin!='exp_a' or a.reuse_exp_a),'Checkpoint mismatch')
        client=None if a.analyze_only else A.LocalClient(c['base_url'],180); new=0; imported=0; stopped=False; start=time.monotonic()
        if a.reuse_exp_a and not a.analyze_only: old=sqlite3.connect((prev/'predictions.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        print('Planned slots:',len(expected),'existing:',db.execute('SELECT COUNT(*) FROM samples').fetchone()[0],flush=True)
        try:
            for (k,ph),(msg,full) in tasks.items():
                for j in range(a.repeats):
                    key=(*k,ph,j); rh=expected[key]
                    if db.execute('SELECT 1 FROM samples WHERE s=? AND h=? AND ph=? AND rep=?',key).fetchone(): continue
                    if old:
                        row=old.execute("SELECT probability,prompt_sha256,request_sha256,prompt_tokens,completion_tokens FROM successes WHERE subject_id=? AND hadm_id=? AND mode='stochastic' AND repetition=?",(*k,j)).fetchone()
                        if row and row[1:3]==(ph,rh):
                            with db: db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?)',(*key,row[0],rh,row[3],row[4],'exp_a'))
                            imported+=1; continue
                    if a.analyze_only: continue
                    if a.max_new_calls is not None and new>=a.max_new_calls: stopped=True; break
                    prob,err,sec,pt,ct=C2.predict(client,payload(c,k,ph,msg,full,j)); new+=1
                    with db:
                        db.execute('INSERT INTO attempts(s,h,ph,rep,error,seconds,pt,ct) VALUES(?,?,?,?,?,?,?,?)',(*key,err,sec,pt,ct))
                        if err is None: db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?)',(*key,prob,rh,pt,ct,'new'))
                    if new%50==0: print('New slots:',new,'imported:',imported,flush=True)
                    if err is not None: print('Stopped on inference error:',err,flush=True); stopped=True; break
                if stopped: break
        except KeyboardInterrupt: print('Interrupted; checkpoint preserved',flush=True)
        finally:
            if old:old.close()
        # Outcome labels never enter prompt construction. DBSA does not require outcomes for ranking.
        labels={k:int(r['label']) for k,r in A.unique_dict(pd.read_parquet(f/'pilot_outcomes.parquet').to_dict('records'),'labels').items() if k in selected}; A.require(set(labels)==set(selected) and set(labels.values())<={0,1},'Invalid labels')
        report=summarize(db,selected,conditions,config,labels,out); report['operational']={'new_attempts_this_run':new,'imports_this_run':imported,'wall_seconds_this_run':time.monotonic()-start,'total_attempts':db.execute('SELECT count(*) FROM attempts').fetchone()[0],'total_failures':db.execute('SELECT count(*) FROM attempts WHERE error IS NOT NULL').fetchone()[0]}; A.atomic_json(out/'summary.json',report); db.close(); print(json.dumps(report,indent=2)); return 0 if report['status']=='PASS_DEVELOPMENT_ONLY' else 2

if __name__=='__main__': sys.exit(main())
