#!/usr/bin/env python3
"""Final development-only retention refinement; previous releases read-only."""
import argparse, contextlib, fcntl, itertools, json, math, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
import run_exp_a_baseline_v1 as A
import run_exp_b_dbsa_adaptive_v1 as B
import run_exp_c_retention_v1 as C

ARMS=[('dbsa',k) for k in (12,13,14,15,16,17)]+[('clinical',8)]
GATE={'mae_max':.05,'auroc_drop_max':.03,'brier_increase_max':.01}

def plans(records,keys,c,orders):
    tasks={}; mapping={}
    for k in keys:
        full=A.digest(A.prompt_for(records[k],c['view'],c['granularity'],c['cutoff_hours']))
        gs=set(B.groups(records[k],c))
        # Full reference first, then repeated reduced prompts in deterministic order.
        for strategy,n in [ARMS[5]]+ARMS[:5]+ARMS[6:]:
            retained=set(orders[strategy][:n])&gs
            msg=A.prompt_for(records[k],c['view'],c['granularity'],c['cutoff_hours'],retained)
            ph=A.digest(msg); mapping[k,strategy,n]=(ph,len(retained))
            for j in range(c['repeats']): tasks[k,ph,j]=(C.request(c,k,ph,msg,ph==full,j),ph==full)
    return tasks,mapping

def noise_one(x):
    # Exact average over ordered disjoint triples; each pair counted once by symmetry.
    x=np.asarray(x,float); combos=list(itertools.combinations(range(len(x)),3))
    means=np.array([x[list(t)].mean() for t in combos]); sets=[set(t) for t in combos]
    return float(np.mean([abs(means[i]-means[j]) for i in range(len(sets)) for j in range(i) if not sets[i]&sets[j]]))

def noise_report(db,keys,records,c,repeats,seed):
    vals=[]
    for k in keys:
        msg=A.prompt_for(records[k],c['view'],c['granularity'],c['cutoff_hours'])
        rows=C.read_samples(db,k,B.FULL,repeats)
        for j,p,ph,rh in rows:
            A.require(ph==A.digest(msg) and rh==A.digest(B.payload(c,msg,k,B.FULL,j)),'DBSA full reference hash mismatch')
        vals.append(noise_one([r[1] for r in rows]))
    rng=np.random.default_rng(seed); x=np.array(vals)
    draws=x[rng.integers(0,len(x),(2000,len(x)))].mean(axis=1)
    return {'admissions':len(x),'draws_per_admission':repeats,'mean_disjoint_three_draw_mae':float(x.mean()),'median_admission_expected_mae':float(np.median(x)),'patient_bootstrap_95':[float(v) for v in np.quantile(draws,[.025,.975])],'note':'Different development admissions; conditional on saved draws. Diagnostic, not a correction to the acceptance gate.'}

def compact_metrics(y,p):
    from sklearn.metrics import roc_auc_score,average_precision_score
    return {'auroc':float(roc_auc_score(y,p)),'auprc':float(average_precision_score(y,p)),'brier':float(np.mean((p-y)**2)),'log_loss':float(-np.mean(y*np.log(np.clip(p,1e-6,1-1e-6))+(1-y)*np.log(np.clip(1-p,1e-6,1-1e-6))))}

def differences(y,p,q):
    a,b=compact_metrics(y,p),compact_metrics(y,q)
    return {'mae':float(np.abs(p-q).mean()),'auroc_drop':b['auroc']-a['auroc'],'auprc_drop':b['auprc']-a['auprc'],'brier_increase':a['brier']-b['brier']}

def passes(d):
    return d['mae']<=GATE['mae_max'] and d['auroc_drop']<=GATE['auroc_drop_max'] and d['brier_increase']<=GATE['brier_increase_max']

def bootstrap(y,p,q,indices):
    vals=[differences(y[ix],p[ix],q[ix]) for ix in indices]
    return {k:[float(v) for v in np.quantile([r[k] for r in vals],[.025,.975])] for k in vals[0]}

def runtime(c,launcher,bench):
    # Check actual local process, not just the model alias and advertised context.
    A.require(A.sha(launcher)==bench['launcher_sha256'],'Research launcher differs from benchmark')
    candidates=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try: argv=path.read_bytes().decode().rstrip('\0').split('\0')
        except (OSError,UnicodeError): continue
        if argv and Path(argv[0]).name=='llama-server' and '--port' in argv and argv[argv.index('--port')+1]=='11435': candidates.append(argv)
    A.require(len(candidates)==1,'Expected exactly one local llama-server on port 11435')
    argv=candidates[0]
    expected={'--ctx-size':'131072','--parallel':'1','-b':'1024','-ub':'256','--cache-type-k':'q8_0','--cache-type-v':'q8_0','--flash-attn':'on','--reasoning-effort':'none','--spec-type':'draft-mtp','--spec-draft-n-max':'2','--host':'127.0.0.1','--alias':c['model'],'--load-mode':'mmap','--lazy-mode':'on','-ot':'per_layer_token_embd=CPU','-fit':'off','-ngl':'99','--temp':'1.0','--top-p':'0.95','--top-k':'20','--min-p':'0.00'}
    for flag,value in expected.items(): A.require(argv.count(flag)==1 and argv[argv.index(flag)+1]==value,'Unexpected server flag '+flag)
    A.require('--jinja' in argv and 'build-cu135' in Path(argv[0]).parts,'Expected CUDA 13.5 research server and Jinja template')
    A.require('--model' in argv and '--ple' in argv,'Missing model files')
    model=Path(argv[argv.index('--model')+1]); ple=Path(argv[argv.index('--ple')+1]); A.require(model.name=='Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf' and ple.name=='Qwen4-35B-A3B-ngram-BF16.gguf','Unexpected model file names')
    m=A.LocalClient(c['base_url'],10).model_info(c['model']); A.require(m==c['advertised_model'] and m['meta']['n_ctx']==131072,'Advertised model or context mismatch')
    return {'argv_sha256':A.digest(argv),'binary_sha256':A.sha(argv[0]),'model_files':[{'name':p.name,'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in (model,model.with_name(model.name.replace('00001-of','00002-of')),ple)],'launcher_sha256':A.sha(launcher),'advertised_model':m,'config':'A','workers':1}

def predict(client,payload):
    start=time.monotonic()
    try:
        r=client.request('/chat/completions',payload); choice=r['choices'][0]; msg=choice['message']; u=r.get('usage',{})
        A.require(choice['finish_reason']=='stop' and r.get('model',payload['model'])==payload['model'],'Invalid completion')
        A.require(not (msg.get('reasoning_content') or msg.get('reasoning')),'Reasoning exposed')
        return A.parse_probability(msg['content']),None,time.monotonic()-start,A.count_tokens(u,'prompt_tokens'),A.count_tokens(u,'completion_tokens')
    except Exception as exc:
        return None,type(exc).__name__,time.monotonic()-start,None,None

def summarize(db,keys,mapping,labels,old,noise,draws,seed):
    rows={(s,h,ph,j):(p,pt) for s,h,ph,j,p,pt in db.execute('SELECT s,h,ph,rep,p,pt FROM samples')}
    def get(k,s,n):
        ph,_=mapping[k,s,n]; return [rows.get((*k,ph,j)) for j in range(3)]
    complete=[k for k in keys if all(all(v is not None for v in get(k,s,n)) for s,n in ARMS)]
    report={'status':'PARTIAL','complete_admissions':len(complete),'expected_admissions':len(keys),'noise_floor_exp_b':noise,'selection_gate':GATE,'curves':[],'selection_candidate_dbsa_k':None}
    if len(complete)!=len(keys):return report,None
    y=np.array([labels[k] for k in keys]); A.require(set(y)=={0,1},'Both outcome classes required')
    A.require(len({k[0] for k in keys})==len(keys),'Bootstrap requires one admission per subject')
    rng=np.random.default_rng(seed); pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    ix=np.concatenate([rng.choice(pos,(draws,len(pos))),rng.choice(neg,(draws,len(neg)))],axis=1)
    def values(s,n):return np.array([[v[0] for v in get(k,s,n)] for k in keys])
    def tokens(s,n):return [v[1] for k in keys for v in get(k,s,n)]
    full=values('dbsa',17); q=full.mean(axis=1); ft=tokens('dbsa',17); detail=[]
    for s,n in ARMS:
        x=values(s,n); p=x.mean(axis=1); t=tokens(s,n); d=differences(y,p,q); ok=passes(d)
        valid_tokens=all(v is not None for v in t+ft) and sum(ft)>0
        row={'strategy':s,'k':n,'metrics':compact_metrics(y,p),'differences_vs_full':d,'meets_exploratory_gate':ok,'paired_stratified_bootstrap_95':bootstrap(y,p,q,ix) if n!=17 else {k:[0.,0.] for k in d},'reported_prompt_token_reduction':1-sum(t)/sum(ft) if valid_tokens else None,'mean_empirical_energy':float(np.mean([B.energy(a,b) for a,b in zip(x,full)]))}
        if (s,n) in old:
            o=old[s,n]; row['vs_saved_exp_c']={'request_mae':float(np.abs(x-o).mean()),'exact_agreement':float((x==o).mean()),'admission_mean_mae':float(np.abs(p-o.mean(axis=1)).mean()),'saved_metrics':compact_metrics(y,o.mean(axis=1)),'saved_differences_vs_full':differences(y,o.mean(axis=1),q)}
        report['curves'].append(row)
        for i,k in enumerate(keys):detail.append({'subject_id':k[0],'hadm_id':k[1],'strategy':s,'k':n,'actual_groups':mapping[k,s,n][1],'label':int(y[i]),'probability':float(p[i]),'full_probability':float(q[i])})
    # Pareto dominance: maximize token reduction and AUROC/AUPRC; minimize Brier and MAE.
    def vec(r):return np.array([r['reported_prompt_token_reduction'],r['metrics']['auroc'],r['metrics']['auprc'],-r['metrics']['brier'],-r['differences_vs_full']['mae']])
    valid=[r for r in report['curves'] if r['reported_prompt_token_reduction'] is not None]
    for r in report['curves']:
        r['pareto_efficient']=None if r not in valid else not any(np.all(vec(z)>=vec(r)) and np.any(vec(z)>vec(r)) for z in valid if z is not r)
    selected=min(r['k'] for r in report['curves'] if r['strategy']=='dbsa' and r['meets_exploratory_gate'])
    report.update(status='PASS_DEVELOPMENT_ONLY',selection_candidate_dbsa_k=selected,deaths=int(y.sum()),survivors=int(len(y)-y.sum()),bootstrap_draws=draws,limitations=['Fixed exploratory gates, not equivalence or conformal guarantees; selected minimum among tested C2 DBSA candidates only.','EXP-C lower retention levels not revalidated; no claim of globally minimum subset.','Full reference reused from EXP-A; zero self-difference is by construction.','Three draws per condition; bootstrap conditional on observed draws, stratified by outcome, no multiplicity adjustment.','Same 60 development admissions used for refinement; clinical k=8 is a secondary comparator, not a substitute for failed DBSA.','Model file names, sizes and timestamps plus binary/launcher hashes are recorded, not full weight content hashes.','Reported prompt tokens are not uncached compute; Pareto comparison restricted to C2 arms.'])
    return report,detail

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,default=Path('/data/mimiciv')); p.add_argument('--cohort-name',default='clinicrealm_200'); p.add_argument('--cutoff-hours',type=int,default=24); p.add_argument('--baseline-run',default='qwen4_baseline_v1'); p.add_argument('--dbsa-run',default='qwen4_dbsa_v1'); p.add_argument('--dbsa-report',default='adaptive_n30_r10_p999'); p.add_argument('--retention-run',default='qwen4_retention_parallel_v1'); p.add_argument('--run-name',default='qwen4_refinement_v1'); p.add_argument('--benchmark',type=Path,default=Path('benchmark_qwen4_results.json')); p.add_argument('--launcher',type=Path,default=Path.home()/'llm-bench/qwen4/run-qwen4-research.sh'); p.add_argument('--bootstrap',type=int,default=1000); p.add_argument('--max-new-calls',type=int); p.add_argument('--analyze-only',action='store_true'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: selftest(); return 0
    import pandas as pd
    import csv
    os.umask(0o077)
    A.require(a.bootstrap>=100 and (a.max_new_calls is None or a.max_new_calls>0),'Invalid counts')
    A.require(all(re.fullmatch('[A-Za-z0-9_-]+',v) for v in (a.cohort_name,a.baseline_run,a.dbsa_run,a.dbsa_report,a.retention_run,a.run_name)),'Invalid name')
    root=a.data_root.resolve()
    if root.is_relative_to(Path('/data')):
        m=subprocess.check_output(['findmnt','-rn','-M','/data','-o','UUID,OPTIONS'],text=True).strip().split(maxsplit=1); A.require(len(m)==2 and m[0]=='9dbd1d4e-62da-42ed-bf34-4eecf71da5cd' and 'rw' in m[1].split(',') and not set(m[1].split(','))&{'emergency_ro','shutdown'},'Unexpected SSD mount')
    base=root/'derived/temporal_clinical'/f'{a.cohort_name}_{a.cutoff_hours}h'; f=base/'preprocessing_freeze_v1'; ap=base/'experiments/exp_a'/a.baseline_run; bp=base/'experiments/exp_b'/a.dbsa_run; cp=base/'experiments/exp_c'/a.retention_run
    c=A.read_json(ap/'manifest.json'); cm=A.read_json(cp/'manifest.json'); s=A.read_json(f/'summary.json'); bs=A.read_json(bp/a.dbsa_report/'summary.json'); bm=A.read_json(bp/'manifest.json'); cs=A.read_json(cp/'summary.json'); plan=A.read_json(bp/'adaptive_patient_plan_v1.json'); bench=A.read_json(a.benchmark)
    A.require(all(x['status']=='PASS_DEVELOPMENT_ONLY' for x in (s,bs,cs,A.read_json(ap/'summary.json'))),'Incomplete prior release')
    A.require(c['freeze_summary_sha256']==A.sha(f/'summary.json') and c['frozen_output_sha256']==s['output_sha256'],'Freeze mismatch')
    for name,h in s['output_sha256'].items(): A.require(Path(name).name==name and A.sha(f/name)==h,'Frozen artifact mismatch')
    A.require(c['renderer_sha256']==A.sha(A.renderer.__file__) and c['runner_sha256']==A.sha(A.__file__) and c['system_prompt']==A.SYSTEM and c['task_template']==A.TASK and c['cutoff_hours']==a.cutoff_hours and c['cohort_name']==a.cohort_name,'EXP-A implementation mismatch')
    A.require(c['view']=='baseline' and c['granularity']=='broad' and c['send_seed'] and c['repeats']==3 and not c['thinking_requested'] and c['base_url']=='http://127.0.0.1:11435/v1','Unexpected inference protocol')
    A.require(cm['baseline_manifest_sha256']==bm['baseline_manifest_sha256']==plan['baseline_manifest_sha256']==A.sha(ap/'manifest.json') and cm['dbsa_manifest_sha256']==A.sha(bp/'manifest.json') and cm['dbsa_report_sha256']==A.sha(bp/a.dbsa_report/'summary.json') and cm['selection_plan_sha256']==bs['selection_plan_sha256']==A.sha(bp/'adaptive_patient_plan_v1.json') and bs['adaptive_code_sha256']==cm['adaptive_code_sha256']==A.sha(B.__file__),'Prior manifest mismatch')
    A.require(bs['complete_admissions']==bs['expected_admissions'] and bs['valid_slots']==bs['expected_slots'] and cs['complete_admissions']==cs['expected_admissions']==60 and cs['valid_slots']==cs['unique_planned_slots'] and cm['repeats']==3 and cm['selection_gate']==GATE,'Unexpected prior completion or gate')
    # C was patched locally; validate semantic request hashes instead of requiring original ZIP checksum.
    A.require(bench['status']=='COMPLETE' and bench['fastest_successful']=='A' and bench['cuda']=='13.5' and bench['model']==c['model'] and bench['generation']==c['generation']['stochastic'] and bench['max_tokens']==c['max_tokens'] and not bench['thinking_requested'],'Unexpected benchmark configuration')
    ar=next(r for r in bench['results'] if r['config']=='A'); A.require(ar['status']=='PASS' and ar['slots']==ar['workers']==1 and ar['total_context']==131072 and ar['failures']==0 and ar['by_retained_groups_vs_saved_exp_c']['17']['request_level']['exact_agreement']==1,'Reference A did not reproduce saved full-information benchmark')
    records=A.unique_dict([json.loads(l) for l in (f/'patient_records.jsonl').read_text().splitlines()],'records'); parts=A.unique_dict(pd.read_parquet(f/'pilot_partitions.parquet').to_dict('records'),'partitions'); labels0=A.unique_dict(pd.read_parquet(f/'pilot_outcomes.parquet').to_dict('records'),'outcomes')
    A.require(set(records)==set(parts)==set(labels0),'Dataset mismatch'); dev={k for k in records if parts[k]['partition']=='pilot_development'}; hold=set(records)-dev
    A.require(not ({k[0] for k in dev}&{k[0] for k in hold}),'Subject overlap'); pk=[tuple(k) for k in plan['order']]; A.require(len(pk)==len(dev) and set(pk)==dev,'DBSA plan mismatch'); bkeys=pk[:bs['complete_admissions']]; keys=[tuple(k) for k in cm['keys']]
    A.require(len(keys)==len(set(keys))==60 and set(keys)<=dev and not ({k[0] for k in keys}&{k[0] for k in bkeys}),'Invalid EXP-C cohort')
    labels={k:int(labels0[k]['label']) for k in keys}; A.require(all(labels0[k]['label'] in (0,1) for k in keys),'Invalid outcome')
    with contextlib.closing(C.ro(bp/'predictions.sqlite')) as db:
        order,adj,adjvalues=C.orders_from_b(db,bkeys,records,c,bs); noise=noise_report(db,bkeys,records,c,bs['repeats'],c['seed']+200)
    orders=cm['orders']; A.require(orders==cs['orders'] and orders['dbsa']==order and orders['clinical']==C.CLINICAL and len(order)==len(set(order))==17,'Prior ranking mismatch')
    tasks,mapping=plans(records,keys,c,orders)
    # Validate old candidate and baseline request hashes, but never import reduced EXP-C predictions.
    old={}; full_rows={}
    with contextlib.closing(C.ro(cp/'predictions.sqlite')) as db, contextlib.closing(C.ro(ap/'predictions.sqlite')) as baseline:
        for strategy,n in [('dbsa',12),('clinical',8),('dbsa',17)]:
            vals=[]
            for k in keys:
                ph,_=mapping[k,strategy,n]; arr=[]
                for j in range(3):
                    payload,isfull=tasks[k,ph,j]; rh=A.digest(payload)
                    r=db.execute('SELECT p,rh,pt,ct FROM samples WHERE s=? AND h=? AND ph=? AND rep=?',(*k,ph,j)).fetchone(); A.require(r is not None and r[1]==rh and 0<=r[0]<=1,'Saved EXP-C request mismatch'); arr.append(r[0])
                    if n==17:
                        A.require(isfull,'Full mapping mismatch'); q=baseline.execute("SELECT probability,prompt_sha256,request_sha256,prompt_tokens,completion_tokens FROM successes WHERE subject_id=? AND hadm_id=? AND mode='stochastic' AND repetition=?",(*k,j)).fetchone(); A.require(q is not None and q[1:3]==(ph,rh) and q[0]==r[0],'Saved full reference mismatch'); full_rows[k,ph,j]=(q[0],rh,q[3],q[4])
                vals.append(arr)
            old[strategy,n]=np.array(vals)
    out=base/'experiments/exp_c2'/a.run_name; out.mkdir(parents=True,exist_ok=True)
    config={'code_sha256':A.sha(__file__),'helper_code_sha256':A.sha(C.__file__),'baseline_manifest_sha256':A.sha(ap/'manifest.json'),'dbsa_manifest_sha256':A.sha(bp/'manifest.json'),'dbsa_summary_sha256':A.sha(bp/a.dbsa_report/'summary.json'),'exp_c_manifest_sha256':A.sha(cp/'manifest.json'),'exp_c_summary_sha256':A.sha(cp/'summary.json'),'benchmark_sha256':A.sha(a.benchmark),'keys':[list(k) for k in keys],'orders':orders,'arms':[list(x) for x in ARMS],'gate':GATE,'repeats':3,'bootstrap':a.bootstrap,'task_hash':A.digest([[list(k),ph,j,A.digest(payload)] for (k,ph,j),(payload,_) in tasks.items()]),'runtime_config':'A','workers':1}
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); mf=out/'manifest.json'; dp=out/'predictions.sqlite'; rf=out/'runtime.json'
        if mf.exists(): A.require(A.read_json(mf)==config,'Run identity changed; use a new run name')
        else: A.require(not dp.exists(),'Orphan checkpoint'); A.atomic_json(mf,config)
        with contextlib.closing(C.open_db(dp)) as db:
            existing={((s,h),ph,j):(rh,origin,p) for s,h,ph,j,rh,origin,p in db.execute('SELECT s,h,ph,rep,rh,origin,p FROM samples')}
            A.require(set(existing)<=set(tasks),'Unexpected checkpoint slots'); pending=[]; imported=0
            for slot,(payload,isfull) in tasks.items():
                k,ph,j=slot; rh=A.digest(payload)
                if slot in existing:
                    v=existing[slot]; A.require(v[:2]==(rh,'exp_a' if isfull else 'new') and v[2] is not None and 0<=v[2]<=1,'Checkpoint request or origin mismatch')
                    if isfull: A.require(v[2]==full_rows[slot][0],'Imported full reference changed')
                    continue
                if isfull:
                    A.require(slot in full_rows,'Missing full reference'); q=full_rows[slot]
                    with db: db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?)',(*k,ph,j,*q,'exp_a'))
                    imported+=1
                else: pending.append((slot,payload))
            print(f'Unique slots: {len(tasks)}; existing: {len(existing)}; imported full: {imported}; remaining new: {len(pending)}',flush=True)
            attempted=failures=0; start=time.monotonic()
            if not a.analyze_only and pending:
                rt=runtime(c,a.launcher,bench)
                if rf.exists(): A.require(A.read_json(rf)==rt,'Runtime changed since checkpoint; use original runtime or new run name')
                else: A.require(not any(v[1]=='new' for v in existing.values()),'Missing runtime record for new samples'); A.atomic_json(rf,rt)
                client=A.LocalClient(c['base_url'],180)
                try:
                    for (k,ph,j),payload in pending[:a.max_new_calls]:
                        prob,err,sec,pt,ct=predict(client,payload); attempted+=1
                        with db:
                            db.execute('INSERT INTO attempts(s,h,ph,rep,error,seconds,pt,ct) VALUES(?,?,?,?,?,?,?,?)',(*k,ph,j,err,sec,pt,ct))
                            if err is None: db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?)',(*k,ph,j,prob,A.digest(payload),pt,ct,'new'))
                        if err is not None:
                            failures+=1; print('Inference stopped on error:',err,flush=True); break
                        if attempted%100==0 or attempted==len(pending):print(f'New slots: {attempted}/{len(pending)}; throughput {attempted/max(time.monotonic()-start,1e-9):.2f}/s',flush=True)
                except KeyboardInterrupt: print('Interrupted; committed slots retained.',flush=True)
            inference_wall=time.monotonic()-start
            report,detail=summarize(db,keys,mapping,labels,old,noise,a.bootstrap,c['seed']+201)
            report.update(unique_planned_slots=len(tasks),valid_slots=db.execute('SELECT count(*) FROM samples').fetchone()[0],new_slots=db.execute("SELECT count(*) FROM samples WHERE origin='new'").fetchone()[0],runtime= A.read_json(rf) if rf.exists() else None,operational_this_run={'attempted':attempted,'failures':failures,'wall_seconds':inference_wall},null_adjusted_order_diagnostic=adj)
            if detail is not None:
                A.require(report['valid_slots']==len(tasks),'Incomplete slot accounting'); selected=report['selection_candidate_dbsa_k']; policy={'status':'FROZEN_DEVELOPMENT_CANDIDATE','primary':{'strategy':'dbsa' if selected<17 else 'full','k':selected,'groups':order[:selected] if selected<17 else sorted(order)},'full_comparator':{'k':17,'groups':sorted(order)},'clinical_comparator':{'k':8,'groups':orders['clinical'][:8]},'dbsa_reduced_comparator':{'k':selected if selected<17 else 12,'groups':order[:selected if selected<17 else 12],'passes_gate':selected<17,'note':'If no reduced policy passes, k=12 is a fixed exploratory comparison arm, not the primary policy.'},'view':c['view'],'granularity':c['granularity'],'repeats':3,'aggregation':'arithmetic_mean','generation':c['generation']['stochastic'],'max_tokens':c['max_tokens'],'send_seed':c['send_seed'],'base_seed':c['seed'],'seed_rule':'EXP-A stochastic for full prompt; retention:<prompt digest> for reduced','runtime_config':'A','runtime_record_sha256':A.sha(rf) if rf.exists() else None,'manifest_sha256':A.sha(mf),'selection_gate':GATE,'note':'No calibration or independent test data used. Freeze candidate before independent conformal calibration; no coverage claim.'}
                A.atomic_json(out/'frozen_retention_policy.json',policy)
                with (out/'admission_retention.csv').open('w',newline='') as h:
                    w=csv.DictWriter(h,fieldnames=list(detail[0])); w.writeheader(); w.writerows(detail)
            A.atomic_json(out/'summary.json',report); print(json.dumps(report,indent=2,allow_nan=False)); print('Saved:',out)
    return 0 if report['status']=='PASS_DEVELOPMENT_ONLY' else 2

def selftest():
    import tempfile
    assert noise_one([.2]*10)==0
    assert abs(noise_one([0,0,0,1,1,1])-0.4)<1e-12
    assert passes({'mae':.05,'auroc_drop':.03,'brier_increase':.01})
    assert not passes({'mae':.05001,'auroc_drop':0,'brier_increase':0})
    c={'view':'baseline','granularity':'broad','cutoff_hours':24,'model':'mock','generation':{'stochastic':{'temperature':.7,'top_p':.95,'top_k':40,'min_p':.02}},'max_tokens':768,'seed':42,'send_seed':True,'response_format':'json_object','repeats':3}
    keys=[(12345678+i,87654321+i) for i in range(6)]; records={k:{'subject_id':k[0],'hadm_id':k[1],'blocks':[{'layer':'strict','broad':g,'fine':'x','text':'synthetic '+g} for g in C.CLINICAL]} for k in keys}; orders={'dbsa':C.CLINICAL[::-1],'clinical':C.CLINICAL}; tasks,mapping=plans(records,keys,c,orders); assert len(tasks)==126
    # Exact reproduction of original EXP-C request construction for overlap.
    co,mp=C.plans(records,keys,c,{'dbsa':orders['dbsa'],'clinical':orders['clinical'],'random':orders['dbsa']})
    for k in keys:
        for s,n in [('dbsa',12),('clinical',8),('dbsa',17)]:
            ph,_=mapping[k,s,n]; assert mp[k,s,n][0]==ph
            msg,isfull=co[k,ph]
            for j in range(3): assert tasks[k,ph,j][0]==C.request(c,k,ph,msg,isfull,j)
    labels={k:i%2 for i,k in enumerate(keys)}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'test.sqlite'; db=C.open_db(path)
        r,d=summarize(db,keys,mapping,labels,{}, {},100,1); assert r['status']=='PARTIAL' and d is None
        for (k,ph,j),(payload,full) in tasks.items():
            prob=.7 if labels[k] else .2
            with db: db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?)',(*k,ph,j,prob,A.digest(payload),1000 if full else 500,12,'exp_a' if full else 'new'))
        db.close(); db=C.open_db(path); r,d=summarize(db,keys,mapping,labels,{}, {},100,1); assert r['status']=='PASS_DEVELOPMENT_ONLY' and r['selection_candidate_dbsa_k']==12 and len(d)==42; db.close()
    class Mock:
        def request(self,*args):return {'model':'mock','choices':[{'finish_reason':'stop','message':{'content':'{"mortality_probability":0.2}'}}],'usage':{'prompt_tokens':20,'completion_tokens':12}}
    assert predict(Mock(),{'model':'mock'})[:2]==(.2,None)
    print('PASS: noise, gate, original request compatibility, checkpoint reopen, partial/full evaluation, bootstrap, response parsing')

if __name__=='__main__':sys.exit(main())
