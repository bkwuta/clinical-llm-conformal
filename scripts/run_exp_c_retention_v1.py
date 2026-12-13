#!/usr/bin/env python3
"""Development-only retention policy experiment. EXP-A/B are read-only."""
import argparse, concurrent.futures as cf, csv, fcntl, json, math, os, random, re, sqlite3, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
import run_exp_a_baseline_v1 as A
import run_exp_b_dbsa_adaptive_v1 as B

LEVELS=(0,3,5,8,12,17)
CLINICAL='demographics_admission hemodynamics respiratory neurological renal_function metabolic acid_base hematology electrolytes laboratory medications fluid_status procedures_support temperature anthropometrics gastrointestinal skin_functional'.split()

def ro(path):
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)

def read_samples(db,k,g,n):
    rows=db.execute('SELECT rep,p,prompt_hash,request_hash FROM samples WHERE subject_id=? AND hadm_id=? AND condition=? AND rep>=0 AND rep<? ORDER BY rep',(*k,g,n)).fetchall()
    A.require([r[0] for r in rows]==list(range(n)),'Incomplete DBSA samples')
    return rows

def adjusted_energy(x,y):
    z=np.r_[x,y]; n=len(x); m=len(y)
    null=(1/n+1/m)*float(np.abs(z[:,None]-z).sum()/(len(z)*(len(z)-1)))
    return B.energy(x,y)-null

def orders_from_b(db,keys,records,c,s):
    n=s['repeats']; raw={}; adj={}
    for k in keys:
        gs=B.groups(records[k],c); samples={}
        for g in [B.FULL]+gs:
            msg=A.prompt_for(records[k],c['view'],c['granularity'],c['cutoff_hours'],None if g==B.FULL else set(gs)-{g})
            rows=read_samples(db,k,g,n)
            for j,p,ph,rh in rows:
                A.require(ph==A.digest(msg) and rh==A.digest(B.payload(c,msg,k,g,j)),'DBSA sample hash mismatch')
            samples[g]=[r[1] for r in rows]
        for g in gs:
            raw.setdefault(g,[]).append(B.energy(samples[B.FULL],samples[g]))
            adj.setdefault(g,[]).append(adjusted_energy(samples[B.FULL],samples[g]))
    order=sorted(raw,key=lambda g:(-np.mean(raw[g]),g))
    A.require(order==s['candidate_global_order'],'DBSA ranking mismatch')
    return order,sorted(adj,key=lambda g:(-np.mean(adj[g]),g)),{g:float(np.mean(adj[g])) for g in order}

def plans(records,keys,c,orders):
    # Same effective set for an admission is evaluated once across policies. Seeds are distinct from EXP-A except full prompt reuse.
    conditions={}; mapping={}
    for k in keys:
        gs=set(B.groups(records[k],c)); full=A.prompt_for(records[k],c['view'],c['granularity'],c['cutoff_hours']); fullhash=A.digest(full)
        for strategy,order in orders.items():
            for n in LEVELS:
                retained=set(order[:n]) & gs
                msg=A.prompt_for(records[k],c['view'],c['granularity'],c['cutoff_hours'],retained)
                ph=A.digest(msg); mapping[k,strategy,n]=(ph,len(retained)); conditions[k,ph]=(msg,ph==fullhash)
    return conditions,mapping

def request(c,k,ph,msg,isfull,j):
    p=A.make_payload(c,msg,k,'stochastic',j)
    if not isfull: p['seed']=A.call_seed(c['seed'],k,'retention:'+ph,j)
    return p

def open_db(path):
    db=sqlite3.connect(path); db.execute('PRAGMA synchronous=FULL')
    db.executescript('''CREATE TABLE IF NOT EXISTS samples(s INTEGER,h INTEGER,ph TEXT,rep INTEGER,p REAL CHECK(p BETWEEN 0 AND 1),rh TEXT,pt INTEGER,ct INTEGER,origin TEXT,PRIMARY KEY(s,h,ph,rep)); CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY,s INTEGER,h INTEGER,ph TEXT,rep INTEGER,error TEXT,seconds REAL,pt INTEGER,ct INTEGER);''')
    return db

_local=threading.local()
def worker(c,task):
    k,ph,j,payload=task
    if not hasattr(_local,'client'): _local.client=A.LocalClient(c['base_url'],180)
    attempts=[]; prob=None
    for jtry in range(3):
        prob,err,u,sec=_local.client.predict(payload)
        attempts.append((err,sec,A.count_tokens(u,'prompt_tokens'),A.count_tokens(u,'completion_tokens')))
        if err is None or err in ('http_400','http_401','http_403','http_404','http_422'): break
        if jtry<2: time.sleep(2**jtry)
    return task,prob,attempts

def commit(db,result):
    (k,ph,j,payload),p,attempts=result
    with db:
        for err,sec,pt,ct in attempts:
            db.execute('INSERT INTO attempts(s,h,ph,rep,error,seconds,pt,ct) VALUES(?,?,?,?,?,?,?,?)',(*k,ph,j,err,sec,pt,ct))
        err,sec,pt,ct=attempts[-1]
        if err is None:
            db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?)',(*k,ph,j,p,A.digest(payload),pt,ct,'new'))
    return err is None

def execute(db,c,tasks,workers):
    # Bounded batches preserve prompt locality. Only the main thread accesses SQLite.
    done=0; failures=0; started=time.monotonic(); interrupted=False
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(tasks),workers):
            futures=[pool.submit(worker,c,t) for t in tasks[start:start+workers]]; committed=set()
            try:
                for future in cf.as_completed(futures):
                    ok=commit(db,future.result()); committed.add(future); done+=1; failures+=not ok
            except KeyboardInterrupt:
                # Drain the current batch and save only results not already committed.
                for future in futures:
                    if future not in committed:
                        r=future.result(); k,ph,j,_=r[0]
                        if not db.execute('SELECT 1 FROM samples WHERE s=? AND h=? AND ph=? AND rep=?',(*k,ph,j)).fetchone():
                            ok=commit(db,r); done+=1; failures+=not ok
                interrupted=True; break
            if done%100<workers or done==len(tasks) or failures:
                print(f'New slots attempted: {done}/{len(tasks)}; failures: {failures}; throughput: {done/max(time.monotonic()-started,1e-9):.2f}/s',flush=True)
            if failures: break
    return {'attempted':done,'failures':failures,'wall_seconds':time.monotonic()-started,'workers':workers,'interrupted':interrupted}

def summarize(db,keys,mapping,orders,labels,n,out):
    from scipy.stats import spearmanr
    samples={}
    for s,h,ph,j,p,pt in db.execute('SELECT s,h,ph,rep,p,pt FROM samples ORDER BY rep'):
        samples.setdefault(((s,h),ph),[]).append((j,p,pt))
    def get(k,strategy,level):
        ph,_=mapping[k,strategy,level]; vals=samples.get((k,ph),[])
        return vals if [v[0] for v in vals]==list(range(n)) else None
    complete=[k for k in keys if all(get(k,s,l) is not None for s in orders for l in LEVELS)]
    rows=[]; curves=[]; selection=None
    for strategy in orders:
        for level in LEVELS:
            ys=[]; ps=[]; refs=[]; energies=[]; tokens=[]; ref_tokens=[]
            for k in complete:
                vals=get(k,strategy,level); full=get(k,strategy,17); x=[v[1] for v in vals]; y=[v[1] for v in full]
                p=float(np.mean(x)); q=float(np.mean(y)); ps.append(p); refs.append(q); ys.append(labels[k]); energies.append(B.energy(x,y))
                t=float(np.mean([v[2] for v in vals])) if all(v[2] is not None for v in vals) else None
                ft=float(np.mean([v[2] for v in full])) if all(v[2] is not None for v in full) else None
                if t is not None and ft is not None: tokens.append(t); ref_tokens.append(ft)
                rows.append({'subject_id':k[0],'hadm_id':k[1],'strategy':strategy,'k':level,'actual_groups':mapping[k,strategy,level][1],'probability':p,'full_probability':q,'label':labels[k],'prompt_tokens':t})
            met=A.evaluate(ys,ps,len(keys)); rho=float(spearmanr(ps,refs).statistic) if len(set(ps))>1 and len(set(refs))>1 else None
            met={k:v for k,v in met.items() if k not in ('calibration','reliability_bins')}
            curves.append({'strategy':strategy,'k':level,'group_fraction':level/17,'metrics':met,'mean_abs_difference':float(np.mean(np.abs(np.asarray(ps)-refs))) if ps else None,'mean_empirical_energy':float(np.mean(energies)) if ps else None,'spearman_vs_full':rho if rho is None or math.isfinite(rho) else None,'reported_prompt_token_reduction':1-sum(tokens)/sum(ref_tokens) if ref_tokens and sum(ref_tokens)>0 else None,'paired_token_admissions':len(tokens)})
    if len(complete)==len(keys) and len({labels[k] for k in keys})==2:
        base=next(r for r in curves if r['strategy']=='dbsa' and r['k']==17)['metrics']; passing=[]
        for r in curves:
            m=r['metrics']; r['meets_exploratory_gate']=r['mean_abs_difference']<=.05 and m['auroc']>=base['auroc']-.03 and m['brier']<=base['brier']+.01
            if r['strategy']=='dbsa' and r['meets_exploratory_gate']: passing.append(r['k'])
        selection=min(passing) if passing else 17
    if rows:
        with (out/'admission_retention.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report={'status':'PASS_DEVELOPMENT_ONLY' if len(complete)==len(keys) else 'PARTIAL','complete_admissions':len(complete),'expected_admissions':len(keys),'selection_candidate_dbsa_k':selection,'selection_gate':{'mae_max':.05,'auroc_drop_max':.03,'brier_increase_max':.01},'curves':curves,'limitations':['Exploratory fixed thresholds, not equivalence tests or conformal guarantees. Full fallback k=17.','One fixed random global order and one investigator-defined clinical order; random baseline not a distribution over orders.','Three draws per condition: empirical energy is noisy and positively biased; no permutation significance claims.','Complete paired admissions only; incomplete runs do not choose k.','Reported prompt tokens include full task/template overhead, not necessarily uncached tokens.','Selection cohort is development data, not independent formal test.']}
    return report


def _model_identity(model):
    import copy
    identity = copy.deepcopy(model)
    identity.get("meta", {}).pop("n_ctx", None)
    return identity

def main():
    p=argparse.ArgumentParser(); p.add_argument('--cohort-name',default='clinicrealm_200'); p.add_argument('--cutoff-hours',type=int,default=24); p.add_argument('--data-root',type=Path,default=Path('/data/mimiciv')); p.add_argument('--baseline-run',default='qwen4_baseline_v1'); p.add_argument('--dbsa-run',default='qwen4_dbsa_v1'); p.add_argument('--dbsa-report',default='adaptive_n30_r10_p999'); p.add_argument('--run-name',default='qwen4_retention_v1'); p.add_argument('--max-patients',type=int,default=60); p.add_argument('--workers',type=int,default=2); p.add_argument('--benchmark-workers',type=int,nargs='+',help='Compare concurrency on disjoint real slots, then use fastest for remaining work'); p.add_argument('--benchmark-slots',type=int,default=60); p.add_argument('--max-new-calls',type=int); p.add_argument('--analyze-only',action='store_true'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: selftest(); return 0
    os.umask(0o077); A.require(a.max_patients>0 and 1<=a.workers<=8 and (a.max_new_calls is None or a.max_new_calls>0),'Invalid counts'); A.require(a.benchmark_slots>0 and (a.benchmark_workers is None or (all(1<=w<=8 for w in a.benchmark_workers) and len(set(a.benchmark_workers))==len(a.benchmark_workers))),'Invalid benchmark settings'); A.require(all(re.fullmatch('[A-Za-z0-9_-]+',v) for v in (a.cohort_name,a.baseline_run,a.dbsa_run,a.dbsa_report,a.run_name)),'Invalid name')
    import pandas as pd
    root=a.data_root.resolve()
    if root.is_relative_to(Path('/data')):
        m=subprocess.check_output(['findmnt','-rn','-M','/data','-o','UUID,OPTIONS'],text=True).strip().split(maxsplit=1); A.require(len(m)==2 and m[0]=='9dbd1d4e-62da-42ed-bf34-4eecf71da5cd' and 'rw' in m[1].split(',') and not set(m[1].split(','))&{'emergency_ro','shutdown'},'Unexpected SSD mount')
    base=root/'derived/temporal_clinical'/f'{a.cohort_name}_{a.cutoff_hours}h'; f=base/'preprocessing_freeze_v1'; prev=base/'experiments/exp_a'/a.baseline_run; bp=base/'experiments/exp_b'/a.dbsa_run; c=A.read_json(prev/'manifest.json'); s=A.read_json(f/'summary.json'); bs=A.read_json(bp/a.dbsa_report/'summary.json'); bm=A.read_json(bp/'manifest.json'); plan=A.read_json(bp/'adaptive_patient_plan_v1.json')
    A.require(s['status']=='PASS_DEVELOPMENT_ONLY' and c['freeze_summary_sha256']==A.sha(f/'summary.json') and c['frozen_output_sha256']==s['output_sha256'],'Freeze mismatch')
    for name,h in s['output_sha256'].items(): A.require(Path(name).name==name and A.sha(f/name)==h,'Frozen artifact mismatch')
    A.require(c['renderer_sha256']==A.sha(A.renderer.__file__) and c['runner_sha256']==A.sha(A.__file__) and c['system_prompt']==A.SYSTEM and c['task_template']==A.TASK and c['cutoff_hours']==a.cutoff_hours and c['cohort_name']==a.cohort_name,'EXP-A implementation mismatch')
    A.require(A.read_json(prev/'summary.json')['status']=='PASS_DEVELOPMENT_ONLY' and c['view']=='baseline' and c['granularity']=='broad' and c['send_seed'] and c['repeats']==3 and not c['thinking_requested'],'Expected seeded nonthinking EXP-A')
    A.require(bs['status']=='PASS_DEVELOPMENT_ONLY' and bs['complete_admissions']==bs['expected_admissions'] and bs['valid_slots']==bs['expected_slots'] and bm['baseline_manifest_sha256']==A.sha(prev/'manifest.json') and plan['baseline_manifest_sha256']==bm['baseline_manifest_sha256'] and bs['selection_plan_sha256']==A.sha(bp/'adaptive_patient_plan_v1.json') and bs['adaptive_code_sha256']==A.sha(B.__file__),'DBSA provenance mismatch')
    records=A.unique_dict([json.loads(l) for l in (f/'patient_records.jsonl').read_text().splitlines()],'records'); parts=A.unique_dict(pd.read_parquet(f/'pilot_partitions.parquet').to_dict('records'),'partitions'); A.require(set(records)==set(parts),'Partition mismatch')
    dev={k for k in records if parts[k]['partition']=='pilot_development'}; hold=set(records)-dev; A.require(not ({k[0] for k in dev}&{k[0] for k in hold}),'Subject overlap')
    plan_keys=[tuple(k) for k in plan['order']]; A.require(len(plan_keys)==len(dev) and set(plan_keys)==dev,'DBSA plan mismatch'); bkeys=plan_keys[:bs['complete_admissions']]
    with ro(bp/'predictions.sqlite') as bdb: order,adjusted,adj=orders_from_b(bdb,bkeys,records,c,bs)
    A.require(set(order)==set(CLINICAL) and len(order)==17,'Unexpected group universe'); rand=sorted(order); random.Random(c['seed']+1).shuffle(rand)
    orders={'dbsa':order,'clinical':CLINICAL,'random':rand}
    candidates=sorted(k for k in dev if k[0] not in {j[0] for j in bkeys}); random.Random(c['seed']+2).shuffle(candidates); A.require(len(candidates)>=a.max_patients,'Insufficient disjoint development admissions'); keys=candidates[:a.max_patients]
    conditions,mapping=plans(records,keys,c,orders); n=c['repeats']; out=base/'experiments/exp_c'/a.run_name; out.mkdir(parents=True,exist_ok=True)
    config={'baseline_manifest_sha256':A.sha(prev/'manifest.json'),'dbsa_manifest_sha256':A.sha(bp/'manifest.json'),'dbsa_report_sha256':A.sha(bp/a.dbsa_report/'summary.json'),'selection_plan_sha256':A.sha(bp/'adaptive_patient_plan_v1.json'),'code_sha256':A.sha(__file__),'adaptive_code_sha256':A.sha(B.__file__),'orders':orders,'null_adjusted_order_diagnostic':adjusted,'keys':[list(k) for k in keys],'levels':list(LEVELS),'repeats':n,'selection_gate':{'mae_max':.05,'auroc_drop_max':.03,'brier_increase_max':.01}}
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); mf=out/'manifest.json'; dp=out/'predictions.sqlite'
        if mf.exists(): A.require(A.read_json(mf)==config,'Run identity changed; use new run name')
        else: A.require(not dp.exists(),'Orphan checkpoint'); A.atomic_json(mf,config)
        db=open_db(dp); tasks=[]; reused=0; imported=0
        expected={(k[0],k[1],ph,j) for k,ph in conditions for j in range(n)}
        A.require(all(tuple(r) in expected for r in db.execute('SELECT s,h,ph,rep FROM samples')),'Unexpected retention checkpoint slot')
        with ro(prev/'predictions.sqlite') as old:
            for (k,ph),(msg,isfull) in conditions.items():
                for j in range(n):
                    payload=request(c,k,ph,msg,isfull,j); rh=A.digest(payload); args=(*k,ph,j)
                    row=db.execute('SELECT rh FROM samples WHERE s=? AND h=? AND ph=? AND rep=?',args).fetchone()
                    if row: A.require(row==(rh,),'Retention checkpoint mismatch'); reused+=1; continue
                    if isfull:
                        row=old.execute("SELECT probability,prompt_sha256,request_sha256,prompt_tokens,completion_tokens FROM successes WHERE subject_id=? AND hadm_id=? AND mode='stochastic' AND repetition=?",(*k,j)).fetchone(); A.require(row is not None and row[1:3]==(ph,rh),'EXP-A sample mismatch')
                        with db: db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?)',(*args,row[0],rh,row[3],row[4],'exp_a'))
                        imported+=1
                    else: tasks.append((k,ph,j,payload))
        # conditions insertion order keeps identical prompts adjacent; no patient identifiers printed.
        print(f'Unique planned slots: {len(conditions)*n}; existing: {reused}; imported full: {imported}; remaining new: {len(tasks)}; workers: {a.workers}',flush=True)
        op=None
        if not a.analyze_only and tasks:
            A.require(_model_identity(A.LocalClient(c['base_url'],180).model_info(c['model'])) == _model_identity(c['advertised_model']),'Advertised model changed')
            tasks=tasks[:a.max_new_calls]; workers=a.workers; trials=[]; offset=0
            if a.benchmark_workers and len(tasks)>=a.benchmark_slots*len(a.benchmark_workers):
                # Use only needed inference slots, not throwaway benchmark calls.
                for w in a.benchmark_workers:
                    trial=execute(db,c,tasks[offset:offset+a.benchmark_slots],w); trials.append(trial); offset+=trial['attempted']
                    if trial['failures'] or trial['interrupted']: break
                if all(not t['failures'] and not t['interrupted'] for t in trials):
                    workers=max(trials,key=lambda t:t['attempted']/max(t['wall_seconds'],1e-9))['workers']
                    print(f'Exploratory throughput benchmark selected {workers} workers (different prompts/cache states; not a controlled comparison).',flush=True)
            tail=None
            if offset<len(tasks) and all(not t['failures'] and not t['interrupted'] for t in trials): tail=execute(db,c,tasks[offset:],workers)
            op={'benchmark_trials':trials,'selected_workers':workers,'remaining_work':tail} 
        labels0=A.unique_dict(pd.read_parquet(f/'pilot_outcomes.parquet').to_dict('records'),'outcomes'); A.require(set(labels0)==set(records) and all(v['label'] in (0,1) for v in labels0.values()),'Outcome mismatch')
        report=summarize(db,keys,mapping,orders,{k:int(labels0[k]['label']) for k in keys},n,out); report.update({'orders':orders,'null_adjusted_order_diagnostic':adjusted,'null_adjusted_mean_energy':adj,'unique_planned_slots':len(conditions)*n,'valid_slots':db.execute('SELECT count(*) FROM samples').fetchone()[0],'operational_this_run':op}); A.atomic_json(out/'summary.json',report); print(json.dumps(report,indent=2,allow_nan=False),flush=True); db.close(); print('Saved:',out)
    return 0 if report['status']=='PASS_DEVELOPMENT_ONLY' else 2

def selftest():
    assert abs(adjusted_energy([0,0],[1,1])-4/3)<1e-10
    r={'subject_id':12345678,'hadm_id':87654321,'blocks':[{'layer':'strict','broad':g,'fine':'x','text':'synthetic '+g} for g in CLINICAL]}; k=A.key(r); c={'view':'baseline','granularity':'broad','cutoff_hours':24,'model':'mock','generation':{'stochastic':{'temperature':.7,'top_p':.95,'top_k':40,'min_p':.02}},'max_tokens':768,'seed':42,'send_seed':True,'response_format':'json_object'}
    cond,mp=plans({k:r},[k],c,{'dbsa':CLINICAL,'random':CLINICAL[::-1],'clinical':CLINICAL}); assert len(cond)==10 and mp[k,'dbsa',0]==mp[k,'random',0] and mp[k,'dbsa',17]==mp[k,'random',17]
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        db=open_db(Path(tmp)/'test.sqlite'); ph=mp[k,'dbsa',3][0]; msg,full=cond[k,ph]; payload=request(c,k,ph,msg,full,0); assert payload['chat_template_kwargs']['enable_thinking'] is False
        commit(db,((k,ph,0,payload),.2,[(None,.1,100,12)])); assert db.execute('SELECT count(*) FROM samples').fetchone()[0]==1; db.close()
    print('Synthetic retention, null adjustment, request and checkpoint tests: PASS')

if __name__=='__main__': sys.exit(main())
