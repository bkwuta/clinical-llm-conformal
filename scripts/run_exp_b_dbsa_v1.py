#!/usr/bin/env python3
"""Development-only group deletion DBSA, using frozen EXP-A settings."""
import argparse, collections, csv, fcntl, json, os, re, sqlite3, sys, time
from pathlib import Path
import numpy as np
import run_exp_a_baseline_v1 as A

FULL='__full__'

def energy(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    return max(0.,float(2*np.abs(x[:,None]-y).mean()-np.abs(x[:,None]-x).mean()-np.abs(y[:,None]-y).mean()))

def test(x,y,B,seed):
    z=np.r_[x,y]; n=len(x); rng=np.random.default_rng(seed); obs=energy(x,y)
    # Vectorized permutation batches; biased empirical energy statistic (not its square root).
    d=np.abs(z[:,None]-z); m=len(y); exceed=0
    for start in range(0,B,128):
        ix=np.argsort(rng.random((min(128,B-start),len(z))),axis=1)[:,:n]
        w=np.full((len(ix),len(z)),-1/m); np.put_along_axis(w,ix,1/n,axis=1)
        vals=-np.einsum('bi,ij,bj->b',w,d,w)
        exceed+=int(np.sum(vals>=obs-1e-12))
    return obs,(1+exceed)/(B+1)

def groups(r,c):
    layers={'strict':{'strict'},'baseline':{'strict','context'},'expanded':{'strict','context','history_proxy','initiation_proxy'}}[c['view']]
    return sorted({b['broad'] if c['granularity']=='broad' else b['broad']+'/'+b['fine'] for b in r['blocks'] if b['layer'] in layers})

def payload(c,msg,k,g,j):
    p=A.make_payload(c,msg,k,'stochastic',j)
    if g!=FULL and c['send_seed']: p['seed']=A.call_seed(c['seed'],k,'ablate:'+g,j)
    return p

def selftest():
    assert energy([0,0],[1,1])==2 and energy([0,1],[0,1])==0
    assert test([.2]*10,[.2]*10,99,0)==(0,1)
    assert test([0]*10,[1]*10,999,3)[1]<.01
    r={'subject_id':1,'hadm_id':2,'blocks':[{'layer':'strict','broad':'A','fine':'a','text':'one'},{'layer':'context','broad':'B','fine':'b','text':'two'}]}
    c={'view':'baseline','granularity':'broad'}; assert groups(r,c)==['A','B']
    assert '[A]' not in A.prompt_for(r,'baseline','broad',24,{'B'})[1]['content']
    print('Synthetic energy, permutation and perturbation tests: PASS')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cohort-name',default='clinicrealm_200'); ap.add_argument('--cutoff-hours',type=int,default=24); ap.add_argument('--data-root',type=Path,default=Path('/data/mimiciv')); ap.add_argument('--baseline-run',default='qwen4_baseline_v1'); ap.add_argument('--run-name',default='qwen4_dbsa_v1'); ap.add_argument('--repeats',type=int,default=10); ap.add_argument('--permutations',type=int,default=999); ap.add_argument('--max-new-calls',type=int); ap.add_argument('--self-test',action='store_true'); ap.add_argument('--analyze-only',action='store_true'); a=ap.parse_args()
    if a.self_test: selftest(); return 0
    os.umask(0o077); A.require(a.repeats>=2 and a.permutations>=99 and (a.max_new_calls is None or a.max_new_calls>0),'Invalid counts'); A.require(all(re.fullmatch('[A-Za-z0-9_-]+',v) for v in (a.cohort_name,a.baseline_run,a.run_name)),'Invalid name')
    import pandas as pd, subprocess
    root=a.data_root.resolve()
    if root.is_relative_to(Path('/data')):
        m=subprocess.check_output(['findmnt','-rn','-M','/data','-o','UUID,OPTIONS'],text=True).strip().split(maxsplit=1); A.require(len(m)==2 and m[0]=='9dbd1d4e-62da-42ed-bf34-4eecf71da5cd' and 'rw' in m[1].split(',') and not set(m[1].split(','))&{'emergency_ro','shutdown'},'Unexpected SSD mount')
    base=root/'derived/temporal_clinical'/f'{a.cohort_name}_{a.cutoff_hours}h'; f=base/'preprocessing_freeze_v1'; prev=base/'experiments/exp_a'/a.baseline_run; c=A.read_json(prev/'manifest.json'); s=A.read_json(f/'summary.json')
    A.require(s['status']=='PASS_DEVELOPMENT_ONLY' and c['freeze_summary_sha256']==A.sha(f/'summary.json') and c['frozen_output_sha256']==s['output_sha256'],'Freeze mismatch')
    for name,h in s['output_sha256'].items(): A.require(Path(name).name==name and A.sha(f/name)==h,'Frozen artifact mismatch')
    A.require(c['renderer_sha256']==A.sha(A.renderer.__file__) and c['runner_sha256']==A.sha(A.__file__) and c['system_prompt']==A.SYSTEM and c['task_template']==A.TASK and c['cutoff_hours']==a.cutoff_hours and c['cohort_name']==a.cohort_name,'EXP-A implementation mismatch')
    A.require(A.read_json(prev/'summary.json')['status']=='PASS_DEVELOPMENT_ONLY' and c['view']=='baseline' and c['granularity']=='broad' and c['send_seed'],'Expected complete seeded baseline/broad EXP-A')
    records=A.unique_dict([json.loads(l) for l in (f/'patient_records.jsonl').read_text().splitlines()],'records'); parts=A.unique_dict(pd.read_parquet(f/'pilot_partitions.parquet').to_dict('records'),'partitions'); A.require(set(records)==set(parts),'Partition mismatch'); selected=sorted(k for k in records if parts[k]['partition']=='pilot_development'); A.require(not ({k[0] for k in selected}&{k[0] for k in records if k not in selected}),'Subject overlap')
    out=base/'experiments/exp_b'/a.run_name; out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config={'baseline_manifest_sha256':A.sha(prev/'manifest.json'),'code_sha256':A.sha(__file__),'partition':'pilot_development','method':'scalar_energy_group_deletion_v1'}
        mf=out/'manifest.json'; dp=out/'predictions.sqlite'
        if mf.exists(): A.require(A.read_json(mf)==config,'Run configuration changed')
        else: A.require(not dp.exists(),'Orphan checkpoint'); A.atomic_json(mf,config)
        db=sqlite3.connect(dp); db.execute('PRAGMA synchronous=FULL'); db.executescript('''CREATE TABLE IF NOT EXISTS samples(subject_id INTEGER,hadm_id INTEGER,condition TEXT,rep INTEGER,p REAL CHECK(p BETWEEN 0 AND 1),prompt_hash TEXT,request_hash TEXT,origin TEXT,PRIMARY KEY(subject_id,hadm_id,condition,rep)); CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY,subject_id INTEGER,hadm_id INTEGER,condition TEXT,rep INTEGER,error TEXT,seconds REAL,prompt_tokens INTEGER,completion_tokens INTEGER);''')
        old=sqlite3.connect((prev/'predictions.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        client=None if a.analyze_only else A.LocalClient(c['base_url'],180)
        if client: A.require(client.model_info(c['model'])==c['advertised_model'],'Advertised model changed')
        planned=sum((1+len(groups(records[k],c)))*a.repeats for k in selected); print('Planned slots:',planned,flush=True); new=0; imported=0; failed=0; stop=False
        try:
            for k in selected:
                gs=groups(records[k],c)
                for g in [FULL]+gs:
                    msg=A.prompt_for(records[k],c['view'],c['granularity'],a.cutoff_hours,None if g==FULL else set(gs)-{g})
                    for j in range(a.repeats):
                        p=payload(c,msg,k,g,j); ph,rh=A.digest(msg),A.digest(p); args=(*k,g,j)
                        row=db.execute('SELECT prompt_hash,request_hash FROM samples WHERE subject_id=? AND hadm_id=? AND condition=? AND rep=?',args).fetchone()
                        if row: A.require(row==(ph,rh),'Checkpoint mismatch'); continue
                        if g==FULL and j<c['repeats']:
                            row=old.execute("SELECT probability,prompt_sha256,request_sha256 FROM successes WHERE subject_id=? AND hadm_id=? AND mode='stochastic' AND repetition=?",(*k,j)).fetchone(); A.require(row is not None and row[1:]==(ph,rh),'Baseline sample mismatch')
                            with db: db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?)',(*args,row[0],ph,rh,'exp_a'))
                            imported+=1; continue
                        if a.analyze_only: continue
                        if a.max_new_calls is not None and new>=a.max_new_calls: stop=True; break
                        new+=1
                        for retry in range(3):
                            prob,err,usage,sec=client.predict(p)
                            with db:
                                db.execute('INSERT INTO attempts(subject_id,hadm_id,condition,rep,error,seconds,prompt_tokens,completion_tokens) VALUES(?,?,?,?,?,?,?,?)',(*args,err,sec,A.count_tokens(usage,'prompt_tokens'),A.count_tokens(usage,'completion_tokens')))
                                if err is None: db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?)',(*args,prob,ph,rh,'new'))
                            if err is None: break
                            if err in ('http_400','http_401','http_403','http_404','http_422'): raise RuntimeError('API rejected request: '+err)
                            time.sleep(min(2**retry,5))
                        if err is not None: failed+=1; stop=True; break
                        if new%100==0: print('New slots:',new,'imported:',imported,flush=True)
                    if stop: break
                if stop: break
        except KeyboardInterrupt: print('Interrupted; checkpoint retained',flush=True)
        finally: old.close()
        rows=[]; complete_patients=0; valid=0
        for k in selected:
            gs=groups(records[k],c); samples={g:[r[0] for r in db.execute('SELECT p FROM samples WHERE subject_id=? AND hadm_id=? AND condition=? AND rep<? ORDER BY rep',(*k,g,a.repeats))] for g in [FULL]+gs}; valid+=sum(map(len,samples.values()))
            if any(len(v)!=a.repeats for v in samples.values()): continue
            complete_patients+=1; local=[]
            for g in gs:
                x,y=samples[FULL],samples[g]; e,pv=test(x,y,a.permutations,A.call_seed(c['seed'],k,'perm:'+g,a.repeats)); local.append({'subject_id':k[0],'hadm_id':k[1],'group':g,'energy':e,'p_value':pv,'mean_shift_removed_minus_full':float(np.mean(y)-np.mean(x))})
            local.sort(key=lambda r:(-r['energy'],r['group'])); vals=sorted(r['p_value'] for r in local); adj={}; running=0
            for i,v in enumerate(vals): running=max(running,min(1,(len(vals)-i)*v)); adj.setdefault(v,running)
            for i,r in enumerate(local): r['rank']=i+1; r['holm_p']=adj[r['p_value']]; rows.append(r)
        aggregate=[]
        for g in sorted({g for k in selected for g in groups(records[k],c)}):
            rr=[r for r in rows if r['group']==g]; eligible=sum(g in groups(records[k],c) for k in selected)
            if rr: aggregate.append({'group':g,'available_admissions':eligible,'evaluated_admissions':len(rr),'mean_energy':float(np.mean([r['energy'] for r in rr])),'median_energy':float(np.median([r['energy'] for r in rr])),'mean_rank':float(np.mean([r['rank'] for r in rr])),'top3_fraction':float(np.mean([r['rank']<=3 for r in rr])),'holm_significant_fraction':float(np.mean([r['holm_p']<=.05 for r in rr])),'mean_signed_shift':float(np.mean([r['mean_shift_removed_minus_full'] for r in rr]))})
        aggregate.sort(key=lambda r:(-r['mean_energy'],r['group'])); complete=valid==planned and complete_patients==len(selected)
        for name,data in [('patient_sensitivity.csv',rows),('group_sensitivity.csv',aggregate)]:
            with (out/name).open('w') as ff:
                if data: w=csv.DictWriter(ff,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
        summary={'status':'PASS_DEVELOPMENT_ONLY' if complete else 'PARTIAL','repeats':a.repeats,'permutations':a.permutations,'expected_slots':planned,'valid_slots':valid,'complete_admissions':complete_patients,'expected_admissions':len(selected),'new_failed_slots':failed,'total_api_attempts':db.execute('SELECT count(*) FROM attempts').fetchone()[0],'total_api_seconds':db.execute('SELECT coalesce(sum(seconds),0) FROM attempts').fetchone()[0],'group_sensitivity':aggregate,'candidate_global_order': [r['group'] for r in aggregate] if complete else None,'limitations':['Group deletion and scalar probability are adaptations; no token substitutions or embeddings.','Permutation inference assumes exchangeable independent draws; shared full samples induce dependent group tests. Holm adjustment within patient only.','Available-case means are descriptive, not a global retain level; no outcome labels used.','Partial runs analyze complete patients only; no global order until complete.','No formal conformal guarantee or independent test.']}; A.atomic_json(out/'summary.json',summary); db.close(); print(json.dumps(summary,indent=2)); return 0 if complete else 2
if __name__=='__main__': sys.exit(main())
