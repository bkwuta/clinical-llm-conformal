#!/usr/bin/env python3
"""Read-only clinical workload benchmark; owns only the servers it starts."""
import argparse, concurrent.futures as cf, contextlib, copy, json, math, os, random, signal, socket, sqlite3, statistics, subprocess, threading, time
from pathlib import Path
import run_exp_a_baseline_v1 as A

CONFIGS=[(131072,1),(131072,2),(131072,4),(65536,1),(65536,2),(65536,4)]

def identity(m):
    m=copy.deepcopy(m); m.get('meta',{}).pop('n_ctx',None); return m

def percentile(xs,q):
    if not xs:return None
    xs=sorted(xs); i=(len(xs)-1)*q; lo=int(i); return xs[lo]+(xs[min(lo+1,len(xs)-1)]-xs[lo])*(i-lo)

def payload(c,k,msg,j):
    p=A.make_payload(c,msg,k,'stochastic',j)
    full=A.prompt_for(RECORDS[k],c['view'],c['granularity'],c['cutoff_hours'])
    if A.digest(msg)!=A.digest(full): p['seed']=A.call_seed(c['seed'],k,'retention:'+A.digest(msg),j)
    return p

RECORDS={}
def load_work(a):
    import pandas as pd
    base=a.data_root/'derived/temporal_clinical'/f'{a.cohort_name}_{a.cutoff_hours}h'; f=base/'preprocessing_freeze_v1'; ap=base/'experiments/exp_a'/a.baseline_run; cp=base/'experiments/exp_c'/a.retention_run
    c=A.read_json(ap/'manifest.json'); cm=A.read_json(cp/'manifest.json'); s=A.read_json(f/'summary.json'); cs=A.read_json(cp/'summary.json')
    A.require(s['status']==cs['status']==A.read_json(ap/'summary.json')['status']=='PASS_DEVELOPMENT_ONLY','Expected completed development releases')
    A.require(cm['baseline_manifest_sha256']==A.sha(ap/'manifest.json') and c['freeze_summary_sha256']==A.sha(f/'summary.json') and c['frozen_output_sha256']==s['output_sha256'],'Manifest mismatch')
    for name,h in s['output_sha256'].items(): A.require(Path(name).name==name and A.sha(f/name)==h,'Frozen artifact mismatch')
    A.require(c['renderer_sha256']==A.sha(A.renderer.__file__) and c['runner_sha256']==A.sha(A.__file__) and c['system_prompt']==A.SYSTEM and c['task_template']==A.TASK and c['send_seed'] and not c['thinking_requested'] and c['cutoff_hours']==a.cutoff_hours and c['cohort_name']==a.cohort_name,'Baseline configuration mismatch')
    A.require(c['base_url']=='http://127.0.0.1:11435/v1' and c['view']=='baseline' and c['granularity']=='broad' and c['repeats']==3 and cm['repeats']==3,'Expected local seeded EXP-A and EXP-C settings')
    RECORDS.update(A.unique_dict([json.loads(x) for x in (f/'patient_records.jsonl').read_text().splitlines()],'records'))
    parts=A.unique_dict(pd.read_parquet(f/'pilot_partitions.parquet').to_dict('records'),'partitions')
    keys=[tuple(k) for k in cm['keys']]; A.require(len(set(keys))==len(keys) and all(parts[k]['partition']=='pilot_development' for k in keys),'Nondevelopment or duplicate admission')
    random.Random(c['seed']+31).shuffle(keys); A.require(len(keys)>=a.max_patients+1,'Not enough patients for separate warmup')
    order=cm['orders']['dbsa']; A.require(len(order)==len(set(order))==17 and order==cs['orders']['dbsa'],'Unexpected group order')
    tasks=[]; warm=[]; historical=[]
    with contextlib.closing(sqlite3.connect((cp/'predictions.sqlite').resolve().as_uri()+'?mode=ro',uri=True)) as db:
        for i,k in enumerate(keys[:a.max_patients+1]):
            for n in (17,5,12):
                msg=A.prompt_for(RECORDS[k],c['view'],c['granularity'],c['cutoff_hours'],None if n==17 else set(order[:n])); ph=A.digest(msg)
                for j in range(a.repetitions):
                    p=payload(c,k,msg,j); row=db.execute('SELECT rh,p FROM samples WHERE s=? AND h=? AND ph=? AND rep=?',(*k,ph,j)).fetchone()
                    A.require(row is not None and row[0]==A.digest(p),'EXP-C request mismatch; refusing to benchmark nonmatching prompts')
                    if i==a.max_patients: warm.append(p)
                    else: tasks.append(p); historical.append(row[1])
    return c,tasks,warm,historical

def port_free():
    with socket.socket() as s:
        s.settimeout(1); return s.connect_ex(('127.0.0.1',11435))!=0

@contextlib.contextmanager
def server(a,ctx,slots,c):
    A.require(port_free(),'Port 11435 occupied; stop existing server yourself')
    env=dict(os.environ,QWEN_CTX=str(ctx),QWEN_PARALLEL=str(slots),QWEN_PORT='11435',QWEN_CUDA=a.cuda,BEST_B='1024',BEST_UB='256')
    # Avoid persisting server logs that could contain clinical content.
    with open(os.devnull,'wb') as sink:
        p=subprocess.Popen(['bash',str(a.launcher)],env=env,stdout=sink,stderr=sink,start_new_session=True)
        try:
            deadline=time.monotonic()+a.startup_timeout; client=A.LocalClient(c['base_url'],3)
            while time.monotonic()<deadline:
                if p.poll() is not None: raise RuntimeError(f'Server exited during startup (code {p.returncode})')
                try: m=client.model_info(c['model'])
                except Exception: time.sleep(1); continue
                A.require(identity(m)==identity(c['advertised_model']),'Advertised model identity mismatch')
                A.require(m['meta']['n_ctx']==ctx//slots,'Unexpected context per slot')
                yield m; return
            raise RuntimeError('Server readiness timeout')
        finally:
            try: os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            try: p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL); p.wait()

def sample_memory(stop,rows):
    while not stop.is_set():
        gpu=None; ram=None
        try:
            v=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=3); gpu=max(map(int,v.splitlines()))
        except Exception: pass
        try:
            m={x.split(':')[0]:int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith(('MemTotal:','MemAvailable:'))}; ram=(m['MemTotal']-m['MemAvailable'])/1024
        except Exception: pass
        rows.append((gpu,ram)); stop.wait(.5)

local=threading.local()
def one(c,p):
    if not hasattr(local,'client'):local.client=A.LocalClient(c['base_url'],180)
    start=time.monotonic()
    try:
        r=local.client.request('/chat/completions',p); choice=r['choices'][0]
        A.require(choice['finish_reason']=='stop' and r.get('model',p['model'])==p['model'],'Invalid completion')
        prob=A.parse_probability(choice['message']['content']); u=r.get('usage',{}); t=r.get('timings',{}); details=u.get('prompt_tokens_details') or {}
        return dict(p=prob,latency=time.monotonic()-start,pt=A.count_tokens(u,'prompt_tokens'),ct=A.count_tokens(u,'completion_tokens'),cached=details.get('cached_tokens',t.get('cache_n')),prompt_n=t.get('prompt_n'),prompt_ms=t.get('prompt_ms'),predicted_n=t.get('predicted_n'),predicted_ms=t.get('predicted_ms'),reasoning=bool(choice['message'].get('reasoning_content') or choice['message'].get('reasoning')),error=None)
    except Exception as e: return dict(p=None,latency=time.monotonic()-start,error=type(e).__name__)

def batch(c,tasks,w):
    # Match EXP-C bounded batches and preserve submission order.
    out=[]; start=time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=w) as pool:
        for i in range(0,len(tasks),w):out.extend(pool.map(lambda p:one(c,p),tasks[i:i+w]))
    return out,time.monotonic()-start

def metrics(rows,wall,mem):
    good=[r for r in rows if r['error'] is None]; lat=[r['latency'] for r in good]
    def total(k):
        vals=[r.get(k) for r in good]; return sum(vals) if vals and all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0 for v in vals) else None
    def rate(n,t):
        x,y=total(n),total(t); return 1000*x/y if x is not None and y else None
    def peak(i):return max((r[i] for r in mem if r[i] is not None),default=None)
    return dict(attempted=len(rows),valid=len(good),failures=len(rows)-len(good),responses_with_reasoning_field=sum(r.get('reasoning',False) for r in good),wall_seconds=wall,requests_per_second=len(good)/wall,median_latency=percentile(lat,.5),p95_latency=percentile(lat,.95),prompt_tokens=total('pt'),completion_tokens=total('ct'),cached_tokens=total('cached'),reported_prefill_tokens_per_second=rate('prompt_n','prompt_ms'),reported_decode_tokens_per_second=rate('predicted_n','predicted_ms'),peak_sampled_gpu_mib=peak(0),peak_sampled_system_ram_mib=peak(1))

def compare(x,y):
    pairs=[(a,b) for a,b in zip(x,y) if a is not None and b is not None]; return dict(pairs=len(pairs),mae=statistics.mean(abs(a-b) for a,b in pairs) if pairs else None,exact_agreement=statistics.mean(a==b for a,b in pairs) if pairs else None)

def compare_conditions(x,y,reps):
    out={}
    for i,n in enumerate((17,5,12)):
        groups=[(x[j+i*reps:j+(i+1)*reps],y[j+i*reps:j+(i+1)*reps]) for j in range(0,len(x),3*reps)]
        a=[v for u,_ in groups for v in u]; b=[v for _,u in groups for v in u]
        means=[(statistics.mean(u),statistics.mean(v)) for u,v in groups if len(u)==len(v)==reps and all(t is not None for t in u+v)]
        out[str(n)]={'request_level':compare(a,b),'admission_mean_mae':statistics.mean(abs(u-v) for u,v in means) if means else None,'complete_admissions':len(means)}
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,default=Path('/data/mimiciv')); p.add_argument('--cohort-name',default='clinicrealm_200'); p.add_argument('--cutoff-hours',type=int,default=24); p.add_argument('--baseline-run',default='qwen4_baseline_v1'); p.add_argument('--retention-run',default='qwen4_retention_parallel_v1'); p.add_argument('--max-patients',type=int,default=10); p.add_argument('--repetitions',type=int,default=3); p.add_argument('--cuda',choices=['13.5','12.6'],default='13.5'); p.add_argument('--launcher',type=Path,default=Path.home()/'llm-bench/qwen4/run-qwen4-research.sh'); p.add_argument('--startup-timeout',type=int,default=240); p.add_argument('--output',type=Path,default=Path('benchmark_qwen4_results.json')); p.add_argument('--configs',nargs='+',choices=list('ABCDEF'),default=list('ABCDEF')); a=p.parse_args()
    os.umask(0o077); A.require(a.max_patients>0 and 1<=a.repetitions<=3 and a.launcher.is_file(),'Invalid settings or missing launcher'); A.require(len(set(a.configs))==len(a.configs) and a.configs[0]=='A','Start with reference A; no duplicates'); A.require(port_free(),'Stop existing Qwen server before running'); A.require(not a.output.exists(),'Output exists; choose a new --output')
    c,tasks,warm,historical=load_work(a); ref=None; report={'status':'RUNNING','measured_requests_per_config':len(tasks),'warmup_requests_per_config':len(warm),'cuda':a.cuda,'model':c['model'],'generation':c['generation']['stochastic'],'max_tokens':c['max_tokens'],'thinking_requested':False,'benchmark_code_sha256':A.sha(__file__),'launcher_sha256':A.sha(a.launcher),'payload_sequence_sha256':A.digest(tasks),'warmup_sequence_sha256':A.digest(warm),'results':[],'limitations':['Fixed submission order; actual execution order and cache placement may differ with concurrency.','GPU memory is device-wide sampled usage; RAM is system-wide used estimate.','Server timing and cache fields may be unavailable; rates are summed per-request timings, not aggregate GPU throughput.','One trial per configuration; probability agreement is diagnostic, not equivalence or conformal validity.','Reference uses research launcher with agent context and slot count, not agent reasoning default.','Saved full-information values originate from EXP-A; saved reduced-information values originate from EXP-C.','Reasoning check uses exposed response fields only; no hidden-state verification.','No retries: failures remain visible. Server output is discarded to avoid persisting clinical text.']}
    A.atomic_json(a.output,report)
    for name in a.configs:
        ctx,w=CONFIGS[ord(name)-65]; entry=dict(config=name,total_context=ctx,slots=w,workers=w); print(f'Config {name}: context={ctx}, slots={w}',flush=True)
        stop=threading.Event(); mem=[]; mon=threading.Thread(target=sample_memory,args=(stop,mem),daemon=True); mon.start()
        try:
            with server(a,ctx,w,c) as m:
                entry['advertised_context']=m['meta']['n_ctx']; print(f'  Ready; warming up with {len(warm)} requests',flush=True); wr,_=batch(c,warm,w); A.require(all(r['error'] is None and not r.get('reasoning') for r in wr),'Warmup failed or returned reasoning'); print(f'  Measuring {len(tasks)} requests',flush=True); rows,wall=batch(c,tasks,w); entry.update(metrics(rows,wall,mem)); vals=[r['p'] for r in rows]
                if name=='A' and entry['failures']==0 and entry['responses_with_reasoning_field']==0:ref=vals
                entry['versus_reference']=compare(vals,ref) if ref is not None else None; entry['versus_saved_exp_c']=compare(vals,historical); entry['by_retained_groups_vs_reference']=compare_conditions(vals,ref,a.repetitions) if ref is not None else None; entry['by_retained_groups_vs_saved_exp_c']=compare_conditions(vals,historical,a.repetitions); entry['status']='PASS' if entry['failures']==0 and entry['responses_with_reasoning_field']==0 else 'FAILED_REQUESTS_OR_REASONING'
        except Exception as e: entry.update(status='FAILED',error=str(e) if isinstance(e,RuntimeError) else type(e).__name__)
        finally: stop.set(); mon.join(timeout=5)
        report['results'].append(entry); A.atomic_json(a.output,report); print(json.dumps(entry,indent=2),flush=True)
    valid=[r for r in report['results'] if r['status']=='PASS']; report['status']='COMPLETE' if len(valid)==len(a.configs) else 'PARTIAL'; report['fastest_successful']=max(valid,key=lambda r:r['requests_per_second'])['config'] if valid else None; report['reference_available']=ref is not None; A.atomic_json(a.output,report); print(f'Saved aggregate report: {a.output}; fastest: {report["fastest_successful"]}')

if __name__=='__main__':main()
