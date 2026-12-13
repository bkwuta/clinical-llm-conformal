#!/usr/bin/env python3
"""EXP-A: full-information local LLM baseline, development-only, resumable."""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from clinical_llm_conformal.unified_representation import render
import clinical_llm_conformal.unified_representation as renderer

SYSTEM = ('You are estimating the probability of in-hospital mortality for a research task. '
          'Use only the provided clinical information available at the specified prediction landmark. '
          'Missing observations do not imply normal findings or absence of disease or treatment. '
          'Distinguish recorded observations from assumptions and proxy evidence. '
          'Return only a JSON object with exactly one field, mortality_probability, '
          'whose value is a numeric probability between 0 and 1 inclusive. '
          'Do not output explanations, markdown, or other fields.')
TASK = ('At the prediction landmark, estimate the probability that this patient dies during '
        'the current hospital admission after the landmark and before hospital discharge. '
        'The landmark is {hours} hours after first ICU admission. '
        'Clinical information follows:\n\n')
PARTITIONS = {'all', 'pilot_development', 'pilot_holdout'}
EPS = 1e-6


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def key(r):
    return int(r['subject_id']), int(r['hadm_id'])


def unique_dict(rows, name):
    out = {}
    for r in rows:
        k = key(r)
        require(k not in out, 'Duplicate admission in ' + name)
        out[k] = r
    return out


def prompt_for(record, view, granularity, hours, retain=None):
    body = render(record, view=view, granularity=granularity, retain=retain)
    require(not any(re.search(r'(?<!\d)' + str(x) + r'(?!\d)', body) for x in key(record)), 'Identifier found in rendered body')
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': TASK.format(hours=hours) + (body or '[No clinical information provided]')}]


def reject_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError('duplicate JSON key')
        out[k] = v
    return out


def parse_probability(content):
    if not isinstance(content, str):
        raise ValueError('non-string content')
    obj = json.loads(content, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(obj, dict) or set(obj) != {'mortality_probability'}:
        raise ValueError('unexpected JSON schema')
    p = obj['mortality_probability']
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError('invalid probability')
    return float(p)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LocalClient:
    def __init__(self, base, timeout):
        u = urllib.parse.urlsplit(base)
        require(u.scheme == 'http' and u.hostname in ('127.0.0.1', '::1') and u.port is not None
                and u.path.rstrip('/') == '/v1' and not u.username and not u.password
                and not u.query and not u.fragment, 'Endpoint must be literal loopback HTTP, with /v1')
        self.base = base.rstrip('/')
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={'Content-Type': 'application/json', 'Authorization': 'Bearer dummy'})
        with self.opener.open(req, timeout=self.timeout) as response:
            return json.load(response)

    def model_info(self, model):
        d = self.request('/models')
        found = [m for m in d['data'] if m.get('id') == model]
        require(len(found) == 1, 'Requested model identifier not uniquely present in local /v1/models')
        # Exclude volatile timestamps; keep any advertised architecture/quantization/context metadata.
        return {k: v for k, v in found[0].items() if k not in ('created',)}

    def predict(self, payload):
        t = time.perf_counter()
        usage = {}
        try:
            resp = self.request('/chat/completions', payload)
            if isinstance(resp.get('usage'), dict):
                usage = resp['usage']
            choice = resp['choices'][0]
            if resp.get('model') and resp['model'] != payload['model']:
                raise ValueError('returned model mismatch')
            if choice.get('finish_reason') != 'stop':
                return None, 'finish_reason_not_stop', usage, time.perf_counter() - t
            p = parse_probability(choice['message']['content'])
            return p, None, usage, time.perf_counter() - t
        except urllib.error.HTTPError as exc:
            return None, 'http_' + str(exc.code), usage, time.perf_counter() - t
        except (urllib.error.URLError, TimeoutError, OSError):
            return None, 'transport_error', usage, time.perf_counter() - t
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError):
            return None, 'invalid_response', usage, time.perf_counter() - t


def call_seed(seed, k, mode, repetition):
    return int(digest([seed, list(k), mode, repetition])[:8], 16) % (2**31 - 1)


def make_payload(config, messages, k, mode, repetition):
    g = config['generation'][mode]
    payload = {'model': config['model'], 'messages': messages, 'stream': False,
               'temperature': g['temperature'], 'top_p': g['top_p'], 'top_k': g['top_k'],
               'min_p': g['min_p'], 'max_tokens': config['max_tokens'],
               'chat_template_kwargs': {'enable_thinking': False}, 'reasoning_effort': 'none'}
    if config['send_seed']:
        payload['seed'] = call_seed(config['seed'], k, mode, repetition)
    if config['response_format'] == 'json_object':
        payload['response_format'] = {'type': 'json_object'}
    return payload


def open_db(path):
    db = sqlite3.connect(path)
    db.execute('PRAGMA synchronous=FULL')
    db.execute('PRAGMA journal_mode=DELETE')
    db.executescript('''
    CREATE TABLE IF NOT EXISTS successes (
      subject_id INTEGER NOT NULL, hadm_id INTEGER NOT NULL, mode TEXT NOT NULL,
      repetition INTEGER NOT NULL, probability REAL NOT NULL CHECK(probability BETWEEN 0 AND 1),
      prompt_sha256 TEXT NOT NULL, request_sha256 TEXT NOT NULL,
      latency_seconds REAL NOT NULL, prompt_tokens INTEGER, completion_tokens INTEGER,
      PRIMARY KEY(subject_id, hadm_id, mode, repetition));
    CREATE TABLE IF NOT EXISTS attempts (
      id INTEGER PRIMARY KEY, subject_id INTEGER NOT NULL, hadm_id INTEGER NOT NULL,
      mode TEXT NOT NULL, repetition INTEGER NOT NULL, success INTEGER NOT NULL,
      error TEXT, latency_seconds REAL NOT NULL, prompt_tokens INTEGER, completion_tokens INTEGER);
    ''')
    return db


def count_tokens(usage, name):
    x = usage.get(name)
    return x if isinstance(x, int) and not isinstance(x, bool) and x >= 0 else None


def run_slot(db, client, config, messages, k, mode, rep, retries):
    payload = make_payload(config, messages, k, mode, rep)
    ph, rh = digest(messages), digest(payload)
    found = db.execute('SELECT prompt_sha256,request_sha256 FROM successes WHERE subject_id=? AND hadm_id=? AND mode=? AND repetition=?', (*k, mode, rep)).fetchone()
    if found is not None:
        require(found == (ph, rh), 'Checkpoint prompt/request mismatch')
        return 'cached'
    for attempt in range(retries):
        p, err, usage, latency = client.predict(payload)
        pt, ct = count_tokens(usage, 'prompt_tokens'), count_tokens(usage, 'completion_tokens')
        with db:
            db.execute('INSERT INTO attempts(subject_id,hadm_id,mode,repetition,success,error,latency_seconds,prompt_tokens,completion_tokens) VALUES(?,?,?,?,?,?,?,?,?)', (*k, mode, rep, int(err is None), err, latency, pt, ct))
            if err is None:
                db.execute('INSERT INTO successes VALUES(?,?,?,?,?,?,?,?,?,?)', (*k, mode, rep, p, ph, rh, latency, pt, ct))
        if err is None:
            return 'success'
        if err in ('http_400', 'http_401', 'http_403', 'http_404', 'http_422'):
            # Usually configuration errors; do not spam the model with every patient's request.
            raise RuntimeError('Local API rejected the request (' + err + '); verify endpoint and generation settings. No response body printed.')
        if attempt + 1 < retries:
            time.sleep(min(2**attempt, 5))
    return 'failed'


def calibration(y, p):
    import numpy as np
    from scipy.special import expit, logit
    from scipy.optimize import brentq, minimize
    x = logit(np.clip(p, EPS, 1-EPS))
    y = np.asarray(y, dtype=float)
    if len(set(y)) < 2:
        return {'intercept_offset': None, 'joint_intercept': None, 'slope': None, 'note': 'one outcome class'}
    intercept = float(brentq(lambda b: float(np.sum(expit(x+b)-y)), -100., 100.))
    out = {'intercept_offset': intercept, 'joint_intercept': None, 'slope': None, 'note': None}
    if np.std(x) < 1e-10:
        out['note'] = 'constant predictions; slope unidentified'
        return out
    xp, xn = x[y == 1], x[y == 0]
    if xp.min() >= xn.max() or xn.min() >= xp.max():
        out['note'] = 'complete or quasi-complete separation; finite slope not estimable'
        return out
    X = np.column_stack((np.ones(len(x)), x))
    def objective(b):
        z = X @ b
        return float(np.sum(np.logaddexp(0, z) - y*z))
    def grad(b):
        return X.T @ (expit(X @ b)-y)
    fit = minimize(objective, [intercept, 1.], jac=grad, method='BFGS')
    b = fit.x
    q = expit(X @ b)
    h = X.T @ ((q*(1-q))[:,None]*X)
    if (not np.all(np.isfinite(b)) or np.linalg.norm(grad(b), ord=np.inf) > 1e-4
            or np.linalg.cond(h) > 1e10 or np.max(np.abs(b)) > 100):
        out['note'] = 'unstable fit; slope not reported'
    else:
        out['joint_intercept'], out['slope'] = map(float, b)
    return out


def evaluate(y, p, expected):
    import numpy as np
    from sklearn.metrics import roc_auc_score, average_precision_score
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    n = len(y)
    out = {'expected_admissions': expected, 'evaluated_admissions': n, 'missing_admissions': expected-n,
           'deaths': int(y.sum()), 'survivors': int(n-y.sum())}
    if n == 0:
        return out
    npos, nneg = int(y.sum()), int(n-y.sum())
    q = np.clip(p, EPS, 1-EPS)
    pred = p >= .5
    sens = float(pred[y == 1].mean()) if npos else None
    spec = float((~pred[y == 0]).mean()) if nneg else None
    out.update({'mortality_prevalence': float(y.mean()), 'mean_probability': float(p.mean()),
                'auroc': float(roc_auc_score(y,p)) if npos and nneg else None,
                'auprc_average_precision': float(average_precision_score(y,p)) if npos and nneg else None,
                'brier': float(np.mean((p-y)**2)), 'log_loss_clipped': float(-np.mean(y*np.log(q)+(1-y)*np.log(1-q))),
                'accuracy_at_0_5': float(np.mean(pred == y)), 'sensitivity_at_0_5': sens, 'specificity_at_0_5': spec,
                'balanced_accuracy_at_0_5': (sens+spec)/2 if sens is not None and spec is not None else None,
                'always_survive_accuracy': float(1-y.mean()), 'zero_or_one_predictions': int(((p==0)|(p==1)).sum()),
                'calibration': calibration(y,p)})
    bins = []
    for j in range(10):
        z = (p >= j/10) & ((p < (j+1)/10) if j < 9 else (p <= 1))
        if z.any():
            bins.append({'lower': j/10, 'upper': (j+1)/10, 'n': int(z.sum()),
                         'mean_probability': float(p[z].mean()), 'observed_fraction': float(y[z].mean())})
    out['reliability_bins'] = bins
    return out


def summarize(db, selected, partitions, labels, config, out):
    rows = db.execute('SELECT subject_id,hadm_id,mode,repetition,probability FROM successes ORDER BY subject_id,hadm_id,mode,repetition').fetchall()
    predictions = {}
    for s,h,m,r,p in rows:
        require((s,h) in selected and ((m=='deterministic' and r==0) or (m=='stochastic' and 0<=r<config['repeats'])), 'Unexpected checkpoint slot')
        predictions.setdefault((s,h), {}).setdefault(m, []).append(p)
    details = []
    for k in sorted(selected):
        d = predictions.get(k,{})
        st = d.get('stochastic', [])
        details.append({'subject_id':k[0], 'hadm_id':k[1], 'partition':partitions[k]['partition'], 'label':int(labels[k]['label']),
                        'deterministic_probability':d.get('deterministic',[None])[0], 'stochastic_n':len(st),
                        'stochastic_mean':statistics.mean(st) if len(st)==config['repeats'] else None,
                        'stochastic_sd':statistics.stdev(st) if len(st)==config['repeats'] else None})
    tmp = out/'admission_predictions.csv.tmp'
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader(); writer.writerows(details)
    os.replace(tmp, out/'admission_predictions.csv')
    groups = {}
    for part in ('all','pilot_development','pilot_holdout'):
        ds = [d for d in details if part=='all' or d['partition']==part]
        if not ds:
            continue
        groups[part] = {}
        for mode,col in [('deterministic','deterministic_probability'),('stochastic_mean','stochastic_mean')]:
            valid = [d for d in ds if d[col] is not None]
            groups[part][mode] = evaluate([d['label'] for d in valid],[d[col] for d in valid],len(ds))
        # Fair paired comparison (same admissions) if failures differ across modes.
        paired = [d for d in ds if d['deterministic_probability'] is not None and d['stochastic_mean'] is not None]
        groups[part]['paired'] = {mode:evaluate([d['label'] for d in paired],[d[col] for d in paired],len(ds)) for mode,col in [('deterministic','deterministic_probability'),('stochastic_mean','stochastic_mean')]}
        sd = [d['stochastic_sd'] for d in ds if d['stochastic_sd'] is not None]
        groups[part]['stochastic_variability'] = {'complete_admissions':len(sd),'mean_sample_sd':statistics.mean(sd) if sd else None,
            'median_sample_sd':statistics.median(sd) if sd else None,'zero_sample_sd_admissions':sum(x==0 for x in sd),
            'mean_abs_difference_vs_deterministic': statistics.mean(abs(d['stochastic_mean']-d['deterministic_probability']) for d in paired) if paired else None}
    attempts = db.execute('SELECT success,error,latency_seconds,prompt_tokens,completion_tokens FROM attempts').fetchall()
    success = [r for r in attempts if r[0]]
    expected = len(selected)*(1+config['repeats'])
    n = len(rows)
    report = {'release':'exp_a_baseline_v1','status':'PASS_DEVELOPMENT_ONLY' if n==expected else 'INCOMPLETE_RESUME_REQUIRED',
              'expected_slots':expected,'successful_slots':n,'missing_slots':expected-n,'api_attempts':len(attempts),
              'failed_attempts':len(attempts)-len(success),'attempt_valid_fraction':len(success)/len(attempts) if attempts else None,
              'failure_types':dict(Counter(r[1] for r in attempts if not r[0])),
              'operational':{'total_api_seconds':sum(r[2] for r in attempts),
                  'median_success_latency_seconds':statistics.median(r[2] for r in success) if success else None,
                  'prompt_tokens_reported':sum(r[3] for r in attempts if r[3] is not None),
                  'completion_tokens_reported':sum(r[4] for r in attempts if r[4] is not None),
                  'attempts_with_prompt_token_counts':sum(r[3] is not None for r in attempts),
                  'attempts_with_completion_token_counts':sum(r[4] is not None for r in attempts)},
              'evaluation':groups,'limitations':['Development cohort including pilot holdout; no independent test or conformal guarantee.',
                  'LLM-reported probabilities are uncalibrated; stochastic sample SD is not a confidence interval.',
                  'Metrics on complete available predictions; partial runs may have selection bias.',
                  'AUPRC is average precision; log loss clips only for numerical evaluation, not inference.',
                  'Calibration estimates are exploratory, particularly with four pilot holdout deaths.',
                  'No raw prompts or model text saved; local identifiers and predictions remain sensitive.',
                  'Seed and advertised model identity are recorded; exact model weights/server implementation and sampling independence are not proven.']}
    atomic_json(out/'summary.json',report)
    # Compact terminal output; the full report contains reliability bins and paired metrics.
    compact = {k:v for k,v in report.items() if k!='evaluation'}
    compact['evaluation'] = {part:{mode:{k:v for k,v in m.items() if k not in ('reliability_bins','calibration')} for mode,m in g.items() if mode in ('deterministic','stochastic_mean','stochastic_variability')} for part,g in groups.items()}
    print(json.dumps(compact,indent=2,allow_nan=False),flush=True)
    print('Saved:',out,flush=True)
    return n==expected


def selftest():
    import tempfile
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    for content in ['{"mortality_probability":true}','{"mortality_probability":2}','{"mortality_probability":"0.2"}','{"mortality_probability":NaN}','{"mortality_probability":0.1,"mortality_probability":0.2}','{"mortality_probability":0.2,"foo":1}','```json\n{"mortality_probability":0.2}\n```']:
        try:
            parse_probability(content)
        except ValueError:
            pass
        else:
            raise RuntimeError('Parser accepted malformed response')
    require(parse_probability('{"mortality_probability":0.2}')==.2,'Parser test')
    r={'subject_id':12345678,'hadm_id':87654321,'blocks':[{'layer':'strict','broad':'a','fine':'b','text':'synthetic 1'},{'layer':'history_proxy','broad':'h','fine':'h','text':'proxy 2'}]}
    msgs=prompt_for(r,'baseline','broad',24)
    require('proxy 2' not in str(msgs) and str(r['subject_id']) not in str(msgs),'Prompt isolation test')
    require('synthetic 1' not in str(prompt_for(r,'baseline','broad',24,set())),'Perturbation test')
    cfg={'model':'mock','generation':{m:{'temperature':.7,'top_p':.95,'top_k':40,'min_p':.02} for m in ('deterministic','stochastic')},'max_tokens':768,'seed':123,'send_seed':True,'response_format':'json_object','repeats':2}
    require(make_payload(cfg,msgs,key(r),'stochastic',0)['seed']!=make_payload(cfg,msgs,key(r),'stochastic',1)['seed'],'Replicate seed collision')
    class Handler(BaseHTTPRequestHandler):
        calls=0
        def log_message(self,*args): pass
        def send(self,obj):
            b=json.dumps(obj).encode(); self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self): self.send({'data':[{'id':'mock'}]})
        def do_POST(self):
            payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            require(payload['model']=='mock' and 'proxy 2' not in str(payload),'Mock request test')
            Handler.calls+=1
            content='bad' if Handler.calls==1 else '{"mortality_probability":0.2}'
            self.send({'model':'mock','choices':[{'finish_reason':'stop','message':{'content':content}}],'usage':{'prompt_tokens':10,'completion_tokens':5}})
    server=HTTPServer(('127.0.0.1',0),Handler)
    worker=threading.Thread(target=server.serve_forever,daemon=True); worker.start()
    try:
        client=LocalClient(f'http://127.0.0.1:{server.server_port}/v1',5)
        require(client.model_info('mock')['id']=='mock','Model check')
        with tempfile.TemporaryDirectory() as tmp:
            db=open_db(Path(tmp)/'test.sqlite')
            require(run_slot(db,client,cfg,msgs,key(r),'stochastic',0,1)=='failed','Malformed response not rejected')
            require(run_slot(db,client,cfg,msgs,key(r),'stochastic',0,1)=='success','Retry did not succeed')
            require(run_slot(db,client,cfg,msgs,key(r),'stochastic',0,1)=='cached' and Handler.calls==2,'Resume repeated a call')
            require(run_slot(db,client,cfg,msgs,key(r),'stochastic',1,1)=='success','Repeat slot not distinct')
            db.close()
    finally:
        server.shutdown(); worker.join(); server.server_close()
    m=evaluate([0,1],[.1,.9],2)
    require(m['auroc']==1 and abs(m['brier']-.01)<1e-10,'Metric test')
    require(evaluate([0],[.1],1)['auroc'] is None,'One-class handling')
    require(evaluate([],[],1)['missing_admissions']==1,'Missing metrics handling')
    try: LocalClient('https://example.com/v1',1)
    except RuntimeError: pass
    else: raise RuntimeError('Nonlocal endpoint accepted')
    print('Synthetic parser, renderer, local HTTP, retry/resume and metrics checks: PASS',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cohort-name',default='clinicrealm_200'); ap.add_argument('--cutoff-hours',type=int,default=24)
    ap.add_argument('--data-root',type=Path,default=Path('/data/mimiciv'))
    ap.add_argument('--base-url',default='http://127.0.0.1:11435/v1'); ap.add_argument('--model',default='qwen4-35b-a3b-local')
    ap.add_argument('--model-revision',default='unverified_local_weights',help='Optional locally verified GGUF/build fingerprint; immutable per run')
    ap.add_argument('--run-name',default='qwen4_baseline_v1'); ap.add_argument('--view',choices=['strict','baseline','expanded'],default='baseline')
    ap.add_argument('--granularity',choices=['broad','fine'],default='broad'); ap.add_argument('--partition',choices=sorted(PARTITIONS),default='all')
    ap.add_argument('--repeats',type=int,default=3); ap.add_argument('--temperature',type=float,default=.7)
    ap.add_argument('--max-tokens',type=int,default=768); ap.add_argument('--seed',type=int,default=20261213)
    ap.add_argument('--no-seed',action='store_true'); ap.add_argument('--response-format',choices=['json_object','none'],default='json_object')
    ap.add_argument('--timeout',type=float,default=180); ap.add_argument('--attempts-per-slot',type=int,default=3)
    ap.add_argument('--max-new-calls',type=int,default=None,help='Optional cap on newly attempted prediction slots, not HTTP retry attempts; resume same run')
    ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test:
        selftest(); return 0
    os.umask(0o077)
    require(all(re.fullmatch(r'[A-Za-z0-9_-]+',x) for x in [a.cohort_name,a.run_name]),'Invalid cohort/run name')
    require(a.cutoff_hours>0 and a.repeats>=2 and math.isfinite(a.temperature) and a.temperature>0 and a.max_tokens>0 and math.isfinite(a.timeout) and a.timeout>0 and a.attempts_per_slot>0 and (a.max_new_calls is None or a.max_new_calls>0),'Invalid experiment parameters')
    import pandas as pd
    root=a.data_root.resolve()
    if root.is_relative_to(Path('/data')):
        mount=subprocess.check_output(['findmnt','-rn','-M','/data','-o','UUID,OPTIONS'],text=True).strip().split(maxsplit=1)
        require(len(mount)==2 and mount[0]=='9dbd1d4e-62da-42ed-bf34-4eecf71da5cd' and 'rw' in mount[1].split(',') and not set(mount[1].split(',')) & {'emergency_ro','shutdown'},'Unexpected SSD mount')
    base=root/'derived/temporal_clinical'/f'{a.cohort_name}_{a.cutoff_hours}h'
    frozen=base/'preprocessing_freeze_v1'; summary=read_json(frozen/'summary.json'); protocol=read_json(frozen/'experiment_protocol.json')
    require(summary['status']=='PASS_DEVELOPMENT_ONLY' and protocol['status']=='development_only' and protocol['positive_label']==1 and protocol['cutoff_hours']==a.cutoff_hours,'Not the expected frozen development release')
    required={'patient_records.jsonl','pilot_partitions.parquet','pilot_outcomes.parquet','experiment_protocol.json'}
    require(required<=set(summary['output_sha256']),'Freeze manifest missing required artifacts')
    for name,h in summary['output_sha256'].items():
        require(Path(name).name==name and sha(frozen/name)==h,'Frozen file checksum mismatch: '+name)
    renderer_hash=sha(renderer.__file__)
    expected_renderer={v for k,v in summary['input_sha256'].items() if k.endswith('/clinical_llm_conformal/unified_representation.py')}
    require(expected_renderer=={renderer_hash},'Renderer differs from audited PRE-J version')
    records=unique_dict([json.loads(x) for x in (frozen/'patient_records.jsonl').read_text().splitlines()],'records')
    partitions=unique_dict(pd.read_parquet(frozen/'pilot_partitions.parquet').to_dict('records'),'partitions')
    require(set(records)==set(partitions) and len(records)==summary['eligible_admissions'],'Frozen cohort mismatch')
    require(all(set(r)=={'subject_id','hadm_id','blocks'} for r in records.values()),'Unexpected patient record schema')
    require(all(x['partition'] in PARTITIONS-{'all'} for x in partitions.values()),'Unknown partition')
    sub={}
    for k,p in partitions.items():
        require(sub.setdefault(k[0],p['partition'])==p['partition'],'Subject crosses partitions')
    selected={k for k,p in partitions.items() if a.partition=='all' or p['partition']==a.partition}
    require(selected,'No selected admissions')
    client=LocalClient(a.base_url,a.timeout)
    # Store only local server-advertised metadata; not a cryptographic model fingerprint.
    model_info=client.model_info(a.model)
    config={'release':'exp_a_baseline_v1','dataset_status':'development_only','cohort_name':a.cohort_name,'cutoff_hours':a.cutoff_hours,
            'freeze_summary_sha256':sha(frozen/'summary.json'),'frozen_output_sha256':summary['output_sha256'],
            'renderer_sha256':renderer_hash,'runner_sha256':sha(__file__),'system_prompt':SYSTEM,'task_template':TASK,
            'base_url':a.base_url.rstrip('/'),'model':a.model,'model_revision':a.model_revision,'advertised_model':model_info,
            'view':a.view,'granularity':a.granularity,'partition':a.partition,'repeats':a.repeats,'seed':a.seed,'send_seed':not a.no_seed,
            'max_tokens':a.max_tokens,'response_format':a.response_format,'thinking_requested':False,
            'generation':{'deterministic':{'temperature':0.0,'top_p':.95,'top_k':20,'min_p':0.0},
                          'stochastic':{'temperature':a.temperature,'top_p':.95,'top_k':40,'min_p':.02}},
            'classification_threshold':.5,'log_loss_clip_epsilon':EPS,'selected_admissions':len(selected)}
    out=base/'experiments'/'exp_a'/a.run_name; out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('This run is already active') from None
        manifest=out/'manifest.json'; dbpath=out/'predictions.sqlite'
        if manifest.exists(): require(read_json(manifest)==config,'Run manifest changed; use same settings or a new --run-name')
        else:
            require(not dbpath.exists(),'Checkpoint exists without manifest'); atomic_json(manifest,config)
        db=open_db(dbpath)
        print(f'EXP-A: {len(selected)} admissions, {1+a.repeats} calls/admission, {len(selected)*(1+a.repeats)} planned prediction slots; {a.view}/{a.granularity}',flush=True)
        print('Model verified on loopback:',a.model,flush=True)
        done=0; failed=0; consecutive=0; paused=False; interrupted=False
        try:
            for k in sorted(selected):
                msgs=prompt_for(records[k],a.view,a.granularity,a.cutoff_hours)
                for mode,rep in [('deterministic',0)]+[('stochastic',j) for j in range(a.repeats)]:
                    if a.max_new_calls is not None and done>=a.max_new_calls:
                        paused=True; break
                    result=run_slot(db,client,config,msgs,k,mode,rep,a.attempts_per_slot)
                    if result=='cached': continue
                    done+=1
                    if result=='failed': failed+=1; consecutive+=1
                    else: consecutive=0
                    if done==1 or done%10==0 or result=='failed':
                        print(f'New slots attempted: {done}; new failures: {failed}; cumulative valid: {db.execute("SELECT COUNT(*) FROM successes").fetchone()[0]}',flush=True)
                    if consecutive>=5:
                        paused=True; print('Stopped after five consecutive failed slots; fix local server and resume.',flush=True); break
                if paused: break
        except KeyboardInterrupt:
            interrupted=True; print('Interrupted; committed calls are preserved.',flush=True)
        finally:
            # Outcome labels are read only after the prediction loop has ended, never in prompt construction.
            labels=unique_dict(pd.read_parquet(frozen/'pilot_outcomes.parquet').to_dict('records'),'outcomes')
            require(set(labels)==set(records) and all(x['label'] in (0,1) for x in labels.values()),'Outcome integrity mismatch')
            require(sum(int(x['label']) for x in labels.values())==summary['positive_outcomes'],'Outcome count mismatch')
            complete=summarize(db,selected,partitions,labels,config,out); db.close()
        return 0 if complete else (130 if interrupted else 2)


if __name__=='__main__':
    try: sys.exit(main())
    except RuntimeError as exc:
        print('EXP-A stopped:',str(exc),file=sys.stderr); sys.exit(1)
