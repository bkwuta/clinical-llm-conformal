#!/usr/bin/env python3
"""Shared clinical inference, metrics and checkpoint utilities extracted from EXP-A."""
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



# Exact source identity of the historical EXP-A runner in clinical-framework-v1.0.0.
LEGACY_EXP_A_SHA256 = 'e321bd7672ad62376edf00238bba1091538d4d9cc1fb15bd01074c17ae2aef56'
