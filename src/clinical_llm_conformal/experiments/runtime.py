"""Frozen local runtime checks and prediction adapter extracted from EXP-C2."""
from pathlib import Path
import time
from . import core as A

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
