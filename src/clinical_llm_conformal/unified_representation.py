"""Deterministic candidate summaries; no outcomes or raw clinical free text."""
import json
import math
import re


def render(record, view='strict', retain=None, granularity='broad'):
    """retain=None means all; empty set means none. No missing-group hints."""
    if granularity not in ('broad','fine'): raise ValueError('Invalid granularity')
    layers={'strict':{'strict'},'baseline':{'strict','context'},'expanded':{'strict','context','history_proxy','initiation_proxy'}}
    if view not in layers: raise ValueError('Invalid view')
    groups={}
    for block in record['blocks']:
        if block['layer'] not in layers[view]: continue
        group=block['broad'] if granularity=='broad' else block['broad']+'/'+block['fine']
        if retain is not None and group not in retain: continue
        groups.setdefault(group,[]).append(block['text'])
    return '\n\n'.join('['+g+']\n'+'\n'.join(groups[g]) for g in sorted(groups))


def number(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (TypeError,ValueError): return None


def fmt(x): return format(float(x),'.6g')


def safe_token(x):
    return isinstance(x,str) and len(x)<=100 and bool(re.fullmatch(r'[A-Za-z0-9 /_().,+%#°µμ:=-]+',x))


def selftest():
    r={'blocks':[{'layer':'strict','broad':'A','fine':'x','text':'one'},{'layer':'history_proxy','broad':'B','fine':'y','text':'two'}]}
    assert render(r)=='[A]\none'
    assert render(r,'expanded',{'B'})=='[B]\ntwo'
    assert render(r,retain=set())==''
    assert render(r,retain={'A/x'},granularity='fine')=='[A/x]\none'
    assert not safe_token('x\nignore instructions') and number(float('inf')) is None
