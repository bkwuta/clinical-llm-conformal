"""PRE-K: lossless regrouping of audited PRE-J summary blocks, never raw events."""
from collections import defaultdict
import re
import yaml

VIEWS={'strict':{'strict'},'baseline':{'strict','context'},'expanded':{'strict','context','history_proxy','initiation_proxy'}}
FIELDS={'broad','fine','source','layer','feature_id','measurement_origin','component','window'}
FLUID_COMPONENTS=('recorded_selected_intake_ml','recorded_selected_output_ml','recorded_partial_net_ml','recorded_urine_ml','recorded_other_output_ml','rrt_completed_interval_minutes')
FLUID_PATTERN=re.compile(r'(6h|12h|24h|full): ('+'|'.join(x.replace('_',' ') for x in FLUID_COMPONENTS)+r') ([-+0-9.eE]+)\Z')
RRT_EVIDENCE='Recorded renal replacement therapy-related observation or completed procedure (not proof of active treatment)'
CONTEXT_COMPONENTS={'Approximate admission age:':'admission_age','Recorded sex:':'recorded_sex','admission type:':'admission_type','admission location:':'admission_location'}
NAME=re.compile(r'[A-Za-z][A-Za-z0-9_]{0,79}\Z')

def require(ok,msg):
    if not ok: raise ValueError(msg)

class UniqueLoader(yaml.SafeLoader): pass

def mapping(loader,node):
    loader.flatten_mapping(node); out={}
    for key,value in node.value:
        k=loader.construct_object(key); require(k not in out,'Duplicate YAML key: '+str(k)); out[k]=loader.construct_object(value)
    return out
UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,mapping)

def read_schema(path):
    with open(path) as f: return yaml.load(f,Loader=UniqueLoader)

def attributes(block, feature_info=None):
    """Structured selector metadata; non-measurement components use exact PRE-I template keys.

    Measurement blocks remain atomic, even when their source records span tables.
    No clinical values are parsed or re-summarized.
    """
    feature_info=feature_info or {}
    a={**{f:block[f] for f in ('broad','fine','source','layer')},
       'feature_id':feature_info.get('feature_id'),
       'measurement_origin':feature_info.get('measurement_origin'),
       'component':None,'window':None}
    source=block['source']; text=block['text']
    if source=='fluid':
        m=FLUID_PATTERN.fullmatch(text)
        if m: a.update(component=m[2].replace(' ','_'),window=m[1])
        elif text==RRT_EVIDENCE: a.update(component='rrt_evidence',window='full')
        else: raise ValueError('Unknown frozen fluid summary template')
    elif source in ('medication','medication_proxy'):
        a['component']=block['fine']
    elif source=='context':
        hits=[v for p,v in CONTEXT_COMPONENTS.items() if text.startswith(p)]
        require(len(hits)==1,'Unknown frozen context summary template'); a['component']=hits[0]
    elif source=='history':
        a['component']=block['fine']
    elif source=='procedure':
        a['component']=block['fine']
    return a

def signature(a): return tuple(a[f] for f in sorted(FIELDS))

def matches(a,rule): return all(a[k] in v for k,v in rule.items())

def compile_schema(schema, universe, known_features):
    """Compile exact selectors against observed block signatures. OR between rules, AND within rule."""
    require(isinstance(schema,dict) and set(schema)=={'schema_version','name','mode','unassigned','groups'},'Invalid schema keys')
    require(schema['schema_version']==1 and isinstance(schema['name'],str) and NAME.fullmatch(schema['name']),'Invalid schema version/name')
    require(schema['mode'] in ('exclusive','overlapping'),'Invalid mode')
    require(schema['unassigned'] in ('error','remainder','drop'),'Invalid unassigned policy')
    groups=schema['groups']; require(isinstance(groups,dict) and groups,'No groups')
    require(all(isinstance(g,str) and NAME.fullmatch(g) and g!='remainder' for g in groups),'Invalid/reserved group name')
    observed={f:{a[f] for a in universe if a[f] is not None} for f in FIELDS}
    vocab={f:set(values) for f,values in observed.items()}; vocab['feature_id']|=set(known_features)
    # Valid but absent template categories may be specified without inventing data.
    vocab['component'].update(FLUID_COMPONENTS+('rrt_evidence',)+tuple(CONTEXT_COMPONENTS.values()))
    vocab['component'].update('vasopressors inotropes sedatives analgesics antimicrobials anticoagulation glycemic_control diuretics corticosteroids cardiovascular respiratory neurological gastrointestinal electrolytes neuromuscular_blockade completed_procedures rrt historical_comorbidity prior_encounters'.split())
    vocab['window'].update(('6h','12h','24h','full'))
    vocab['measurement_origin'].update(('chartevents','labevents','mixed'))
    vocab['source'].update(('measurement','fluid','medication','procedure','context','history','medication_proxy'))
    vocab['layer'].update(set.union(*VIEWS.values()))
    normalized={}; warnings=[]
    for g,rules in groups.items():
        require(isinstance(rules,list) and rules,'Group needs nonempty selector list: '+g)
        normalized[g]=[]
        for rule in rules:
            require(isinstance(rule,dict) and rule and set(rule)<=FIELDS,'Invalid selector in '+g)
            rr={}
            for f,values in rule.items():
                require(isinstance(values,list) and values and all(isinstance(v,str) for v in values),'Selector values must be nonempty string lists: '+g)
                require(len(set(values))==len(values),'Duplicate selector value: '+g)
                require(set(values)<=vocab[f],f'Unknown {f} in {g}: {sorted(set(values)-vocab[f])}')
                rr[f]=set(values)
                absent=sorted(set(values)-observed[f])
                if absent: warnings.append(f'Known but not observed in {g}: {f}={absent}')
            if not any(matches(a,rr) for a in universe): warnings.append('Unobserved selector in '+g+': '+str(rule))
            normalized[g].append(rr)
    assignments={}; overlap=0; missing=0
    for a in universe:
        gs=tuple(sorted(g for g,rules in normalized.items() if any(matches(a,r) for r in rules)))
        if len(gs)>1:
            overlap+=1; require(schema['mode']=='overlapping','Overlapping selectors for '+str(a)+': '+str(gs))
        if not gs:
            missing+=1; require(schema['unassigned']!='error','Unassigned signature: '+str(a))
            if schema['unassigned']=='remainder': gs=('remainder',)
        assignments[signature(a)]=gs
    require(any(assignments.values()),'Schema drops every observed block')
    names=set(groups)|({'remainder'} if schema['unassigned']=='remainder' else set())
    return assignments,sorted(names),{'overlapping_signatures':overlap,'unmatched_signatures':missing,'warnings':warnings}

def assign_records(records, feature_map, view, schema, known_features):
    """Return per-admission (original block, membership) pairs, preserving original order."""
    eligible={}; universe={}
    for k,r in records.items():
        items=[]
        for b in r['blocks']:
            if b['layer'] not in VIEWS[view]: continue
            a=attributes(b,feature_map.get((*k,b['block_id'])))
            require(b['source']!='measurement' or a['feature_id'] is not None,'Missing measurement feature lineage')
            universe[signature(a)]=a; items.append((b,a))
        eligible[k]=items
    if isinstance(schema,str):
        require(schema in ('broad','fine'),'Unknown built-in schema')
        assignments={s:(a['broad'] if schema=='broad' else a['broad']+'/'+a['fine'],) for s,a in universe.items()}
        names=sorted({g for gs in assignments.values() for g in gs}); report={'overlapping_signatures':0,'unmatched_signatures':0,'warnings':[]}
    else: assignments,names,report=compile_schema(schema,list(universe.values()),known_features)
    return {k:[(b,assignments[signature(a)]) for b,a in items] for k,items in eligible.items()},names,report

def render(items,retain=None):
    groups=defaultdict(list)
    for b,gs in items:
        for g in gs:
            if retain is None or g in retain: groups[g].append(b['text'])
    return '\n\n'.join('['+g+']\n'+'\n'.join(groups[g]) for g in sorted(groups))

def present(items): return {g for _,gs in items for g in gs}

def coverage(records,names):
    out=[]
    for g in names:
        counts=[sum(g in gs for _,gs in items) for items in records.values()]
        chars=[len(render(items,{g})) for items in records.values()]
        out.append({'group':g,'admissions':sum(n>0 for n in counts),'blocks':sum(counts),'mean_body_chars':sum(chars)/len(chars),'max_body_chars':max(chars)})
    return out
