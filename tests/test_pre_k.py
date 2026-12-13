"""PRE-K synthetic tests. No private data or actual GPU required.

The test uses the installed canonical catalog and shared experiment helpers.
Parquet reads are mocked with pandas frames so it runs without a parquet engine.
"""
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'scripts'))
sys.path.insert(0, str(PROJECT/'src'))
import run_clinical_experiment as R
from clinical_llm_conformal.experiments import runtime as C2
from clinical_llm_conformal import custom_groups as G
A = R.A


def block(i, broad, fine, text, source='measurement', layer='strict'):
    return dict(block_id=f'b{i:05d}', broad=broad, fine=fine, text=text, source=source, layer=layer)


class GroupTests(unittest.TestCase):
    def test_schema_rules(self):
        b=block(0,'hemodynamics','blood_pressure','Mean BP: 80')
        a=G.attributes(b,{'feature_id':'mean_bp','measurement_origin':'mixed'})
        s=dict(schema_version=1,name='test',mode='exclusive',unassigned='error',groups={
            'perfusion':[{'feature_id':['mean_bp'],'measurement_origin':['mixed']}],
        })
        assignments,names,_=G.compile_schema(s,[a],{'mean_bp'})
        self.assertEqual(assignments[G.signature(a)],('perfusion',))
        s['groups']['overlap']=[{'broad':['hemodynamics']}]
        with self.assertRaisesRegex(ValueError,'Overlapping'): G.compile_schema(s,[a],{'mean_bp'})
        s['mode']='overlapping'
        assignments,_,report=G.compile_schema(s,[a],{'mean_bp'})
        self.assertEqual(report['overlapping_signatures'],1)
        rr=[(b,assignments[G.signature(a)])]
        self.assertEqual(G.render(rr,{'perfusion'}),'[perfusion]\nMean BP: 80')
        self.assertEqual(G.render(rr).count('Mean BP: 80'),2)
        s['groups']={'bad':[{'feature_id':['typo']}]}
        with self.assertRaisesRegex(ValueError,'Unknown feature_id'): G.compile_schema(s,[a],{'mean_bp'})

    def test_fluid_and_source(self):
        b=block(0,'fluid_status','recorded_balance','12h: recorded urine ml 1.2e+03','fluid')
        a=G.attributes(b)
        self.assertEqual(a['component'],'recorded_urine_ml')
        self.assertEqual(a['window'],'12h')
        self.assertIsNone(a['feature_id'])
        with self.assertRaisesRegex(ValueError,'Unknown frozen fluid'):
            G.attributes(dict(b,text='unexpected'))

    def test_remainder_and_drop(self):
        a=G.attributes(block(0,'hemodynamics','blood_pressure','BP'),{'feature_id':'mean_bp','measurement_origin':'chartevents'})
        b=G.attributes(block(1,'fluid_status','recorded_balance','6h: recorded urine ml 10','fluid'))
        s=dict(schema_version=1,name='test',mode='exclusive',unassigned='error',groups={'bp':[{'feature_id':['mean_bp']}]})
        with self.assertRaisesRegex(ValueError,'Unassigned'):G.compile_schema(s,[a,b],{'mean_bp'})
        s['unassigned']='remainder'; m,_,_=G.compile_schema(s,[a,b],{'mean_bp'}); self.assertEqual(m[G.signature(b)],('remainder',))
        s['unassigned']='drop'; m,_,_=G.compile_schema(s,[a,b],{'mean_bp'}); self.assertEqual(m[G.signature(b)],())

    def test_organ_example(self):
        s=G.read_schema(PROJECT/'configs/groups/organ_system_v1.yaml')
        original=['demographics_admission','anthropometrics','hemodynamics','respiratory','renal_function','fluid_status','electrolytes','metabolic','acid_base','temperature','medications','procedures_support','neurological','skin_functional','gastrointestinal','hematology','laboratory']
        attrs=[dict.fromkeys(G.FIELDS) for _ in original]
        for a,g in zip(attrs,original):a['broad']=g
        m,_,report=G.compile_schema(s,attrs,set())
        self.assertEqual(report['unmatched_signatures'],0)
        self.assertEqual(report['overlapping_signatures'],0)
        self.assertEqual(len({x[0] for x in m.values()}),6)


class EndToEnd(unittest.TestCase):
    def test_audit_dbsa_resume_retention_reuse(self):
        class Handler(BaseHTTPRequestHandler):
            calls=0
            def log_message(self,*args):pass
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                assert self.path=='/v1/chat/completions'
                assert data['chat_template_kwargs']['enable_thinking'] is False
                assert data['reasoning_effort']=='none'
                assert 'seed' in data
                Handler.calls+=1
                p=(data['seed']%80+10)/100
                result={'model':'mock','choices':[{'finish_reason':'stop','message':{'content':json.dumps({'mortality_probability':p})}}],'usage':{'prompt_tokens':len(data['messages'][1]['content'])//4,'completion_tokens':12}}
                encoded=json.dumps(result).encode(); self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(encoded)
        server=HTTPServer(('127.0.0.1',0),Handler); thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); base=root/'derived/temporal_clinical/fixture_24h'; f=base/'preprocessing_freeze_v1'; f.mkdir(parents=True)
                m=base/'canonical_measurements/chart_integration_v1/strict_reconciled.parquet'; m.parent.mkdir(parents=True); m.write_bytes(b'fixture canonical table')
                records=[]; parts=[]; outcomes=[]; lineage=[]; src=[]
                for i in range(3):
                    k=(10000001+i,20000001+i); ids=dict(subject_id=k[0],hadm_id=k[1]); bs=[]
                    for j,(fid,broad,fine,table,text) in enumerate([
                        ('mean_bp','hemodynamics','blood_pressure','chartevents','Mean BP: 80'),
                        ('lab_lactate_50813','metabolic','lactate','labevents','Lactate: 2'),
                        ('spo2','respiratory','oxygen_saturation','chartevents','SpO2: 97'),
                        ('lab_creatinine_50912','renal_function','creatinine','labevents','Creatinine: 1'),
                        ('admission_weight','anthropometrics','weight','chartevents','Weight: 70')]):
                        b=block(j,broad,fine,text); bs.append(b); sid=f'{i}:{j}'
                        lineage.append(dict(**ids,block_id=b['block_id'],broad=broad,fine=fine,source='measurement',source_record_id=sid))
                        src.append(dict(**ids,source_record_id=sid,feature_id=fid,source_table=table))
                    # A summary with both canonical sources is still a single feature block.
                    sid=f'{i}:extra'; lineage.append(dict(**ids,block_id=bs[1]['block_id'],broad='metabolic',fine='lactate',source='measurement',source_record_id=sid)); src.append(dict(**ids,source_record_id=sid,feature_id='lab_lactate_50813',source_table='chartevents'))
                    bs.extend([block(5,'fluid_status','recorded_balance','24h: recorded urine ml 1000','fluid'),block(6,'medications','vasopressors','Documented administration: norepinephrine','medication'),block(7,'demographics_admission','demographics','Approximate admission age: 60 years (deidentified)','context','context'),block(8,'medical_history','historical_comorbidity','Prior coded history (availability proxy): renal disease','history','history_proxy')])
                    bs.sort(key=lambda b:(b['layer'],b['broad'],b['fine'],b['text']))
                    records.append(dict(**ids,blocks=bs)); parts.append(dict(**ids,partition='pilot_development' if i<2 else 'pilot_holdout')); outcomes.append(dict(**ids,label=i%2))
                (f/'patient_records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
                frames={m:pd.DataFrame(src),f/'measurement_summary_lineage.parquet':pd.DataFrame(lineage),f/'pilot_partitions.parquet':pd.DataFrame(parts),f/'pilot_outcomes.parquet':pd.DataFrame(outcomes)}
                for path in frames:
                    if not path.exists():path.write_bytes(('fixture '+path.name).encode())
                A.atomic_json(f/'experiment_protocol.json',{'status':'development_only','positive_label':1,'cutoff_hours':24})
                catalog=PROJECT/'configs/clinical_features_chart_v1.yaml'
                summary={'status':'PASS_DEVELOPMENT_ONLY','eligible_admissions':3,'input_sha256':{str(p.resolve()):A.sha(p) for p in (Path(A.renderer.__file__),m,catalog)},'output_sha256':{p.name:A.sha(p) for p in f.iterdir()}}
                A.atomic_json(f/'summary.json',summary)
                prev=base/'experiments/exp_a/qwen4_baseline_v1'; prev.mkdir(parents=True)
                c={'release':'exp_a_baseline_v1','renderer_sha256':A.sha(A.renderer.__file__),'runner_sha256':A.LEGACY_EXP_A_SHA256,'freeze_summary_sha256':A.sha(f/'summary.json'),'system_prompt':A.SYSTEM,'task_template':A.TASK,'model':'mock','base_url':f'http://127.0.0.1:{server.server_port}/v1','seed':20261213,'send_seed':True,'max_tokens':768,'response_format':'json_object','thinking_requested':False,'generation':{'stochastic':{'temperature':.7,'top_p':.95,'top_k':40,'min_p':.02}},'advertised_model':{'id':'mock','meta':{'n_ctx':131072}}}
                A.atomic_json(prev/'manifest.json',c); A.atomic_json(prev/'summary.json',{'status':'PASS_DEVELOPMENT_ONLY'})
                db=A.open_db(prev/'predictions.sqlite')
                for r in records[:2]:
                    k=A.key(r); msg=A.prompt_for(r,'baseline','broad',24)
                    for j in range(3):
                        pay=A.make_payload(c,msg,k,'stochastic',j); db.execute('INSERT INTO successes VALUES(?,?,?,?,?,?,?,?,?,?)',(*k,'stochastic',j,.25,A.digest(msg),A.digest(pay),.1,100,12))
                db.commit(); db.close()
                rt={'config':'A','workers':1}; rtpath=base/'experiments/exp_c2/qwen4_refinement_v1/runtime.json'; rtpath.parent.mkdir(parents=True); A.atomic_json(rtpath,rt)
                bench=root/'benchmark.json'; A.atomic_json(bench,{'fastest_successful':'A'})
                def read_parquet(path,columns=None,**kw):
                    d=frames[Path(path)].copy(); return d if columns is None else d[columns]
                args=['runner','--cohort-name','fixture','--data-root',str(root),'--benchmark',str(bench)]
                def run(*extra):
                    with patch.object(sys,'argv',args+list(extra)),contextlib.redirect_stdout(io.StringIO()):return R.main()
                ex=base/'experiments/custom_groups'; tissue=str(PROJECT/'configs/groups/tissue_perfusion_v1.yaml')
                with patch.object(R.pd,'read_parquet',side_effect=read_parquet),patch.object(C2,'runtime',return_value=rt):
                    self.assertEqual(run('--method','audit','--run-name','audit','--group-schema',tissue,'--export-assignments'),0)
                    audit=A.read_json(ex/'audit/group_audit.json'); self.assertEqual(audit['development_admissions'],2); self.assertEqual(audit['dropped_blocks'],0); self.assertGreater(audit['legacy_render_checks'],0); self.assertEqual(Handler.calls,0)
                    self.assertIn('mixed',(ex/'audit/block_catalog.csv').read_text()); assignments=[json.loads(x) for x in (ex/'audit/group_assignments.jsonl').read_text().splitlines()]; self.assertEqual(len(assignments),16); self.assertTrue(all('text' not in x and x['subject_id']<10000003 for x in assignments))
                    common=['--method','dbsa','--group-schema',tissue,'--run-name','dbsa','--repeats','2','--permutations','99']
                    self.assertEqual(run(*common,'--max-new-calls','3'),2); self.assertEqual(Handler.calls,3)
                    self.assertEqual(run(*common),0); report=A.read_json(ex/'dbsa/summary.json'); self.assertEqual(report['status'],'PASS_DEVELOPMENT_ONLY'); self.assertEqual(report['valid_slots'],Handler.calls); self.assertTrue(report['candidate_global_order'])
                    calls=Handler.calls
                    self.assertEqual(run(*common,'--analyze-only'),0); self.assertEqual(Handler.calls,calls)
                    subset=root/'subsets.yaml'; subset.write_text('perfusion_only: [perfusion]\nduplicate: [perfusion]\nempty: []\n')
                    self.assertEqual(run('--method','retention','--group-schema',tissue,'--subsets',str(subset),'--run-name','retention','--repeats','2'),0)
                    report=A.read_json(ex/'retention/summary.json'); self.assertEqual(report['valid_slots'],12); self.assertEqual(Handler.calls-calls,12)
                    calls=Handler.calls
                    self.assertEqual(run('--method','baseline','--run-name','reuse','--reuse-exp-a'),0); self.assertEqual(Handler.calls,calls)
                    report=A.read_json(ex/'reuse/summary.json'); self.assertEqual(report['operational']['imports_this_run'],6)
                    self.assertEqual(run('--method','audit','--run-name','source','--group-schema',str(PROJECT/'configs/groups/source_v1.yaml')),0)
                    with self.assertRaisesRegex(RuntimeError,'Run identity changed'):run(*common,'--repeats','3')
        finally:
            server.shutdown(); thread.join(); server.server_close()

if __name__=='__main__':unittest.main()
