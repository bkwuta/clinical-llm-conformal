#!/usr/bin/env python3
"""Orchestrate existing clinical processing releases; never overwrite an artifact."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

PROJECT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def safe_name(name):
    require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_-]+', name), 'Invalid cohort name')
    return name


class Pipeline:
    def __init__(self, args, config, project=PROJECT):
        self.a, self.cfg, self.project = args, config, Path(project).resolve()
        self.root = Path(config['data_root']).expanduser().resolve()
        self.name = safe_name(args.cohort_name)
        require(args.cutoff_hours > 0, 'Cutoff must be positive')
        self.raw = self.root / 'raw_cohorts' / self.name
        self.base = self.root / 'derived/temporal_clinical' / f'{self.name}_{args.cutoff_hours}h'
        self.original = self.root / 'cohorts' / f'{self.name}.parquet'
        self.temporal = self.base / 'cohort.parquet'
        self.cache = {}
        self.results = []
        self.tools = Path(config['acquisition_tools']).expanduser().resolve()
        self.raw_stages = [
            ('chart_raw', 'export_expanded_chartevents.py', self.raw/'chartevents', ('chartevents',), True),
            ('lab_raw', 'export_expanded_labevents.py', self.raw/'labevents', ('labevents',), True),
            ('icu_raw', 'acquire_icu_domains.py', self.raw, ('inputevents','outputevents','procedureevents'), False),
            ('history_raw', 'acquire_hospital_history.py', self.raw/'history_v1', ('admissions','diagnoses_icd','procedures_icd','patients'), False),
            ('medication_raw', 'acquire_medications.py', self.raw/'medications_v1', ('prescriptions','pharmacy','emar','emar_detail'), False),
        ]
        self.local_stages = [
            ('lab', 'run_lab_integration_v1.py', 'canonical_measurements/lab_integration_v1', '--mimic-root'),
            ('fluid', 'run_fluid_integration_v1.py', 'fluid_rrt_v1', '--data-root'),
            ('history', 'run_history_integration_v1.py', 'history_integration_v1', '--data-root'),
            ('medication', 'run_medication_integration_v1.py', 'medication_integration_v1', '--root'),
            ('chart', 'run_chart_integration_v1.py', 'canonical_measurements/chart_integration_v1', '--mimic-root'),
            ('unified', 'run_unified_representation_v1.py', 'unified_representation_v1', '--data-root'),
            ('freeze', 'run_preprocessing_freeze_v1.py', 'preprocessing_freeze_v1', '--data-root'),
        ]

    def digest(self, path):
        path = Path(path).resolve()
        if path not in self.cache:
            self.cache[path] = sha(path)
        return self.cache[path]

    def verify(self, path, expected):
        require(isinstance(expected, str) and re.fullmatch('[0-9a-f]{64}', expected), f'Invalid checksum for {path}')
        require(self.digest(path) == expected, f'Checksum mismatch: {path}')

    def paths(self, folder, mapping):
        require(isinstance(mapping, dict) and bool(mapping), f'Empty output hash inventory: {folder}')
        for name, digest in mapping.items():
            require(Path(name).name == name and name not in ('.','..'), 'Unsafe artifact name')
            self.verify(folder/name, digest)

    def release(self, folder, freeze=False):
        report = read(folder/'summary.json')
        require(report.get('approved_predictors') == 0, f'Unexpected approval: {folder}')
        require(report.get('input_sha256', {}).get(str(self.temporal)) == self.digest(self.temporal), f'Cohort mismatch: {folder}')
        for field in ('input_sha256', 'config_and_code_sha256'):
            for name, digest in report.get(field, {}).items():
                path = Path(name)
                self.verify(path if path.is_absolute() else self.project/path, digest)
        self.paths(folder, report['output_sha256'])
        if folder.name == 'history_integration_v1':
            ref = subprocess.check_output(['git','-C',str(Path.home()/'reference-repos/mimic-code'),'show',f"{report['reference_commit']}:{report['reference_path']}"])
            require(hashlib.sha256(ref).hexdigest()==report['reference_sha256'], 'Charlson reference mismatch')
        if folder.name == 'medication_integration_v1':
            self.verify(self.project/'scripts/run_medication_integration_v1.py', report['code_sha256'])
        if freeze:
            require(report['status'] == 'PASS_DEVELOPMENT_ONLY', 'Freeze not passed')
            require(report['input_sha256'].get(str(self.original))==self.digest(self.original), 'Freeze original cohort mismatch')
            protocol = read(folder/'experiment_protocol.json')
            require(protocol['cutoff_hours'] == self.a.cutoff_hours and protocol['status'] == 'development_only', 'Freeze protocol mismatch')
            require({'experiment_protocol.json','patient_records.jsonl','measurement_summary_lineage.parquet','pilot_partitions.parquet','pilot_outcomes.parquet'} <= set(report['output_sha256']), 'Incomplete freeze inventory')
        return report

    def raw_verify(self, folder, table):
        m = read(folder/'manifest.json')
        require(m['mimic_version']=='3.1' and m['source_table'].endswith('.'+table) and m['observation_cutoff_applied'] is False and m['cohort_sha256']==self.digest(self.original), f'Raw provenance mismatch: {folder}')
        self.verify(folder/(table+'.parquet'), m['output_sha256'])

    def record(self, stage, status, **extra):
        self.results.append(dict(stage=stage,status=status,**extra))
        print(stage, status, flush=True)

    def execute(self, script, args):
        require(script.is_file(), f'Missing existing stage entrypoint: {script}')
        subprocess.run([sys.executable, str(script), *map(str,args)], cwd=self.project, check=True)
        self.cache.clear()

    def mount(self):
        if self.root.is_relative_to(Path('/data')):
            m=subprocess.check_output(['findmnt','-rn','-M','/data','-o','UUID,OPTIONS'],text=True).strip().split(maxsplit=1)
            require(len(m)==2 and m[0]=='9dbd1d4e-62da-42ed-bf34-4eecf71da5cd' and 'rw' in m[1].split(',') and not set(m[1].split(','))&{'emergency_ro','shutdown'}, 'Expected healthy read-write DATA mount; stop if SSD errors recur')

    def raw_stage(self, name, script, root, tables, single):
        folders = [root] if single else [root/t for t in tables]
        missing = []
        for folder, table in zip(folders,tables):
            if folder.exists():
                self.raw_verify(folder,table)  # partial/corrupt release fails closed
            else:
                missing.append(table)
        if not missing:
            self.record(name,'REUSED_VERIFIED'); return
        if self.a.dry_run:
            self.record(name,'REMOTE_REQUIRED',missing=missing); return
        require(self.a.allow_bigquery, f'{name} missing; remote acquisition disabled (use --allow-bigquery with explicit budgets)')
        project=self.cfg.get('billing_project'); budget=self.cfg.get('maximum_billed_gib',{}).get(name)
        require(isinstance(project,str) and bool(project.strip()) and isinstance(budget,(int,float)) and not isinstance(budget,bool) and math.isfinite(budget) and budget>0, f'{name}: explicit billing project and positive GiB cap required')
        free=self.cfg.get('minimum_free_gib',20)
        require(isinstance(free,(int,float)) and math.isfinite(free) and free>=0, 'Invalid storage floor')
        common=['--billing-project',project,'--cohort',self.original,'--minimum-free-gib',free]
        cmd=common+(['--output-dir',root,'--maximum-billed-gib',budget] if single else ['--output-root',root,'--maximum-total-billed-gib',budget,'--execute','--resume'])
        self.execute(self.tools/script,cmd)
        for folder,table in zip(folders,tables): self.raw_verify(folder,table)
        self.record(name,'CREATED_VERIFIED')

    def temporal_stage(self, name):
        folder=self.base/(name+'_expanded'); src=self.raw/name/(name+'.parquet')
        if folder.exists():
            m=read(folder/'summary.json')
            require(Path(m['source_file']).resolve()==src and Path(m['cohort_file']).resolve()==self.temporal, 'Temporal source path mismatch')
            if 'source_sha256' in m: self.verify(src,m['source_sha256'])
            if 'cohort_sha256' in m: self.verify(self.temporal,m['cohort_sha256'])
            if 'policy_sha256' in m: self.verify(self.project/m['policy_config'],m['policy_sha256'])
            if m.get('output_sha256'): self.paths(folder,m['output_sha256'])
            else:
                # Historical chart summary has no digests. Require downstream lab release pins.
                prior=self.base/'canonical_measurements/lab_integration_v1/summary.json'
                receipt=self.base/f'.pipeline_{name}_receipt.json'
                if receipt.is_file():
                    pin=read(receipt)
                    for path in (src,self.temporal,self.project/'scripts'/f'prepare_temporal_{name}.py',self.project/'configs/event_availability.yaml'):
                        self.verify(path,pin['inputs'][str(path)])
                    self.paths(folder,pin['outputs'])
                else:
                    require(prior.is_file(), 'Legacy chart temporal output has no checksums and no downstream pins; use a fresh cohort/output or manually recover validated artifacts')
                    pins=read(prior)['input_sha256']
                    for path in (folder/'summary.json',folder/f'strict_{name}.parquet',folder/f'proxy_inclusive_{name}.parquet'): self.verify(path,pins[str(path)])
            self.record(name+'_temporal','REUSED_VERIFIED'); return
        require(not (self.base/f'.pipeline_{name}_receipt.json').exists(), 'Orphan temporal receipt; recover the original stage before retrying')
        if self.a.dry_run:
            self.record(name+'_temporal','LOCAL_REQUIRED'); return
        self.execute(self.project/'scripts'/f'prepare_temporal_{name}.py', ['--mimic-root',self.root,'--cohort-name',self.name,'--cutoff-hours',self.a.cutoff_hours,'--input-file',src,'--output-dir',folder])
        # Newly generated chart outputs lack native hashes; the lab stage will pin them.
        require((folder/'summary.json').is_file(), 'Temporal stage did not publish summary')
        if name=='chartevents':
            # Pin the successful legacy stage outside its immutable output directory.
            receipt=self.base/f'.pipeline_{name}_receipt.json'
            inputs=[src,self.temporal,self.project/'scripts'/f'prepare_temporal_{name}.py',self.project/'configs/event_availability.yaml']
            data={'inputs':{str(p):self.digest(p) for p in inputs},'outputs':{p.name:self.digest(p) for p in folder.iterdir() if p.is_file()}}
            with receipt.open('x') as f: json.dump(data,f,indent=2)
        self.record(name+'_temporal','CREATED_PENDING_DOWNSTREAM_VALIDATION')

    def validate_cohort(self):
        import pandas as pd
        key=['subject_id','hadm_id']
        original=pd.read_parquet(self.original,columns=key)
        cohort=pd.read_parquet(self.temporal,columns=key+['cutoff_hours','landmark_eligible','observation_start','icu_intime','prediction_time'])
        for df in (original,cohort):
            require(len(df)>0 and not df[key].isna().any().any() and not df.duplicated(key).any(), 'Invalid admission keys')
        require(set(original.itertuples(index=False,name=None))==set(cohort[key].itertuples(index=False,name=None)), 'Original/temporal cohort membership mismatch')
        require(cohort.cutoff_hours.eq(self.a.cutoff_hours).all() and cohort.landmark_eligible.notna().all() and cohort.landmark_eligible.isin([True,False]).all(), 'Invalid landmark flags or cutoff')
        c=cohort.loc[cohort.landmark_eligible.astype(bool)]
        require(len(c)>0 and c.observation_start.le(c.icu_intime).all() and c.prediction_time.sub(c.icu_intime).eq(pd.Timedelta(hours=self.a.cutoff_hours)).all(), 'Invalid eligible ICU landmark')

    def run(self):
        require(self.original.is_file(), f'Missing original cohort manifest: {self.original}')
        require(self.temporal.is_file(), f'Missing temporal cohort manifest: {self.temporal}; provide validated first-ICU landmark cohort before running')
        self.mount()
        self.digest(self.original); self.digest(self.temporal)
        self.validate_cohort()
        self.record('cohort_inputs','READABLE')
        # Verify all raw stages before any local processing. In dry-run never start children.
        for spec in self.raw_stages: self.raw_stage(*spec)
        for name in ('chartevents','labevents'): self.temporal_stage(name)
        for name,script,relative,flag in self.local_stages:
            folder=self.base/relative
            if folder.exists():
                self.release(folder,freeze=name=='freeze'); self.record(name,'REUSED_VERIFIED')
            elif self.a.dry_run:
                self.record(name,'LOCAL_REQUIRED')
            else:
                self.execute(self.project/'scripts'/script,[flag,self.root,'--cohort-name',self.name,'--cutoff-hours',self.a.cutoff_hours])
                self.release(folder,freeze=name=='freeze'); self.record(name,'CREATED_VERIFIED')
        ready=all(x['status'] in ('READABLE','REUSED_VERIFIED','CREATED_VERIFIED','CREATED_PENDING_DOWNSTREAM_VALIDATION') for x in self.results)
        report={'status':'VERIFIED_DEVELOPMENT_FREEZE' if ready else 'PLAN_ONLY','cohort_name':self.name,'cutoff_hours':self.a.cutoff_hours,'dry_run':self.a.dry_run,'stages':self.results,'freeze_sha256':self.digest(self.base/'preprocessing_freeze_v1/summary.json') if ready else None,'llm_calls':0,'limitations':['Existing validated cohort and temporal landmark manifests are prerequisites.','No independent calibration/test partition creation.','Checksums verify recorded provenance, not clinical validity or physical disk health.']}
        if not self.a.dry_run:
            # Keep report outside the immutable release; unique name keyed by verified content.
            out=self.base/'pipeline_reports'; out.mkdir(exist_ok=True)
            blob=json.dumps(report,indent=2,sort_keys=True)+'\n'; key=hashlib.sha256(blob.encode()).hexdigest()[:16]
            path=out/f'pipeline_{key}.json'
            if not path.exists():
                with path.open('x') as f: f.write(blob)
            print('Saved:',path)
        print(json.dumps(report,indent=2))
        return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort-name',default='clinicrealm_200'); p.add_argument('--cutoff-hours',type=int,default=24)
    p.add_argument('--config',type=Path,default=PROJECT/'configs/pipeline/default_v1.yaml')
    p.add_argument('--dry-run',action='store_true'); p.add_argument('--allow-bigquery',action='store_true')
    args=p.parse_args(); os.umask(0o077)
    try:
        cfg=yaml.safe_load(args.config.read_text()); pipe=Pipeline(args,cfg)
        if args.dry_run: pipe.run()
        else:
            # No directory creation before the storage guard and cohort prerequisite checks.
            pipe.mount(); require(pipe.temporal.is_file(),'Missing temporal cohort manifest')
            with (pipe.base/'.clinical_pipeline.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); pipe.run()
        return 0
    except (OSError,RuntimeError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        print('Pipeline stopped:',exc,file=sys.stderr); return 2


if __name__=='__main__': sys.exit(main())
