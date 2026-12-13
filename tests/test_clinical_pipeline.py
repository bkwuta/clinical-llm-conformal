import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/run_clinical_pipeline.py'
spec=importlib.util.spec_from_file_location('pipeline',SCRIPT)
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        args=SimpleNamespace(cohort_name='test',cutoff_hours=24,dry_run=True,allow_bigquery=False)
        self.p=m.Pipeline(args,{'data_root':str(self.root),'acquisition_tools':str(self.root),'maximum_billed_gib':{}},project=self.root)
        for p in (self.p.original,self.p.temporal):
            p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b'cohort fixture')
    def raw_fixture(self,folder,table):
        folder.mkdir(parents=True); path=folder/(table+'.parquet'); path.write_bytes(b'fixture')
        (folder/'manifest.json').write_text(json.dumps({'mimic_version':'3.1','source_table':'test.'+table,'observation_cutoff_applied':False,'cohort_sha256':m.sha(self.p.original),'output_sha256':m.sha(path)}))
        return path
    def test_dry_run_no_children(self):
        with patch.object(self.p,'validate_cohort'),patch.object(self.p,'execute',side_effect=AssertionError('child started')):
            result=self.p.run()
        self.assertEqual(result['status'],'PLAN_ONLY'); self.assertFalse((self.p.base/'pipeline_reports').exists())
        self.assertEqual(sum(x['status']=='REMOTE_REQUIRED' for x in result['stages']),5)
    def test_raw_verified_and_corruption(self):
        stage=self.p.raw_stages[0]; path=self.raw_fixture(stage[2],stage[3][0]); self.p.raw_stage(*stage)
        self.assertEqual(self.p.results[-1]['status'],'REUSED_VERIFIED')
        path.write_bytes(b'changed'); self.p.cache.clear()
        with self.assertRaisesRegex(RuntimeError,'Checksum mismatch'): self.p.raw_stage(*stage)
    def test_remote_disabled(self):
        self.p.a.dry_run=False
        with patch.object(self.p,'execute',side_effect=AssertionError('child started')):
            with self.assertRaisesRegex(RuntimeError,'remote acquisition disabled'): self.p.raw_stage(*self.p.raw_stages[0])
    def test_remote_cap_required(self):
        self.p.a.dry_run=False; self.p.a.allow_bigquery=True
        with self.assertRaisesRegex(RuntimeError,'explicit billing project'): self.p.raw_stage(*self.p.raw_stages[0])
    def test_release_validation(self):
        folder=self.p.base/'test'; folder.mkdir(); output=folder/'out'; output.write_bytes(b'fixture')
        (folder/'summary.json').write_text(json.dumps({'approved_predictors':0,'input_sha256':{str(self.p.temporal):m.sha(self.p.temporal)},'output_sha256':{'out':m.sha(output)}}))
        self.p.release(folder); output.write_bytes(b'changed'); self.p.cache.clear()
        with self.assertRaisesRegex(RuntimeError,'Checksum mismatch'): self.p.release(folder)
    def test_invalid_output_name(self):
        with self.assertRaisesRegex(RuntimeError,'Unsafe artifact name'): self.p.paths(self.root,{'../escape':'0'*64})
    def test_partial_raw_fails_closed(self):
        stage=self.p.raw_stages[0]; stage[2].mkdir(parents=True)
        with self.assertRaises(FileNotFoundError): self.p.raw_stage(*stage)

if __name__=='__main__': unittest.main()
