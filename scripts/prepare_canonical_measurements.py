"""Map existing classified chart records without changing temporal eligibility."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from clinical_llm_conformal.clinical_catalog import load_clinical_catalog
from clinical_llm_conformal.canonical_events import canonicalize_events


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mimic-root',type=Path,default=Path('/data/mimiciv'))
    p.add_argument('--cohort-name',default='clinicrealm_200')
    p.add_argument('--cutoff-hours',type=float,default=24)
    p.add_argument('--input-dir',type=Path,help='Directory containing classified_chartevents.parquet')
    p.add_argument('--output-dir',type=Path,help='Separate output directory (required with --input-dir)')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    root=a.mimic_root/'derived/temporal_clinical'/f'{a.cohort_name}_{a.cutoff_hours:g}h'
    if a.input_dir is not None and a.output_dir is None:
        p.error('--input-dir requires --output-dir to protect legacy results')
    source=(a.input_dir or root/'chartevents')/'classified_chartevents.parquet'
    dest=a.output_dir or root/'canonical_measurements/chartevents'
    if a.input_dir is not None and dest.resolve() == (root/'canonical_measurements/chartevents').resolve():
        p.error('Explicit input must not use the legacy canonical output directory')
    if not source.is_file():
        raise FileNotFoundError(source)
    dest.mkdir(parents=True,exist_ok=True)
    names=['classified.parquet','strict.parquet','proxy_inclusive.parquet','item_normalization_summary.csv','summary.json']
    if not a.overwrite and any((dest/n).exists() for n in names):
        raise FileExistsError('Output exists; use --overwrite')
    features=Path('configs/clinical_features.yaml'); groups=Path('configs/clinical_groups.yaml')
    cat=load_clinical_catalog(features,groups)
    events=pd.read_parquet(source)
    if not events.source_table.eq('chartevents').all():
        raise ValueError('Unexpected source table')
    out=canonicalize_events(events,cat)
    pd.testing.assert_frame_equal(out[events.columns],events)
    strict=out.loc[out.eligible_strict].copy()
    proxy=out.loc[out.eligible_with_proxy].copy()
    assert (~out.eligible_strict | out.eligible_with_proxy).all()
    for frame in (strict,proxy):
        assert (frame.event_time < frame.prediction_time).all()
        assert (frame.available_time < frame.prediction_time).all()
        assert (frame.event_time >= frame.observation_start).all()
        assert frame.landmark_eligible.all()
    assert not out.predictor_approved_strict.any()
    for name,frame in zip(names[:3],(out,strict,proxy)):
        temp=dest/(name+'.partial')
        frame.to_parquet(temp,index=False,compression='zstd')
        temp.replace(dest/name)
    report=(strict.groupby(['itemid','feature_id','normalization_status'],dropna=False).size().rename('records').reset_index())
    report.to_csv(dest/names[3],index=False)
    summary={'source':str(source),'catalog_provenance':cat.provenance,'config_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (features,groups)},'classified':len(out),'strict':len(strict),'proxy_inclusive':len(proxy),'mapped_items':int(out.loc[out.feature_id.notna(),'itemid'].nunique()),'unmapped_records':int(out.feature_id.isna().sum()),'strict_normalization_counts':strict.normalization_status.value_counts().to_dict(),'strict_value_review':int(strict.flag_value_review.sum()),'strict_predictor_approved':int(strict.predictor_approved_strict.sum())}
    (dest/names[4]).write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    print('Saved:',dest)
    print('PRE-4.3c expanded canonical measurement preparation: PASS' if a.input_dir is not None else 'PRE-3.6d canonical measurement preparation: PASS')

if __name__=='__main__': main()
