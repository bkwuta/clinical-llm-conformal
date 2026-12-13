"""Validate candidate mappings against local MIMIC-IV dictionaries."""
import argparse
from collections import Counter
from pathlib import Path
import pandas as pd
from clinical_llm_conformal.clinical_catalog import load_clinical_catalog
from clinical_llm_conformal.unit_conversion import normalize_numeric


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dictionary-root',type=Path,default=Path('/data/mimiciv/reference/v3.1/dictionaries'))
    p.add_argument('--review-root',type=Path,help='Alternative: use dictionary review CSVs')
    args=p.parse_args()
    c=load_clinical_catalog('configs/clinical_features.yaml','configs/clinical_groups.yaml')
    if args.review_root:
        tables={t:pd.read_csv(args.review_root/f'{t}_items.csv') for t in ('chartevents','labevents')}
    else:
        tables={'chartevents':pd.read_parquet(args.dictionary_root/'d_items.parquet'),'labevents':pd.read_parquet(args.dictionary_root/'d_labitems.parquet')}
    tables={t:d.set_index('itemid',verify_integrity=True) for t,d in tables.items()}
    c.validate_dictionaries(tables)
    legacy={220045,220210,220277,220179,220180,220181,220052,220050,220051,223900,220739,223901,223761,225664,223951,224308,223835,220621,223830,223762,224689,224690,226531,226537,226512,225312,225310,225309,220227,224322,220274,226730,226707,224422,227243,224167,224643}
    assert all(('chartevents',i) in c.source_index for i in legacy)
    assert c.lookup('chartevents',220179)['fine_group']=='blood_pressure'
    assert c.lookup('chartevents',-1)['mapping_status']=='unmapped'
    assert c.demographic_groups['age'] != c.demographic_groups['sex']
    assert abs(normalize_numeric(98.6,'°F','degC','fahrenheit_to_celsius')[0]-37)<1e-9
    assert normalize_numeric(1,'lb','kg','pounds_to_kg')[0]==0.45359237
    assert normalize_numeric(1,'Inch','cm','inches_to_cm')[0]==2.54
    assert normalize_numeric(120,'mmHg','mmHg','identity')[0]==120
    assert normalize_numeric(120,None,'mmHg','identity')[2]=='unit_missing'
    assert normalize_numeric(120,'kg','mmHg','identity')[2]=='unit_mismatch'
    assert normalize_numeric(1,'mg/dL',None,'unverified')[2]=='unit_unverified'
    print('Features:',len(c.features))
    print('Source mappings:',len(c.source_index))
    print('By source:',dict(Counter(t for t,i in c.source_index)))
    print('Broad groups:',dict(Counter(g['broad_group'] for g in c.groups.values())))
    print('Mapping statuses:',dict(Counter(f['mapping_status'] for f in c.features.values())))
    print('Legacy chart items mapped:',len(legacy))
    print('PRE-3.5 candidate catalog validation: PASS')

if __name__=='__main__': main()
