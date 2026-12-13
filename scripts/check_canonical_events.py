"""Synthetic checks for lossless mapping and explicit unit provenance."""
import math
import pandas as pd
from clinical_llm_conformal.clinical_catalog import load_clinical_catalog
from clinical_llm_conformal.canonical_events import canonicalize_events


def main():
    cat=load_clinical_catalog('configs/clinical_features.yaml','configs/clinical_groups.yaml')
    cases=[(223761,98.6,'°F','98.6'),(226531,100,None,'100'),(223835,1,None,'1'),(220621,100,'mg/dL','100'),(225664,100,None,'100'),(220739,4,None,'Spontaneously'),(223951,None,None,'Normal'),(220181,84147,'mmHg','84147'),(224422,20,'bpm','20'),(223830,7.4,'units','7.4'),(999999,1,None,'1')]
    df=pd.DataFrame(cases,columns=['itemid','valuenum','valueuom','value'])
    df['source_table']='chartevents'; df['subject_id']=1; df['hadm_id']=2
    df['event_time']=pd.Timestamp('2025-01-01'); df['available_time']=df.event_time
    df['eligible_strict']=True; df['eligible_with_proxy']=True
    out=canonicalize_events(df,cat)
    pd.testing.assert_frame_equal(out[df.columns],df)
    assert math.isclose(out.loc[0,'normalized_numeric_value'],37)
    assert math.isclose(out.loc[1,'normalized_numeric_value'],45.359237)
    assert out.loc[1,'normalization_status']=='normalized_label_unit'
    assert pd.isna(out.loc[2,'normalized_numeric_value'])
    assert out.loc[3,'canonical_unit']=='mg/dL'
    assert out.loc[4,'normalization_status']=='unit_missing'
    assert out.loc[5,'normalized_numeric_value']==4
    assert out.loc[5,'normalized_text_value']=='Spontaneously'
    assert out.loc[6,'normalized_text_value']=='Normal'
    assert out.loc[7,'flag_value_review']
    assert out.loc[8,'canonical_unit']=='insp/min'
    assert out.loc[9,'canonical_unit']=='1'
    assert out.loc[10,'mapping_status']=='unmapped'
    assert not out.predictor_approved_strict.any()
    print('PRE-3.6d synthetic canonical checks: PASS')

if __name__=='__main__': main()
