"""Candidate fluid documentation aggregates, not physiological balance estimates."""
import numpy as np
import pandas as pd
KEYS=['subject_id','hadm_id']


def require(ok, message):
    if not ok: raise RuntimeError(message)


def volume(values, units, maximum):
    factor=units.astype('string').str.strip().str.lower().map({'ml':1.,'l':1000.})
    x=pd.to_numeric(values,errors='coerce')*factor
    return x.where(np.isfinite(x) & x.ge(0) & x.le(maximum))


def classify_fluid(frame, source, cfg):
    d=frame.copy()
    d['fluid_group']='unmapped'
    d['volume_ml']=np.nan
    d['fluid_status']='not_strict'
    eligible=d.eligible_strict.copy()
    if source=='inputevents':
        d['fluid_group']=d.ordercategoryname.map(cfg['input_categories']).fillna('unmapped')
        allowed=d.fluid_group.isin(cfg['input_allowed'])
        status=d.statusdescription.astype('string').str.strip().str.lower().isin(cfg['completed_statuses'])
        # Exclude ALL components of any multi-item or duplicate order segment.
        # Check only strict evidence, not future records; same-order component ambiguity
        # can therefore remain if another component is not yet available.
        segment=KEYS+['stay_id','orderid','starttime','endtime']
        strict=d.loc[eligible]
        ambiguous=d.index.isin(strict.index[strict.duplicated(segment,keep=False)]) | d.orderid.isna() | d.stay_id.isna()
        v=volume(d.amount,d.amountuom,cfg['max_record_volume_ml'])
        d.loc[eligible,'fluid_status']='unmapped_or_excluded_category'
        d.loc[eligible&allowed,'fluid_status']='status_unverified'
        d.loc[eligible&allowed&status,'fluid_status']='ambiguous_order_component'
        ok=eligible&allowed&status&~ambiguous
    elif source=='outputevents':
        d.loc[d.itemid.isin(cfg['urine_ids']),'fluid_group']='urine'
        d.loc[d.itemid.eq(cfg['irrigant_in']),'fluid_group']='irrigant_in'
        d.loc[d.itemid.eq(cfg['irrigant_out']),'fluid_group']='irrigant_out'
        # Restricted, explicit dictionary label patterns. Other output is retained, not summed.
        label=d.label.astype('string').str.lower().str.strip()
        other=label.str.fullmatch(r'(chest tube( #[0-9]+)?|rectal tube|emesis|ostomy|colostomy|ileostomy|jp drain( #[0-9]+)?|jackson pratt( #[0-9]+)?)',na=False)
        d.loc[d.fluid_group.eq('unmapped')&other,'fluid_group']='other_output'
        allowed=d.fluid_group.ne('unmapped')
        # Irrigation input may be recorded with either sign; apply reference convention.
        raw=d.value.where(d.fluid_group.ne('irrigant_in'),d.value.abs())
        v=volume(raw,d.valueuom,cfg['max_record_volume_ml'])
        strict=d.loc[eligible]
        duplicate=d.index.isin(strict.index[strict.duplicated(KEYS+['stay_id','itemid','charttime','value','valueuom'],keep=False)])
        d.loc[eligible,'fluid_status']='unmapped_output'
        d.loc[eligible&allowed,'fluid_status']='ambiguous_duplicate_output'
        ok=eligible&allowed&~duplicate&d.stay_id.notna()
    else: raise ValueError(source)
    d.loc[ok,'fluid_status']='invalid_or_unverified_volume'
    good=ok&v.notna()
    d.loc[good,'volume_ml']=v.loc[good]
    d.loc[good,'fluid_status']='volume_candidate'
    d['predictor_approved_strict']=False
    require(d.loc[d.volume_ml.notna(),'eligible_strict'].all(),'Ineligible volume')
    return d


def sum_or_na(series):
    return float(series.sum()) if len(series) else np.nan


def aggregate(cohort, inp, out, proc, chart, cfg):
    rows=[]
    def groups(d): return {k:g for k,g in d.groupby(KEYS,sort=False)}
    ig,og,pg,cg=map(groups,(inp,out,proc,chart))
    for r in cohort.loc[cohort.landmark_eligible].itertuples(index=False):
        key=(r.subject_id,r.hadm_id)
        i,o,p,c=[g.get(key,d.iloc[:0]) for g,d in zip((ig,og,pg,cg),(inp,out,proc,chart))]
        for hours in [*cfg['windows_hours'],None]:
            low=max(r.observation_start,r.prediction_time-pd.Timedelta(hours=hours)) if hours is not None else r.observation_start
            a=i.loc[i.eligible_strict & i.starttime.ge(low) & i.event_time.ge(low)]
            b=o.loc[o.eligible_strict & o.event_time.ge(low)]
            q=p.loc[p.eligible_strict & p.starttime.ge(low) & p.event_time.ge(low) & p.statusdescription.astype('string').str.lower().str.strip().isin(cfg['completed_statuses']) & p.value.notna() & p.itemid.isin(cfg['rrt_procedures'])]
            z=c.loc[c.eligible_strict & c.event_time.ge(low) & c.itemid.isin(cfg['rrt_chart_ids']) & (c.valuenum.notna()|c.value.notna())]
            av=a.loc[a.volume_ml.notna()]; bv=b.loc[b.volume_ml.notna()]
            u=bv.loc[bv.fluid_group.isin(['urine','irrigant_in','irrigant_out'])].copy()
            # Require same-stay, same-charttime irrigant in/out pair to avoid
            # subtracting unrelated irrigation or crossing window boundaries.
            irrig=u.loc[u.fluid_group.isin(['irrigant_in','irrigant_out'])]
            bad_irrig=False
            for _,g in irrig.groupby(['stay_id','event_time'],dropna=False):
                if set(g.fluid_group)!={'irrigant_in','irrigant_out'}: bad_irrig=True
            invalid_urine=b.fluid_group.isin(['urine','irrigant_in','irrigant_out']) & b.volume_ml.isna()
            signed=u.volume_ml.where(u.fluid_group.ne('irrigant_in'),-u.volume_ml)
            urine=sum_or_na(signed)
            if bad_irrig or invalid_urine.any() or (pd.notna(urine) and urine<0): urine=np.nan
            other=sum_or_na(bv.loc[bv.fluid_group.eq('other_output'),'volume_ml'])
            intake=sum_or_na(av.volume_ml)
            # Partial recorded output includes only selected verified categories.
            # Do not publish net when no output or unresolved urine is present.
            parts=[x for x in (urine,other) if pd.notna(x)]
            output=sum(parts) if parts and not bad_irrig and not invalid_urine.any() and not (len(u) and pd.isna(urine)) else np.nan
            modes=set(q.itemid.map(cfg['rrt_procedures']).dropna())
            chart_modes=z.loc[z.itemid.eq(227290),'value'].astype('string').str.strip().str.upper()
            modes.update(chart_modes[chart_modes.isin(['CVVH','CVVHD','CVVHDF','SCUF','CRRT'])].dropna())
            modes=sorted(modes)
            # Union completed treatment intervals per stay; do not double count
            # overlapping modality records or claim that no record means no RRT.
            duration=np.nan
            if len(q):
                duration=0.0
                for _, intervals in q.groupby('stay_id',dropna=False):
                    left=right=None
                    for start,end in intervals[['starttime','endtime']].sort_values('starttime').itertuples(index=False,name=None):
                        if right is None: left,right=start,end
                        elif start<=right: right=max(right,end)
                        else: duration+=(right-left).total_seconds()/60; left,right=start,end
                    if right is not None: duration+=(right-left).total_seconds()/60
            removal=z.loc[z.itemid.isin(cfg['rrt_chart_removal_ids'])].copy()
            removal['documented_volume_ml']=volume(removal.valuenum,removal.valueuom,cfg['max_record_volume_ml'])
            row=dict(subject_id=key[0],hadm_id=key[1],window='full' if hours is None else f'{hours}h',window_hours=(r.prediction_time-low).total_seconds()/3600,
                     recorded_selected_intake_ml=intake,recorded_selected_output_ml=output,recorded_partial_net_ml=intake-output if pd.notna(intake) and pd.notna(output) else np.nan,
                     recorded_urine_ml=urine,recorded_other_output_ml=other,input_strict_rows=len(a),input_volume_rows=len(av),output_strict_rows=len(b),output_volume_rows=len(bv),
                     unresolved_irrigation=bool(bad_irrig or invalid_urine.any()),rrt_completed_procedure_rows=len(q),rrt_chart_evidence_rows=len(z),rrt_modalities='|'.join(modes) or None,
                     rrt_removal_volume_observations=int(removal.documented_volume_ml.notna().sum()),rrt_completed_interval_minutes=duration,predictor_approved_strict=False)
            for itemid in cfg['rrt_chart_removal_ids']:
                # Separate latest recorded measurement by item; do not combine
                # ultrafiltrate, hourly removal and HD output into a net loss.
                rr=removal.loc[removal.itemid.eq(itemid)&removal.documented_volume_ml.notna()].sort_values(['event_time','available_time'])
                row[f'rrt_latest_{itemid}_ml']=float(rr.documented_volume_ml.iloc[-1]) if len(rr) else np.nan
            for category in cfg['input_allowed']:
                row[f'{category}_ml']=sum_or_na(av.loc[av.fluid_group.eq(category),'volume_ml'])
            # No inferred measurement duration or weight-adjusted rate.
            row['urine_ml_kg_hour']=np.nan
            rows.append(row)
    return pd.DataFrame(rows)
