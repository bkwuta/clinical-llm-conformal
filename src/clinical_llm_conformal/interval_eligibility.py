"""Conservative completed-interval evidence; no retrospective prorating."""
import pandas as pd
from clinical_llm_conformal.event_eligibility import classify_events, SourcePolicy


def classify_completed(events, cohort, source):
    if source not in {'inputevents','procedureevents'}:
        raise ValueError(source)
    if not {'starttime','endtime','storetime'} <= set(events):
        raise ValueError('Missing interval timestamps')
    policy = SourcePolicy(source, 'endtime', 'storetime', 'documentation_timestamp')
    out = classify_events(events, cohort, policy=policy)
    start = pd.to_datetime(out.starttime, errors='coerce')
    end = out.event_time
    valid = start.notna() & end.notna() & start.le(end) & start.ge(out.observation_start)
    bad = out.eligible_strict & ~valid
    out.loc[bad,'temporal_status'] = 'interval_start_invalid_or_before_window'
    out['eligible_strict'] = out.temporal_status.eq('available_before_cutoff')
    out['eligible_with_proxy'] = out.eligible_strict
    # Explicit independent check on all rows, including boundary conditions.
    expected = (out.landmark_eligible.eq(True) & valid & end.lt(out.prediction_time)
                & out.available_time.ge(end) & out.available_time.lt(out.prediction_time))
    if not out.eligible_strict.eq(expected.fillna(False)).all():
        raise RuntimeError('Independent interval eligibility mismatch')
    return out
