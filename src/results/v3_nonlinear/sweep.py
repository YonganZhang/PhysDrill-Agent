from core import *
from dataclasses import replace
def run(c,k,variant=None):
    path=c.trace(k) if variant is None else c.variant(variant)
    if path.exists():return
    g=c.g
    g.POLICY_SPECS['uncertainty_multiplier']=k
    traj=c.raw.copy()
    initial=c.predictor.compare
    def capture(*args):
        result=initial(*args)
        capture.actions=args[2]
        capture.preds=result[0]
        return result
    c.predictor.compare=capture
    rows=[]
    for i,idx in enumerate(c.ids):
        if not c.prev[i]:
            start=idx
            previous=None
        row=c.raw[idx]
        past=traj[max(start,idx-128):idx]
        state=c.per.estimate(row,past)
        original=state
        if variant=='no_scaling':
            state=replace(original,lo=np.maximum(c.per.bounds[0,:2],row[:2]*[.76,.75]),
                     hi=np.minimum(c.per.bounds[1,:2],row[:2]*[1.24,1.25]),ramp=np.array(g.POLICY_SPECS['wob_rpm_base_max_ramp']))
        s=c.dec.decide(variant if variant in g.POLICIES else 'guarded',row,past,state,previous)
        a=np.array([s['wob_kn'],s['rpm']])
        y=capture.preds[np.flatnonzero((capture.actions==a).all(1))[0]]
        delta=y-capture.preds[0]
        guard=delta.mean()>=delta.std(ddof=1) and y.mean()>y.std(ddof=1) and y.mean()>=capture.preds[0].mean()
        lo,hi=original.lo,original.hi
        if previous is not None:lo,hi=np.maximum(lo,previous-original.ramp),np.minimum(hi,previous+original.ramp)
        bounds=((a>=lo-1e-9)&(a<=hi+1e-9)).all()
        common=not bounds or s['equipment_out_of_support'] or s['physical_invalid'] or not guard
        if variant not in ('static_grid','sequence_unconstrained'):assert not (s['recommended'] and s['guardrail_violation'])
        if k==1 and variant!='no_scaling':assert bool(common)==bool(s['guardrail_violation'])
        rows.append(dict(depth_m=c.m.depth_m.iat[i],bit_run_start_ft=c.m.bit_run_start_ft.iat[i],
            history_bins=len(past),regime=state.regime,wear_proxy=state.wear,hardness_shift=state.hardness_shift,
            common_bounds_fail=not bounds,common_guard_fail=not guard,common_violation=common,**s))
        if s['recommended'] and variant!='no_writeback':
            end=c.ids[i+1] if i+1<len(c.ids) else len(traj)
            for h in range(idx,end):
                traj[h,:2]=a
                traj[h,5]=c.predictor.torque(c.raw[h],a[None,:])[0]
        previous=a.copy()
    c.predictor.compare=initial
    df=pd.DataFrame(rows)
    df.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    print(c.well,variant,k,len(df),df.recommended.sum(),flush=True)
if __name__=='__main__':
    c=Setup(sys.argv[1])
    for k in [1.,0.,.25,.5,.75,1.25,1.5,1.75,2.]:
        run(c,k)

    for variant in ('no_scaling','no_writeback','static_grid','sequence_unconstrained'):run(c,1.,variant)
