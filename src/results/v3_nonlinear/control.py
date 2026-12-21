"""Common candidates, k=1 objective, frozen full-policy history. Retrospective controls only."""
from core import *
PHYS='PhysDrill-Transformer'
def run(c):
    f=c.full
    targets=[]
    for flag in ([True,False] if c.forge else [True,False]):
        pick=f[(f.recommended==flag)&(f.candidate_count==81)]
        if not len(pick):continue
        targets.append((pick.depth_m-f.depth_m.median()).abs().idxmin())
    anatomy=[]
    results=[]
    traj=c.raw.copy()
    bounds=c.per.bounds
    g=c.g
    for i,idx in enumerate(c.ids):
        if not c.prev[i]:
            start=idx
            prev=None
        row=c.x[i]
        old=f.iloc[i]
        past=traj[max(start,idx-128):idx]
        state=c.per.estimate(row,past)
        lo,hi=state.lo,state.hi
        wide_lo=np.maximum(bounds[0,:2],row[:2]*[.76,.75])
        wide_hi=np.minimum(bounds[1,:2],row[:2]*[1.24,1.25])
        if prev is not None:
            lo,hi=np.maximum(lo,prev-state.ramp),np.minimum(hi,prev+state.ramp)
            wide_lo,wide_hi=np.maximum(wide_lo,prev-[35,12]),np.minimum(wide_hi,prev+[35,12])
        assert np.allclose(lo,[old.wob_min_kn,old.rpm_min]) and np.allclose(hi,[old.wob_max_kn,old.rpm_max])
        small=g.grid(lo,hi)
        wide=g.grid(wide_lo,wide_hi)
        assert len(small)==old.candidate_count
        acts=np.concatenate([row[None,:2],small,wide])
        # Evaluate each grid with the archived batch size to preserve floating-point tie breaks.
        def evaluate(grid):
            return c.predictor.compare(row,past,np.concatenate([row[None,:2],grid]),PHYS)
        first=evaluate(small)
        extra=evaluate(wide) if len(wide) else first
        preds,rop,sd,torque,bmse=[np.concatenate([a,b[1:]]) for a,b in zip(first,extra)]
        assert len(rop)==len(acts)
        z=preds-preds[0]
        gain=z.mean(1)-z.std(1,ddof=1)
        safe=rop-sd
        ratio=np.divide(bmse,rop,out=np.full_like(rop,np.nan),where=rop>0)
        e=g.energy(acts,torque,safe,c.diam[i])
        score=np.divide(e,safe,out=np.full_like(e,np.nan),where=safe>0)
        inside=((acts>=lo-1e-9)&(acts<=hi+1e-9)).all(1)
        equip=((torque>=bounds[0,2])&(torque<=bounds[1,2])&
               (row[6:]>=bounds[0,3:]).all()&(row[6:]<=bounds[1,3:]).all())
        phys=(acts>0).all(1)&(preds>0).all(1)&np.isfinite(ratio)
        guard=(gain>=0)&(safe>0)&(rop>=rop[0])
        common=inside&equip&phys&guard&np.isfinite(score)
        improve=(gain>0)&np.isfinite(score[0])&(score<score[0])&(e<=e[0])&(bmse<=bmse[0])
        eligible=common&improve
        candidate=np.arange(len(acts))
        def choose(mask):
            valid=mask&(candidate>0)
            return int(np.argmin(np.where(valid,score,np.inf))) if valid.any() else 0
        anchor=choose(eligible&(candidate<=len(small)))
        assert (anchor!=0)==old.recommended and np.array_equal(acts[anchor],[old.wob_kn,old.rpm])
        assert eligible[1:1+len(small)].sum()==old.eligible_count
        if i in targets:
            reason=np.select([~inside,~equip,~(preds>0).all(1),~phys,~guard,~np.isfinite(score),~improve,
                             candidate==anchor],
                            ['bounds_or_scaling','equipment_support','nonpositive_seed','physical_invalid',
                             'uncertainty_rop_guard','invalid_robust_ratio','objective_non_improvement','selected_optimal'],
                            default='eligible_not_selected')
            data=dict(well=c.well,depth_m=old.depth_m,accepted=old.recommended,regime=old.regime,
                      candidate_id=candidate,wob_index=(candidate-1)%9,rpm_index=(candidate-1)//9,
                      wob_kn=acts[:,0],rpm=acts[:,1],torque_knm=torque,rop_mph=rop,rop_sd_mph=sd,bmse_mpa=bmse,
                      bmse_per_rop=ratio,robust_rop_mph=safe,robust_bmse_mpa=e,robust_ratio=score,lower_gain_mph=gain,
                      inside=inside,equipment_pass=equip,physical_pass=phys,guard_pass=guard,objective_pass=improve,
                      eligible=eligible,selected=candidate==anchor,stage=reason,ref_wob_kn=row[0],ref_rpm=row[1],
                      ref_rop_mph=rop[0],ref_bmse_mpa=bmse[0],ref_robust_ratio=score[0],wob_lo=lo[0],wob_hi=hi[0],
                      rpm_lo=lo[1],rpm_hi=hi[1],**{f'rop_seed_{s}':preds[:,l] for l,s in enumerate(r.SEEDS)})
            anatomy.append(pd.DataFrame(data).iloc[1:82])
        # Fixed scorer in all four cells. Eligibility is the only switch.
        viable=phys&np.isfinite(score)&np.isfinite(score[0])&(score<score[0])
        for scaling in (0,1):
            for reject in (0,1):
                valid=viable.copy()
                if scaling:valid &=inside
                if reject:valid &=equip&guard&improve
                sel=choose(valid)
                assert not old.recommended or sel
                results.append(dict(well=c.well,depth_m=old.depth_m,scaling=scaling,rejection=reject,
                    matched=old.recommended,recommended=bool(sel),wob_kn=acts[sel,0],rpm=acts[sel,1],
                    torque_knm=torque[sel],rop_mph=rop[sel],bmse_mpa=bmse[sel],bmse_per_rop=ratio[sel],
                    paired_ref_rop_mph=rop[0],paired_ref_bmse_mpa=bmse[0],paired_ref_bmse_per_rop=ratio[0],
                    common_violation=not common[sel],changed_vs_anchor=not np.array_equal(acts[sel],acts[anchor])))
        prev=acts[anchor].copy()
        if anchor:
            end=c.ids[i+1] if i+1<len(c.ids) else len(traj)
            for h in range(idx,end):
                traj[h,:2]=prev
                traj[h,5]=c.predictor.torque(c.raw[h],prev[None,:])[0]
    if anatomy:pd.concat(anatomy).to_csv(TMP/f'{c.well}_anatomy.csv',index=False)
    pd.DataFrame(results).to_csv(TMP/f'{c.well}_control.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print('control',c.well,len(results))
if __name__=='__main__':run(Setup(sys.argv[1]))
