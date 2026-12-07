"""Experiment B: original forward-model and optimizer diagnostics.
Run beside inversion.py and sedapp_py.py. No original files are edited.
"""
import sys, time, json, csv, inspect, hashlib, platform
from pathlib import Path
from datetime import datetime
import numpy as np
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
WORK=Path(__file__).resolve().parent
sys.path.insert(0,str(WORK))
import inversion as inv
import sedapp_py as sed
LAM=.001
MAXITER=14
SEED=20261130
SMOKE=False  # keep False for research runs

def main():
    out=WORK/'revision_results'/'experiment_B'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    def log(s):
        s=f'[{time.strftime("%H:%M:%S")}] {s}'; print(s,flush=True)
        with (out/'run_log.txt').open('a',encoding='utf-8') as f: f.write(s+'\n')
    def save(name,rows):
        if not rows: return
        with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    def js(name,obj): (out/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
    assert Path(inv.__file__).resolve()==WORK/'inversion.py'
    assert Path(sed.__file__).resolve()==WORK/'sedapp_py.py'
    assert (inv.N_KNOT,inv.N_DATA,inv.NX,inv.K,inv.SEED,inv.FD_EPS)==(12,400,120,50,42,3.)
    assert (inv.L,inv.DT,inv.T1)==(15000.,4.,200.)
    with np.load(WORK/'checkpoints/truth.npz') as f: clean=f['d_clean'].copy()
    with np.load(WORK/'checkpoints/lam_0.001.npz') as f: archive=f['e_opt'].copy(); oldJ=float(f['J'])
    truth=inv.E_TRUE_KNOTS.copy(); rng=np.random.default_rng(inv.SEED)
    rng.normal(0,.01*np.std(clean),inv.N_DATA)
    sigma=float(.03*np.std(clean)); obs=clean+rng.normal(0,sigma,inv.N_DATA)
    def obj(e,p):
        m=float(.5*np.sum(((p-obs)/sigma)**2)); r=float(.5*LAM*(e@inv.R_MAT@e)); return m,r,m+r
    def rmse(e): return float(np.sqrt(np.mean((e-truth)**2)))
    offsets=np.linspace(-4,4,81) if not SMOKE else np.array([-.1,0.,.1])
    ko=np.linspace(-3,3,61) if not SMOKE else offsets
    knots=[0,5,11] if not SMOKE else [5]
    steps=[.05,.1,.25,.5,1.,2.,3.] if not SMOKE else [.1,3.]
    starts=[('constant_minus20',np.full(12,-20.)),('constant_plus20',np.full(12,20.))]
    rng=np.random.default_rng(SEED)
    for i in range(6): starts.append((f'random_smooth_{i+1:02d}',np.interp(inv.KNOT_T,np.linspace(inv.KNOT_T[0],inv.KNOT_T[-1],4),rng.uniform(-40,40,4))))
    if SMOKE: starts=starts[:1]
    js('manifest.json',dict(mode='smoke' if SMOKE else 'full',python=sys.version,executable=sys.executable,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,lambda_value=LAM,noise_fraction=.03,sigma=sigma,noise_seed=inv.SEED,multistart_seed=SEED,maxiter=MAXITER if not SMOKE else 1,offsets=offsets.tolist(),knot_offsets=ko.tolist(),knots_one_based=[j+1 for j in knots],fd_steps=steps,blind_starts={k:v.tolist() for k,v in starts},hashes={n:hashlib.sha256((WORK/n).read_bytes()).hexdigest() for n in ('inversion.py','sedapp_py.py','checkpoints/truth.npz','checkpoints/lam_0.001.npz',Path(__file__).name)}))
    log(f'Output: {out}; SMOKE={SMOKE}')
    plain={k:inv.forward(e,keep_full=True) for k,e in [('truth',truth),('archive',archive)]}
    if not np.allclose(plain['truth'][0],clean,rtol=0,atol=1e-8) or not np.isclose(obj(archive,plain['archive'][0])[2],oldJ,rtol=1e-8,atol=1e-6): raise RuntimeError('Experiment A consistency check failed')
    # Record the actual hekou_x used by the original deposition routine.
    # Only insert a recorder into an in-memory copy; restore after every call.
    original=sed.dual_litho_chenji; source=inspect.getsource(original)
    marker='    jl[wd == 0] = 0.0'
    if source.count(marker)!=1: raise RuntimeError('Unexpected source; trace aborted')
    records=[]
    def record(i,mouth,wd,z): records.append((int(i),float(mouth),(wd==0).copy(),z.copy()))
    ns=dict(original.__globals__); ns['_b_record']=record
    exec(compile(source.replace(marker,marker+'\n    _b_record(i_step, hekou_x, wd, z_int)'),'<B_trace>','exec'),ns)
    traced=ns[original.__name__]
    def trace(e):
        records.clear(); sed.dual_litho_chenji=traced
        try: p,res=inv.forward(e,keep_full=True)
        finally: sed.dual_litho_chenji=original
        if [r[0] for r in records]!=list(range(inv.K)): raise RuntimeError('Trace time-step mismatch')
        return dict(e=e.copy(),pred=p,J=obj(e,p)[2],mouth=np.array([r[1] for r in records]),dry=np.stack([r[2] for r in records]),zpre=np.stack([r[3] for r in records]),shore=res['shoreline_x'].copy()),res
    anchors={}; checks=[]
    for name,e in [('truth',truth),('archive',archive)]:
        a,res=trace(e); anchors[name]=a
        diffs={k:float(np.max(np.abs(res[k]-plain[name][1][k]))) for k in ('wd_matrix','z_matrix','layer_thickness_matrix','sand_fraction_matrix','porosity_matrix','shoreline_x')}
        passed=all(v<=1e-8 for v in diffs.values()); checks.append(dict(anchor=name,**diffs,pass_check=passed))
        log(f'Trace equivalence {name}: {passed}, J={a["J"]:.8f}')
    save('B0_instrumentation_check.csv',checks)
    if not all(r['pass_check'] for r in checks): raise RuntimeError('Tracing altered results')
    np.savez_compressed(out/'B_inputs.npz',truth=truth,archive=archive,obs=obs,clean=clean,sigma=sigma,time=inv.TIME,knot_t=inv.KNOT_T,well_indices=inv.IW,truth_zpre=anchors['truth']['zpre'],truth_mouth=anchors['truth']['mouth'],archive_mouth=anchors['archive']['mouth'])
    scan_rows=[]; pairs=[]; scans={}
    def scan(label,name,direction,grid):
        base=anchors[name]; series=[]; log(f'Scan {label}: {len(grid)} points')
        for x in grid:
            e=base['e']+x*direction
            if np.any(abs(e)>100): raise RuntimeError('Scan outside original bounds')
            a=trace(e)[0] if x!=0 else base; series.append(a)
            m,r,j=obj(e,a['pred'])
            scan_rows.append(dict(scan=label,anchor=name,offset_m=float(x),misfit=m,reg=r,J=j,rmse_m=rmse(e),mouth_changed_steps_vs_anchor=int(np.count_nonzero(a['mouth']!=base['mouth'])),dry_changed_cells_steps_vs_anchor=int(np.count_nonzero(a['dry']!=base['dry']))))
        for i,(a,b) in enumerate(zip(series[:-1],series[1:])):
            mouth=b['mouth']-a['mouth']; dry=b['dry']!=a['dry']; dx=float(grid[i+1]-grid[i]); dp=b['pred']-a['pred']
            pairs.append(dict(scan=label,anchor=name,left_m=float(grid[i]),right_m=float(grid[i+1]),step_m=dx,delta_J=b['J']-a['J'],abs_delta_J=abs(b['J']-a['J']),abs_delta_J_per_m=abs(b['J']-a['J'])/dx,mouth_changed_steps=int(np.count_nonzero(mouth)),mouth_max_abs_jump_m=float(np.max(abs(mouth))),dry_changed_cells_steps=int(np.count_nonzero(dry)),first_mouth_change_step=int(np.flatnonzero(mouth)[0]+1) if np.any(mouth) else 0,prediction_rms_change_m=float(np.sqrt(np.mean(dp**2))),prediction_max_abs_change_m=float(np.max(abs(dp)))))
        np.savez_compressed(out/f'{label}.npz',offsets=grid,direction=direction,**{k:np.stack([a[k] for a in series]) for k in ('e','pred','J','mouth','dry','shore')})
        scans[label]=(grid,np.array([a['J'] for a in series])); save('B1_B2_scan_points.csv',scan_rows); save('B3_adjacent_transitions.csv',pairs)
    for name in anchors:
        scan(name+'_uniform',name,np.ones(12),offsets)
        for j in knots: scan(f'{name}_knot_{j+1:02d}',name,np.eye(12)[j],ko)
    # Predeclared refinement rule: largest adjacent objective change, not cherry-picked.
    for name in anchors:
        p=max((r for r in pairs if r['scan']==name+'_uniform'),key=lambda r:r['abs_delta_J'])
        scan(name+'_uniform_refined',name,np.ones(12),np.linspace(p['left_m'],p['right_m'],21 if not SMOKE else 3))
    assoc=[]
    for label in scans:
        rr=[r for r in pairs if r['scan']==label]
        for m,d in [(True,True),(True,False),(False,True),(False,False)]:
            vv=[r['abs_delta_J_per_m'] for r in rr if (r['mouth_changed_steps']>0)==m and (r['dry_changed_cells_steps']>0)==d]
            assoc.append(dict(scan=label,mouth_changed=m,dry_changed=d,n_pairs=len(vv),median_abs_delta_J_per_m=float(np.median(vv)) if vv else None,max_abs_delta_J_per_m=max(vv) if vv else None))
    save('B3_transition_summary.csv',assoc)
    # FD comparisons at both anchors, all 12 columns, held-out directions.
    fd=[]; cols=[]; rng=np.random.default_rng(SEED+1); dirs=rng.normal(size=(4,12)); dirs/=np.linalg.norm(dirs,axis=1,keepdims=True); validation=np.vstack([.1*dirs,.5*dirs])
    for name,a in anchors.items():
        e=a['e']; p=a['pred']; matrices={}; actual=np.stack([(inv.forward(e+d)-p)/sigma for d in validation])
        for h in steps:
            plus=np.column_stack([(inv.forward(e+h*v)-p)/(h*sigma) for v in np.eye(12)])
            minus=np.column_stack([(p-inv.forward(e-h*v))/(h*sigma) for v in np.eye(12)])
            matrices[h]=(plus,minus,(plus+minus)/2)
        ref=matrices[3.][0]
        for h,(p,m,c) in matrices.items():
            for j in range(12): cols.append(dict(anchor=name,step_m=h,knot=j+1,forward_norm=float(np.linalg.norm(p[:,j])),backward_norm=float(np.linalg.norm(m[:,j])),central_norm=float(np.linalg.norm(c[:,j])),difference_norm=float(np.linalg.norm(p[:,j]-m[:,j]))))
            for scheme,G in [('forward',p),('backward',m),('central',c)]:
                error=np.linalg.norm(actual-validation@G.T,axis=1)/np.maximum(np.linalg.norm(actual,axis=1),1e-30)
                fd.append(dict(anchor=name,step_m=h,scheme=scheme,norm=float(np.linalg.norm(G)),relative_difference_from_original_3m=float(np.linalg.norm(G-ref)/max(np.linalg.norm(ref),1e-30)),forward_backward_relative=float(np.linalg.norm(p-m)/max(np.linalg.norm(c),1e-30)),normal_matrix_condition=float(np.linalg.cond(G.T@G+LAM*inv.R_MAT)),validation_relative_error_0p1m=float(np.median(error[:4])),validation_relative_error_0p5m=float(np.median(error[4:]))))
        np.savez_compressed(out/f'B4_jacobians_{name}.npz',steps=steps,forward=np.stack([matrices[h][0] for h in steps]),backward=np.stack([matrices[h][1] for h in steps]),central=np.stack([matrices[h][2] for h in steps]),validation_directions=validation,validation_actual=actual)
        save('B4_jacobian_summary.csv',fd); save('B4_jacobian_columns.csv',cols); log('FD finished '+name)
    # B5 original GN, blind starts; use the same solver and stopping rules as A.
    gn=[]; histories={}
    for label,e0 in starts:
        solver=inv.Inversion(obs,sigma,LAM,tag=label); messages=[]; previous=inv.log
        def capture(s): messages.append(str(s)); log(s)
        inv.log=capture; calls=inv.FORWARD_STATS['calls']; log('GN start '+label)
        try: result=solver.solve(e0.copy(),maxiter=1 if SMOKE else MAXITER)
        finally: inv.log=previous
        ncall=inv.FORWARD_STATS['calls']-calls; h=np.asarray(solver.history); accepted=len(h)-1
        rel=float((h[-2,1]-h[-1,1])/max(abs(h[-2,1]),1e-30)) if accepted else None
        reason='stalled_no_accepted_step' if any('GN stalled' in x for x in messages) else ('relative_objective_decrease_below_1e-5' if rel is not None and rel<1e-5 else ('iteration_limit' if result.nit>=(1 if SMOKE else MAXITER) else 'unclassified'))
        pred=inv.forward(result.x); m,r,j=obj(result.x,pred)
        gn.append(dict(case=label,initial_J=float(h[0,1]),initial_rmse_m=rmse(e0),final_J=j,final_misfit=m,final_reg=r,final_rmse_m=rmse(result.x),attempted_iterations=int(result.nit),accepted_iterations=accepted,solver_forward_calls=ncall,runtime_s=float(result.runtime),original_success=bool(result.success),stop_reason=reason,last_relative_decrease=rel,objective_recheck_delta=j-float(result.fun)))
        histories[label]=h; np.savez_compressed(out/f'B5_{label}.npz',e_initial=e0,e_final=result.x,history=h,history_calls_relative=h[:,0]-calls,predicted=pred,normalized_residual=(pred-obs)/sigma)
        save('B5_multistart.csv',gn); log(f'GN end {label}: J={j:.6f}, RMSE={rmse(result.x):.6f}, {reason}')
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for name in anchors:
        grid,y=scans[name+'_uniform']; ax[0,0].plot(grid,y,marker='.',label=name)
        rr=[r for r in pairs if r['scan']==name+'_uniform']; x=[(r['left_m']+r['right_m'])/2 for r in rr]
        ax[0,1].plot(x,[r['mouth_changed_steps'] for r in rr],label=name); ax[1,0].plot(x,[r['abs_delta_J'] for r in rr],label=name)
        grid,y=scans[name+'_uniform_refined']; ax[1,1].plot(grid,y,marker='.',label=name)
    for a,t,y in zip(ax.flat,['(a) Uniform offset profiles','(b) River-mouth transitions','(c) Adjacent objective changes','(d) Refined intervals'],['Total objective J','Changed time steps','Absolute change in J','Total objective J']): a.set(title=t,xlabel='Uniform offset (m)',ylabel=y); a.legend()
    for ext in ('png','pdf'): fig.savefig(out/f'B_landscape.{ext}')
    plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for name in anchors:
        for j in knots:
            x,y=scans[f'{name}_knot_{j+1:02d}']; ax[0,0].plot(x,y,label=f'{name}, knot {j+1}')
        rr=[r for r in fd if r['anchor']==name and r['scheme']=='forward']; ax[0,1].plot([r['step_m'] for r in rr],[r['forward_backward_relative'] for r in rr],marker='o',label=name)
        for scheme in ('forward','central'):
            rr=[r for r in fd if r['anchor']==name and r['scheme']==scheme]; ax[1,0].plot([r['step_m'] for r in rr],[r['validation_relative_error_0p1m'] for r in rr],marker='o',label=f'{name}, {scheme}')
    for label,h in histories.items(): ax[1,1].plot(h[:,0]-h[0,0],h[:,1],label=label)
    ax[1,1].axhline(anchors['truth']['J'],color='black',ls='--',label='Feasible truth J')
    ax[0,0].set(title='(a) Single-knot profiles',xlabel='Knot offset (m)',ylabel='Total objective J'); ax[0,1].set(title='(b) FD directional disagreement',xlabel='FD step (m)',ylabel='Relative difference',xscale='log'); ax[1,0].set(title='(c) Local linearization error',xlabel='FD step (m)',ylabel='Median relative prediction error',xscale='log'); ax[1,1].set(title='(d) Blind multi-start GN',xlabel='Forward calls after initial evaluation',ylabel='Total objective J',yscale='log')
    for a in ax.flat: a.legend(fontsize=7)
    for ext in ('png','pdf'): fig.savefig(out/f'B_fd_multistart.{ext}')
    plt.close(fig)
    summary=dict(mode='smoke' if SMOKE else 'full',instrumentation_pass=True,truth_J=anchors['truth']['J'],archive_J=anchors['archive']['J'],scan_points=len(scan_rows),adjacent_pairs=len(pairs),mouth_change_pairs=sum(r['mouth_changed_steps']>0 for r in pairs),blind_starts=len(gn),best_blind_J=min(r['final_J'] for r in gn),best_blind_case=min(gn,key=lambda r:r['final_J'])['case'],total_forward_calls=inv.FORWARD_STATS['calls'],note='Directional scans and transition associations do not establish causation or global optimality.')
    js('B_summary.json',summary); log('Completed '+str(summary))

if __name__=='__main__': main()
