"""Experiment C (v2): reuse pilot results and validate model/solver changes.
Run next to inversion.py, sedapp_py.py and original checkpoints. No overwrite.
"""
import sys, time, json, csv, inspect, hashlib, contextlib, io, platform, shutil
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
SMOKE=False
LAM=.001
SEED=20261130
N=12
LO,HI=-100.,100.

def main():
    out=WORK/'revision_results'/'experiment_C'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    def log(s):
        s=f'[{time.strftime("%H:%M:%S")}] {s}'; print(s,flush=True)
        with (out/'run_log.txt').open('a',encoding='utf-8') as f:f.write(s+'\n')
    def js(name,d): (out/name).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
    def save(name,rows):
        if rows:
            with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    assert Path(inv.__file__).resolve()==WORK/'inversion.py'
    assert Path(sed.__file__).resolve()==WORK/'sedapp_py.py'
    assert (inv.N_KNOT,inv.N_DATA,inv.NX,inv.K,inv.SEED,inv.FD_EPS)==(12,400,120,50,42,3.)
    assert (inv.L,inv.DT,inv.T1)==(15000.,4.,200.)
    with np.load(WORK/'checkpoints/truth.npz') as f:clean=f['d_clean'].copy()
    with np.load(WORK/'checkpoints/lam_0.001.npz') as f:archive=f['e_opt'].copy();oldJ=float(f['J'])
    truth=inv.E_TRUE_KNOTS.copy();rng=np.random.default_rng(42)
    rng.normal(0,.01*np.std(clean),inv.N_DATA)
    sigma=float(.03*np.std(clean));noise=rng.normal(0,sigma,inv.N_DATA);obs=clean+noise
    def parts(e,p,d,s):
        m=float(.5*np.sum(((p-d)/s)**2));r=float(.5*LAM*(e@inv.R_MAT@e));return m,r,m+r
    p0=inv.forward(truth);pa=inv.forward(archive)
    if not np.allclose(p0,clean,atol=1e-8,rtol=0) or not np.isclose(parts(archive,pa,obs,sigma)[2],oldJ,rtol=1e-8):raise RuntimeError('A/B reference mismatch')
    truthJ=parts(truth,p0,obs,sigma)[2]
    # Truncate only time loop, NOT t1 or subsidence rate.
    run_src=inspect.getsource(sed.run_sedapp);marker='    for i in range(k):'
    if run_src.count(marker)!=1:raise RuntimeError('Unexpected time loop')
    state={'limit':50};records=[]
    def capture(i,z,mouth,dry):records.append((int(i),z.copy(),float(mouth),dry.copy()))
    def source_crossing(x,z,sl):
        # Candidate source-connected first dry-to-wet crossing, not physical calibration.
        if z[0]<=sl:return 0.
        ids=np.flatnonzero((z[:-1]>sl)&(z[1:]<=sl))
        if not len(ids):return float(inv.L)
        j=int(ids[0]);return float(x[j]+(x[j+1]-x[j])*(sl-z[j])/(z[j+1]-z[j]))
    dual_src=inspect.getsource(sed.dual_litho_chenji)
    old='    hekou_x = x_value[np.argmin(np.abs(z_int - sl_series[i_step]))]'
    if dual_src.count(old)!=1:raise RuntimeError('Unexpected river-mouth implementation')
    runners={}
    for mode in ('original','source_crossing'):
        replacement=old if mode=='original' else '    hekou_x = _cross(x_value, z_int, sl_series[i_step])'
        ns=dict(sed.dual_litho_chenji.__globals__,_capture=capture,_cross=source_crossing)
        exec(compile(dual_src.replace(old,replacement+'\n    _capture(i_step, z_int, hekou_x, wd==0)'),'<C_dual_'+mode+'>','exec'),ns)
        env=dict(sed.run_sedapp.__globals__,_state=state,dual_litho_chenji=ns['dual_litho_chenji'])
        exec(compile(run_src.replace(marker,'    for i in range(min(k, _state["limit"])):'),'<C_prefix_'+mode+'>','exec'),env)
        runners[mode]=env['run_sedapp']
    counts={m:[0,0] for m in runners}
    def forward(e,mode='original',limit=50,trace=False):
        e=np.asarray(e,float);assert e.shape==(N,) and np.all(np.isfinite(e))
        state['limit']=int(limit);records.clear();p=dict(inv.BASE_PARAMS);p['sl_series']=inv.knots_to_sl(e)
        with contextlib.redirect_stdout(io.StringIO()):r=runners[mode](p)
        counts[mode][0]+=1;counts[mode][1]+=int(limit)
        if [x[0] for x in records]!=list(range(limit)):raise RuntimeError('Prefix recording mismatch')
        pred=r['wd_matrix'][inv.IW,:limit].copy()
        if not np.all(np.isfinite(pred)):raise RuntimeError('Nonfinite prediction')
        return (pred,np.stack([x[1] for x in records]),np.array([x[2] for x in records]),np.stack([x[3] for x in records])) if trace else pred
    ends=np.searchsorted(inv.TIME,inv.KNOT_T+1e-9,side='right')
    assert ends[0]==1 and ends[-1]==50 and np.all(np.diff(ends)>0)
    checks=[]
    for name,e,ref in [('truth',truth,p0),('archive',archive,pa),('zero',np.zeros(N),inv.forward(np.zeros(N)))]:
        full=forward(e).ravel();err=float(np.max(abs(full-ref)))
        for j,n in enumerate(ends):
            other=e.copy();other[j+1:]=np.clip(other[j+1:]+17,LO,HI)
            got=forward(other,limit=int(n));diff=float(np.max(abs(got-ref.reshape(8,50)[:,:n])))
            checks.append(dict(anchor=name,knot=j+1,steps=int(n),full_max_error=err,prefix_future_change_max_error=diff))
    save('C0_prefix_checks.csv',checks)
    if max(max(x['full_max_error'],x['prefix_future_change_max_error']) for x in checks)>1e-8:raise RuntimeError('Prefix equivalence failed')
    log(f'C0 passed: truth J={truthJ:.8f}; archive J={oldJ:.8f}')
    starts=[('zero',np.zeros(N)),('constant_minus20',np.full(N,-20.)),('constant_plus20',np.full(N,20.))]
    rng=np.random.default_rng(SEED)
    for i in range(6):starts.append((f'random_smooth_{i+1:02d}',np.interp(inv.KNOT_T,np.linspace(inv.KNOT_T[0],inv.KNOT_T[-1],4),rng.uniform(-40,40,4))))
    # v2 deliberately reuses completed pilot runs, after strict provenance checks.
    # Set exact prior directories here if several full runs exist.
    hashes={n:hashlib.sha256((WORK/n).read_bytes()).hexdigest() for n in ('inversion.py','sedapp_py.py','checkpoints/truth.npz','checkpoints/lam_0.001.npz')}
    def prior(kind, required, script_hash):
        root=WORK/'revision_results'/kind
        candidates=[]
        for p in sorted(root.glob('*/manifest.json'),reverse=True):
            try:
                m=json.loads(p.read_text(encoding='utf-8-sig'))
                if m.get('mode')!='full' or m.get('lambda_value')!=LAM or any(m.get('hashes',{}).get(k)!=v for k,v in hashes.items()):continue
                if script_hash not in m['hashes'].values():continue
                if all((p.parent/n).is_file() for n in required):candidates.append(p.parent)
            except (ValueError,OSError,KeyError):continue
        if not candidates:raise RuntimeError(f'No compatible completed {kind} pilot directory under {root}. Keep the original results in their original directory structure.')
        return candidates[0]
    B=prior('experiment_B',['B_summary.json','B_inputs.npz','B5_multistart.csv'], '8ae116f550d1b8130eaa8b20908c93a8b6bce47387bef4c48d5936ec80a6fc06')
    C=prior('experiment_C',['C_summary.json','C_inputs.npz','C_results.csv','C1_kernel_profiles.csv','C1_kernel_transitions.csv'], 'b2352c0925c3ca18eccc60eeba1f119173c17a291b472d1f9929e8dcb0cad5d0')
    def readcsv(p):
        with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    def same(a,b,label):
        if not np.allclose(a,b,rtol=1e-10,atol=1e-8):raise RuntimeError('Prior data mismatch: '+label)
    alt_clean=forward(truth,'source_crossing').ravel();alt_sigma=float(.03*np.std(alt_clean));alt_obs=alt_clean+alt_sigma*(noise/sigma)
    for folder,name in [(B,'B_inputs.npz'),(C,'C_inputs.npz')]:
        with np.load(folder/name) as f:
            for key,value in [('truth',truth),('archive',archive),('clean',clean),('obs',obs),('sigma',sigma),('time',inv.TIME),('knot_t',inv.KNOT_T)]:same(f[key],value,str(folder)+key)
            if folder==C:
                for key,value in [('alt_clean',alt_clean),('alt_obs',alt_obs),('alt_sigma',alt_sigma)]:same(f[key],value,key)
    log(f'Compatible pilot B: {B}; pilot C: {C}')
    for n in ('C1_kernel_profiles.csv','C1_kernel_transitions.csv','C2_beam_stages.csv'):
        shutil.copy2(C/n,out/('reused_'+n))
    shutil.copy2(C/'C_results.csv',out/'reused_C_results.csv');shutil.copy2(B/'B5_multistart.csv',out/'reused_B5_multistart.csv')
    js('manifest.json',dict(version=2,mode='smoke' if SMOKE else 'full',python=sys.version,executable=sys.executable,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),lambda_value=LAM,sigma=sigma,alt_sigma=alt_sigma,seed=SEED,noise_seed=42,hashes=hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),prior_B=str(B),prior_C=str(C),prior_manifests={str(p):hashlib.sha256((p/'manifest.json').read_bytes()).hexdigest() for p in (B,C)},starts={k:v.tolist() for k,v in starts},gn_maxiter=14,fd_steps=[.05,.1,.25,.5,1.,2.,3.],continuation_budget=600,notes='Same nine starts, original 3 m forward difference and original GN settings. Candidate kernel is not geologically validated. Cross-kernel fits are separate. No global certificate. Truth used only for data, diagnostics, scoring.'))
    np.savez_compressed(out/'C_inputs.npz',truth=truth,archive=archive,clean=clean,obs=obs,sigma=sigma,alt_clean=alt_clean,alt_obs=alt_obs,alt_sigma=alt_sigma,time=inv.TIME,knot_t=inv.KNOT_T,noise_standardized=noise/sigma)
    rows=[];curves={};preds={}
    def data_for(label):return (obs,sigma) if label=='original' else (alt_obs,alt_sigma)
    def record(case,mode,data,e,method,origin,reason,calls,steps,seconds,initial=None,h=None,e0=None,accepted=None,attempted=None,verify=None):
        d,s=data_for(data);p=forward(e,mode).ravel();m,r,j=parts(e,p,d,s)
        original_recheck=None
        if mode=='original':
            direct=inv.forward(e); original_recheck=float(np.max(abs(direct-p)))
            same(direct,p,case+' uninstrumented prediction')
        if verify is not None:same(j,verify,case+' objective')
        row=dict(case=case,kernel=mode,data=data,method=method,origin=origin,initial_J=initial,final_misfit=m,final_reg=r,final_J=j,rmse_m=float(np.sqrt(np.mean((e-truth)**2))),forward_calls=calls,simulated_steps=steps,full_run_equivalent_steps=steps/50,search_runtime_s=seconds,stop_reason=reason,accepted_iterations=accepted,attempted_iterations=attempted,normalized_residual_rms=float(np.sqrt(np.mean(((p-d)/s)**2))),original_recheck_max_error=original_recheck)
        rows.append(row);curves[case]=e.copy();preds[case]=p
        np.savez_compressed(out/(case+'.npz'),e_final=e,predicted=p,normalized_residual=(p-d)/s,history=np.asarray(h if h is not None else [],float),e_initial=np.asarray(e0 if e0 is not None else [],float))
        save('C_results.csv',rows);log(f'{case}: J={j:.6f}, RMSE={row["rmse_m"]:.6f}, {reason}')
        return row
    # Reuse and re-evaluate every prior C final curve, never select by RMSE.
    for r in readcsv(C/'C_results.csv'):
        name=r['case'];mode=r['kernel'];data='original' if mode=='original' else 'matched_alternative'
        with np.load(C/(name+'.npz')) as f:e=f['e_final'].copy();h=f['history'].copy()
        record('pilot_'+name,mode,data,e,'pattern' if name.startswith('pattern') else 'beam' if not name.endswith('polished') else 'beam_polish_stage','reused_C',r['stop_reason'],int(r['forward_calls']),int(r['simulated_steps']),float(r['search_runtime_s']),float(r['initial_J']) if r['initial_J'] else None,h,verify=float(r['final_J']))
    b_rows=readcsv(B/'B5_multistart.csv');b_cases=[]
    b_manifest=json.loads((B/'manifest.json').read_text(encoding='utf-8-sig'))
    for name,e0 in starts[1:]:same(b_manifest['blind_starts'][name],e0,'B start '+name)
    for r in b_rows:
        name=r['case'];n=int(r['solver_forward_calls'])
        with np.load(B/('B5_'+name+'.npz')) as f:e=f['e_final'].copy();h=f['history_calls_relative'].copy();history=f['history'].copy();e0=f['e_initial'].copy()
        same(e0,dict(starts)[name],name+' initial')
        b_cases.append(record('original_gn_'+name,'original','original',e,'GN','reused_B',r['stop_reason'],n,n*50,float(r['runtime_s']),float(r['initial_J']),history,e0,int(r['accepted_iterations']),int(r['attempted_iterations']),float(r['final_J'])))
    # Re-run zero-start GN to obtain a directly paired baseline and accurate cost.
    def gn(case,e0,mode,data,maxiter=14):
        d,s=data_for(data);solver=inv.Inversion(d,s,LAM,tag=case);messages=[];old_forward=inv.forward;old_log=inv.log;before=inv.FORWARD_STATS['calls'];begin=np.array(counts[mode]);t=time.perf_counter()
        def proxy(e,keep_full=False):
            if keep_full:raise RuntimeError('Unexpected keep_full in GN')
            p=forward(e,mode).ravel();inv.FORWARD_STATS['calls']+=1;return p
        def capture(msg):messages.append(str(msg));log(str(msg))
        try:
            inv.forward=proxy;inv.log=capture;result=solver.solve(e0.copy(),maxiter=maxiter)
        finally:inv.forward=old_forward;inv.log=old_log
        h=np.asarray(solver.history,float);h[:,0]-=before;used=np.array(counts[mode])-begin;accepted=len(h)-1
        rel=(h[-2,1]-h[-1,1])/max(abs(h[-2,1]),1e-30) if accepted else np.inf
        reason='stalled_no_accepted_step' if any('GN stalled' in m for m in messages) else 'relative_objective_decrease_below_1e-5' if rel<1e-5 else 'iteration_limit' if result.nit>=maxiter else 'unclassified'
        return record(case,mode,data,result.x,'GN','new',reason,int(used[0]),int(used[1]),time.perf_counter()-t,float(h[0,1]),h,e0,accepted,int(result.nit),float(result.fun))
    log('C2: original zero-start GN recheck')
    zero=gn('original_gn_zero',np.zeros(N),'original','original',1 if SMOKE else 14)
    if not SMOKE:same(zero['final_J'],oldJ,'original GN zero')
    # C3: paired finite-difference diagnostics, same directions and anchors.
    fd=[];rngfd=np.random.default_rng(SEED+1);directions=rngfd.normal(size=(4,N));directions/=np.sqrt(np.mean(directions**2,axis=1))[:,None]
    for anchor,e in [('truth',truth),('archive',archive)]:
        for mode in runners:
            p=forward(e,mode).ravel();deltas={(a,i):forward(e+a*v,mode).ravel()-p for a in (.1,.5) for i,v in enumerate(directions)}
            for step in ([.5,3.] if SMOKE else [.05,.1,.25,.5,1.,2.,3.]):
                plus=np.column_stack([(forward(e+step*v,mode).ravel()-p)/step for v in np.eye(N)])
                minus=np.column_stack([(p-forward(e-step*v,mode).ravel())/step for v in np.eye(N)])
                mismatch=float(np.linalg.norm(plus-minus)/max(np.linalg.norm((plus+minus)/2),1e-30))
                for scheme,G in [('forward',plus),('backward',minus),('central',(plus+minus)/2)]:
                    errors={a:[float(np.linalg.norm(G@(a*v)-deltas[a,i])/max(np.linalg.norm(deltas[a,i]),1e-30)) for i,v in enumerate(directions)] for a in (.1,.5)}
                    fd.append(dict(anchor=anchor,kernel=mode,step_m=step,scheme=scheme,forward_backward_relative_difference=mismatch,prediction_error_median_0p1=float(np.median(errors[.1])),prediction_error_median_0p5=float(np.median(errors[.5])),prediction_error_max_0p1=max(errors[.1]),prediction_error_max_0p5=max(errors[.5])))
                    np.savez_compressed(out/f'C3_fd_{anchor}_{mode}_{step:g}_{scheme}.npz',G=G,directions=directions,error_0p1=errors[.1],error_0p5=errors[.5])
                save('C3_fd_comparison.csv',fd)
            log('C3 FD done: '+anchor+' '+mode)
    # C4: same nine starts as original, not selected using truth.
    alt_runs=[]
    for name,e0 in (starts[:1] if SMOKE else starts):
        alt_runs.append(gn('alt_gn_'+name,e0,'source_crossing','matched_alternative',1 if SMOKE else 14))
    # C2 continuation: restart original GN, then objective-only multiscale polling.
    best_b=min(b_cases,key=lambda r:r['final_J']);start_b=curves[best_b['case']]
    restart=gn('original_bestB_gn_restart',start_b,'original','original',1 if SMOKE else 14)
    # Include paired-coordinate and fixed random directions to avoid only axis searches.
    def poll(case,e0,mode,data,budget):
        d,s=data_for(data);begin=np.array(counts[mode]);t=time.perf_counter();e=e0.copy();j=parts(e,forward(e,mode).ravel(),d,s)[2];initial=j;hist=[(1,j)];scale=2.;reason='evaluation_budget';rngp=np.random.default_rng(SEED+2)
        eye=np.eye(N);dirs=np.vstack([eye,np.ones((1,N)),eye[:-1]+eye[1:],eye[:-1]-eye[1:],rngp.choice([-1.,1.],size=(6,N))]);dirs/=np.max(abs(dirs),axis=1)[:,None]
        while counts[mode][0]-begin[0]<budget:
            best=j;chosen=None;complete=True
            for v in dirs:
                for sign in (-1,1):
                    if counts[mode][0]-begin[0]>=budget:complete=False;break
                    q=np.clip(e+sign*scale*v,LO,HI)
                    if np.array_equal(q,e):continue
                    val=parts(q,forward(q,mode).ravel(),d,s)[2]
                    if val<best:best=val;chosen=q
                if not complete:break
            if chosen is not None:e,j=chosen,best
            elif complete:scale*=.5
            hist.append((int(counts[mode][0]-begin[0]),j))
            if scale<.015625:reason='poll_scale_limit';break
            if not complete:break
        used=np.array(counts[mode])-begin
        return record(case,mode,data,e,'multiscale_poll','new',reason,int(used[0]),int(used[1]),time.perf_counter()-t,initial,hist,e0,verify=j)
    poll('original_bestB_continuation',curves[restart['case']],'original','original',25 if SMOKE else 600)
    alt_pilot=min((r for r in rows if r['origin']=='reused_C' and r['kernel']=='source_crossing'),key=lambda r:r['final_J'])
    gn('alt_beam_gn_refine',curves[alt_pilot['case']],'source_crossing','matched_alternative',1 if SMOKE else 14)
    # Cross-kernel validation on original observations: use zero and original-data
    # solution only, NOT a curve estimated using alternative synthetic observations.
    gn('cross_alt_on_original_zero',np.zeros(N),'source_crossing','original',1 if SMOKE else 14)
    cross=gn('cross_alt_on_original_bestB',start_b,'source_crossing','original',1 if SMOKE else 14)
    poll('cross_alt_on_original_refine',curves[cross['case']],'source_crossing','original',25 if SMOKE else 360)
    # Compare forward model outputs at known truth (diagnostic, not inversion).
    cross_rows=[]
    for mode in runners:
        for data in ('original','matched_alternative'):
            d,s=data_for(data);p=forward(truth,mode).ravel();m,r,j=parts(truth,p,d,s);cross_rows.append(dict(kernel=mode,data=data,truth_misfit=m,truth_J=j))
    save('C4_cross_truth_reference.csv',cross_rows)
    # C5: report separately by kernel and observation set. Never pool unlike J values.
    groups={}
    for r in rows:groups.setdefault(r['kernel']+'__'+r['data'],[]).append(r)
    best={k:min(v,key=lambda r:r['final_J']) for k,v in groups.items()}
    paired=[]
    for name,_ in (starts[:1] if SMOKE else starts):
        a=next(r for r in rows if r['case']=='original_gn_'+name);b=next(r for r in rows if r['case']=='alt_gn_'+name)
        paired.append(dict(start=name,original_J=a['final_J'],alternative_J=b['final_J'],original_rmse_m=a['rmse_m'],alternative_rmse_m=b['rmse_m'],original_calls=a['forward_calls'],alternative_calls=b['forward_calls'],original_stop=a['stop_reason'],alternative_stop=b['stop_reason']))
    save('C5_paired_GN.csv',paired)
    # Costs for multi-stage methods: stored stage costs are incremental, not totals.
    cost=[]
    chains=[('original_bestB_continuation',[best_b['case'],restart['case'],'original_bestB_continuation']),('alt_beam_gn_refine',['pilot_alt_beam_4','pilot_alt_beam_4_polished','alt_beam_gn_refine']),('pilot_original_beam_8_polished',['pilot_original_beam_8','pilot_original_beam_8_polished']),('pilot_alt_beam_4_polished',['pilot_alt_beam_4','pilot_alt_beam_4_polished']),('cross_alt_on_original_refine',[best_b['case'],cross['case'],'cross_alt_on_original_refine'])]
    lookup={r['case']:r for r in rows}
    for label,chain in chains:
        rr=[lookup[k] for k in chain];cost.append(dict(case=label,stages=' + '.join(chain),total_forward_calls=sum(r['forward_calls'] for r in rr),total_simulated_steps=sum(r['simulated_steps'] for r in rr),total_search_runtime_s=sum(r['search_runtime_s'] for r in rr),note='Selected B start cost excludes other B starts; full selection cost is larger. Stage costs exclude final audit calls; runtime across runs is descriptive.'))
    # Selection cost includes all eight B starts, not just the chosen one.
    for label,chain in [('original_bestB_continuation_all_B_selection',[r['case'] for r in b_cases]+[restart['case'],'original_bestB_continuation']),('cross_alt_on_original_refine_all_B_selection',[r['case'] for r in b_cases]+[cross['case'],'cross_alt_on_original_refine'])]:
        rr=[lookup[k] for k in chain];cost.append(dict(case=label,stages=' + '.join(chain),total_forward_calls=sum(r['forward_calls'] for r in rr),total_simulated_steps=sum(r['simulated_steps'] for r in rr),total_search_runtime_s=sum(r['search_runtime_s'] for r in rr),note='Includes all eight B selection runs; excludes audit calls.'))
    save('C5_chain_costs.csv',cost)
    js('C_summary.json',dict(version=2,mode='smoke' if SMOKE else 'full',best_by_kernel_and_data=best,original_truth_J=truthJ,archive_J=oldJ,alternative_truth_J=parts(truth,alt_clean,alt_obs,alt_sigma)[2],alternative_truth_vs_original_clean_rms=float(np.sqrt(np.mean((alt_clean-clean)**2))),paired_GN=paired,chain_costs=cost,new_forward_counts={k:dict(calls=v[0],steps=v[1]) for k,v in counts.items()},note='No global certificate. All objective comparisons must use the same kernel and observations, or explicitly identify separate matched twins. No physical validation of modified river-mouth rule.'))
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    x=np.arange(len(paired));labels=[r['start'].replace('random_smooth_','R').replace('constant_','') for r in paired]
    ax[0,0].bar(x-.19,[r['original_J'] for r in paired],.38,label='Original twin');ax[0,0].bar(x+.19,[r['alternative_J'] for r in paired],.38,label='Modified twin');ax[0,0].set(yscale='log',ylabel='Final objective J',title='(a) Paired GN starts');ax[0,0].set_xticks(x,labels,rotation=45,ha='right');ax[0,0].legend(fontsize=8);ax[0,0].axhline(truthJ,color='gray',ls='--')
    for mode in runners:
        rr=[r for r in fd if r['anchor']=='truth' and r['kernel']==mode and r['scheme']=='forward'];ax[0,1].plot([r['step_m'] for r in rr],[r['forward_backward_relative_difference'] for r in rr],'o-',label=mode)
    ax[0,1].set(xscale='log',xlabel='FD step (m)',ylabel='Relative FD disagreement',title='(b) Sensitivity diagnostic');ax[0,1].legend(fontsize=8)
    for a,key,title in [(ax[1,0],'original__original','(c) Original matched twin'),(ax[1,1],'source_crossing__matched_alternative','(d) Modified matched twin')]:
        r=best[key];a.plot(inv.KNOT_T,truth,'k--',label='Generating truth');a.plot(inv.KNOT_T,curves[r['case']],label='Lowest J among tested runs');a.set(xlabel='Time (Ma)',ylabel='Sea level (m)',title=title);a.legend(fontsize=8)
    for ext in ('png','pdf'):fig.savefig(out/f'C_validation.{ext}',dpi=300)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for a,(key,r) in zip(axes,best.items()):
        d,s=data_for(r['data']);im=a.imshow(((preds[r['case']]-d)/s).reshape(8,50),aspect='auto',cmap='RdBu_r',vmin=-4,vmax=4);a.set(title=key.replace('__','\n'),xlabel='Time-step index',ylabel='Well index')
    fig.colorbar(im,ax=axes,label='Standardized residual (clipped colors)');fig.savefig(out/'C_residuals.png',dpi=300);plt.close(fig)
    log('C v2 completed. Results saved to '+str(out))

if __name__=='__main__':main()
