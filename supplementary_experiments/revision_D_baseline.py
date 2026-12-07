"""Experiment D: algebraic sea-level reference vs variational inversion.
Run alongside original inversion.py, sedapp_py.py and completed C v2 results.
Oracle elevation is additional information; this is not full geological backstripping.
No original inputs or results are overwritten.
"""
import csv, json, hashlib, inspect, io, contextlib, platform, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import lsq_linear
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
LAM = 0.001
C_RUN = None  # Optional exact C v2 time-stamped directory name; default latest compatible full run.

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def check(a,b,label,atol=1e-8):
    if np.shape(a)!=np.shape(b) or not np.allclose(a,b,atol=atol,rtol=1e-9):
        raise RuntimeError('Consistency check failed: '+label)

def main():
    import inversion as inv
    import sedapp_py as sed
    assert Path(inv.__file__).resolve()==WORK/'inversion.py'
    assert Path(sed.__file__).resolve()==WORK/'sedapp_py.py'
    assert (inv.N_KNOT,inv.N_DATA,inv.NX,inv.K,inv.SEED)==(12,400,120,50,42)
    hashes={n:sha(WORK/n) for n in ('inversion.py','sedapp_py.py','checkpoints/truth.npz','checkpoints/lam_0.001.npz')}
    root=WORK/'revision_results'/'experiment_C'
    candidates=[root/C_RUN] if C_RUN else sorted([p.parent for p in root.glob('*/manifest.json')],reverse=True)
    C=None
    for p in candidates:
        m=json.loads((p/'manifest.json').read_text(encoding='utf-8-sig'))
        if m.get('version')==2 and m.get('mode')=='full' and m.get('lambda_value')==LAM and m.get('hashes')==hashes and all((p/n).is_file() for n in ('C_inputs.npz','C_summary.json','C_results.csv','original_bestB_continuation.npz','alt_gn_zero.npz')):
            C=p;break
    if C is None:raise RuntimeError('No compatible full Experiment C v2 result found; preserve its time-stamped directory under revision_results/experiment_C.')
    out=WORK/'revision_results'/'experiment_D'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    def log(s):
        print(s,flush=True)
        with (out/'run_log.txt').open('a',encoding='utf-8') as f:f.write(str(s)+'\n')
    def save(n,rows):
        with (out/n).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def js(n,d): (out/n).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
    log('Using C v2: '+str(C))
    with np.load(C/'C_inputs.npz',allow_pickle=False) as f: inp={k:f[k].copy() for k in f.files}
    with np.load(WORK/'checkpoints/truth.npz',allow_pickle=False) as f: clean=f['d_clean'].copy()
    with np.load(WORK/'checkpoints/lam_0.001.npz',allow_pickle=False) as f: archive=f['e_opt'].copy();oldJ=float(f['J'])
    truth=inv.E_TRUE_KNOTS.copy()
    rng=np.random.default_rng(42);rng.normal(0,.01*np.std(clean),inv.N_DATA)
    sigma=float(.03*np.std(clean));noise=rng.normal(0,sigma,inv.N_DATA);obs=clean+noise
    for k,v in [('truth',truth),('archive',archive),('clean',clean),('obs',obs),('sigma',sigma),('time',inv.TIME),('knot_t',inv.KNOT_T)]:check(inp[k],v,k)
    # Exactly the same candidate river-mouth rule as Experiment C v2.
    def source_crossing(x,z,sl):
        if z[0]<=sl:return 0.
        ids=np.flatnonzero((z[:-1]>sl)&(z[1:]<=sl))
        if not len(ids):return float(inv.L)
        j=int(ids[0]);return float(x[j]+(x[j+1]-x[j])*(sl-z[j])/(z[j+1]-z[j]))
    # A wrapper copies the pre-deposition elevation before the original step executes.
    # No in-place mutation of original module functions or state.
    dual_src=inspect.getsource(sed.dual_litho_chenji)
    old='    hekou_x = x_value[np.argmin(np.abs(z_int - sl_series[i_step]))]'
    if dual_src.count(old)!=1:raise RuntimeError('Unexpected Sedapp river-mouth implementation')
    ns=dict(sed.dual_litho_chenji.__globals__,_cross=source_crossing)
    exec(compile(dual_src.replace(old,'    hekou_x = _cross(x_value, z_int, sl_series[i_step])'),'<D_candidate>','exec'),ns)
    records=[];runners={}
    def wrap(fn):
        def capture(m,bc,z,sl_now,sl_series,i_step,*args,**kwargs):
            zz=z.value[1:m.nx+1].copy()
            records.append((int(i_step),zz,float(sl_now)))
            return fn(m,bc,z,sl_now,sl_series,i_step,*args,**kwargs)
        return capture
    for mode,fn in [('original',sed.dual_litho_chenji),('source_crossing',ns['dual_litho_chenji'])]:
        env=dict(sed.run_sedapp.__globals__,dual_litho_chenji=wrap(fn))
        exec(compile(inspect.getsource(sed.run_sedapp),'<D_run_'+mode+'>','exec'),env)
        runners[mode]=env['run_sedapp']
    calls=0
    def forward(e,mode):
        nonlocal calls
        records.clear();p=dict(inv.BASE_PARAMS);p['sl_series']=inv.knots_to_sl(e)
        with contextlib.redirect_stdout(io.StringIO()):r=runners[mode](p)
        calls+=1
        if [x[0] for x in records]!=list(range(inv.K)):raise RuntimeError('Wrong time recording sequence')
        z=np.stack([x[1] for x in records],axis=1)[inv.IW,:]
        sl=np.array([x[2] for x in records]);wd=r['wd_matrix'][inv.IW,:].copy()
        check(sl,inv.knots_to_sl(e),'time alignment')
        check(wd,np.maximum(sl[None,:]-z,0),'pre-deposition identity')
        return wd,z
    datasets={};checks=[]
    for mode,cl,ob,si in [('original',clean,obs,sigma),('source_crossing',inp['alt_clean'],inp['alt_obs'],float(inp['alt_sigma']))]:
        wd,z=forward(truth,mode);check(wd.ravel(),cl,mode+' clean')
        check(ob,cl+si*(noise/sigma),mode+' noise')
        if mode=='original':check(wd.ravel(),inv.forward(truth),'uninstrumented original truth')
        wet=wd>0
        identity=float(np.max(np.abs((z+wd-inv.knots_to_sl(truth)[None,:])[wet])))
        checks.append(dict(kernel=mode,clean_max_error_m=float(np.max(abs(wd.ravel()-cl))),wet_identity_max_error_m=identity,wet_count=int(wet.sum()),dry_count=int((~wet).sum()),times_without_wet=int((wet.sum(axis=0)==0).sum())))
        datasets[mode]=(wd,z,ob.reshape(wd.shape),si)
        log(f'D1 {mode}: {wet.sum()} wet, {(~wet).sum()} dry; identity error {identity:.3g} m')
    save('D1_alignment_checks.csv',checks)
    with (C/'C_results.csv').open(encoding='utf-8-sig',newline='') as f: prior={r['case']:r for r in csv.DictReader(f)}
    H=np.column_stack([inv.knots_to_sl(e) for e in np.eye(inv.N_KNOT)])
    D=np.diff(np.eye(inv.N_KNOT),axis=0)/np.sqrt(np.diff(inv.KNOT_T))[:,None]
    check(D.T@D,inv.R_MAT,'regularizer')
    rows=[];times=[];nodes=[];arrays={};curves={};residuals={}
    def record(mode,case,e,info,fit_mask=None,algebraic_cost=None,rank=None,expected_J=None,stored_pred=None):
        wd,z,ob,si=datasets[mode];p,_=forward(e,mode)
        if mode=='original':check(p.ravel(),inv.forward(e),case+' original uninstrumented')
        if stored_pred is not None:check(p.ravel(),stored_pred.ravel(),case+' archived prediction')
        r=(p-ob)/si;m=float(.5*np.sum(r*r));reg=float(.5*LAM*(e@inv.R_MAT@e));j=m+reg
        if expected_J is not None:check(j,expected_J,case+' J',atol=1e-6)
        rmse=float(np.sqrt(np.mean((e-truth)**2)))
        rows.append(dict(kernel=mode,case=case,information=info,knot_rmse_m=rmse,time_rmse_m=float(np.sqrt(np.mean((H@e-H@truth)**2))),max_knot_error_m=float(np.max(abs(e-truth))),data_misfit=m,weighted_reg=reg,total_J=j,residual_rms=float(np.sqrt(np.mean(r*r))),algebraic_fit_count='' if fit_mask is None else int(fit_mask.sum()),algebraic_rank='' if rank is None else rank,algebraic_objective='' if algebraic_cost is None else algebraic_cost))
        curves[mode,case]=e.copy();residuals[mode,case]=r.copy()
        for i,t in enumerate(inv.KNOT_T):nodes.append(dict(kernel=mode,case=case,knot=i+1,time_ma=float(t),estimate_m=float(e[i]),truth_m=float(truth[i])))
        log(f'{mode} | {case}: knot RMSE={rmse:.6f} m; forward J={j:.6f}')
    for mode,(wd,z,ob,si) in datasets.items():
        # A fixed zero-curve forward run supplies an elevation proxy without oracle information.
        _,z0=forward(np.zeros(inv.N_KNOT),mode)
        wet=wd>0
        record(mode,'truth_reference',truth,'Generating curve; diagnostic only')
        specs=[('oracle_clean',z,wd,wet,'Exact generating pre-deposition elevation and true wet mask; noise-free diagnostic'),
               ('oracle_noisy',z,ob,wet,'Exact generating pre-deposition elevation and true wet mask; noisy water depth'),
               ('oracle_observed_positive',z,ob,ob>0,'Exact generating elevation; observed positive depths only'),
               ('oracle_observed_2sigma',z,ob,ob>2*si,'Exact generating elevation; observed depth > 2 sigma'),
               ('zero_proxy_observed_2sigma',z0,ob,ob>2*si,'Fixed zero-start modeled elevation; observed depth > 2 sigma; not backstripping')]
        for case,zz,depth,mask,info in specs:
            # Retain all noisy values at truly wet cells, including negative noise realizations.
            # Dry cells have inequality information, not the equality e=z+wd.
            y=(zz+depth)[mask];A=np.broadcast_to(H,(len(inv.IW),*H.shape))[mask]
            rank=int(np.linalg.matrix_rank(A))
            if not len(y):raise RuntimeError('No usable algebraic observations: '+case)
            if case=='oracle_clean':
                # No regularizer here: exact identity diagnostic, not a noisy estimator.
                aug=A/si;rhs=y/si
            else:
                aug=np.vstack((A/si,np.sqrt(LAM)*D));rhs=np.r_[y/si,np.zeros(D.shape[0])]
            sol=lsq_linear(aug,rhs,bounds=(-100,100),tol=1e-12)
            if not sol.success:raise RuntimeError('Algebraic solver failed: '+case)
            e=sol.x
            if case=='oracle_clean' and rank==inv.N_KNOT:check(e,truth,mode+' full-rank noiseless algebraic reconstruction')
            record(mode,case,e,info,mask,float(.5*np.sum((aug@e-rhs)**2)),rank)
            for j,t in enumerate(inv.TIME):
                selected=(zz+depth)[mask[:,j],j]
                times.append(dict(kernel=mode,case=case,time_ma=float(t),selected_wells=int(mask[:,j].sum()),true_wet_wells=int(wet[:,j].sum()),selected_true_dry=int((mask[:,j]&~wet[:,j]).sum()),raw_mean_m=float(selected.mean()) if len(selected) else '',fitted_m=float(H[j]@e),truth_m=float(H[j]@truth)))
            arrays[mode+'__'+case+'__mask']=mask
        arrays.update({mode+'__clean':wd,mode+'__obs':ob,mode+'__z_pre_truth':z,mode+'__z_pre_zero':z0,mode+'__sigma':np.asarray(si)})
        if mode=='original':
            record(mode,'archived_GN',archive,'Water depth only; original GN',expected_J=oldJ)
            labels=['original_bestB_continuation']
        else:
            labels=['alt_gn_zero',min((k for k,v in prior.items() if k.startswith('alt_gn_') and v['kernel']==mode and v['data']=='matched_alternative'),key=lambda k:float(prior[k]['final_J']))]
        for label in dict.fromkeys(labels):
            with np.load(C/(label+'.npz'),allow_pickle=False) as f:e=f['e_final'].copy();p=f['predicted'].copy()
            record(mode,label,e,'Water depth only; C v2, selected by objective or specified zero start',expected_J=float(prior[label]['final_J']),stored_pred=p)
    save('D2_comparison.csv',rows);save('D3_time_estimates.csv',times);save('D4_knot_estimates.csv',nodes)
    for (mode,case),e in curves.items():arrays[mode+'__'+case+'__e']=e;arrays[mode+'__'+case+'__residual']=residuals[mode,case]
    np.savez_compressed(out/'D_arrays.npz',truth=truth,time=inv.TIME,knot_t=inv.KNOT_T,**arrays)
    js('manifest.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,lambda_value=LAM,noise_fraction=.03,source_C=str(C),source_C_manifest_sha256=sha(C/'manifest.json'),source_C_inputs_sha256=sha(C/'C_inputs.npz'),source_C_results_sha256=sha(C/'C_results.csv'),hashes=hashes,script_sha256=sha(__file__),notes='Oracle baseline has extra elevation and possibly true wet-mask information. Not full backstripping. Zero proxy is a water-depth-only diagnostic, not an iterative inversion. Matched datasets separate. Clean oracle fit unregularized; noisy fits use bounded regularized linear least squares.'))
    js('D_summary.json',dict(status='complete',alignment=checks,comparison=rows,instrumented_forward_calls=calls,notes='All forward J values use the original nonlinear objective within the corresponding matched kernel. Algebraic objective is different. Oracle is not a fair same-information comparator.'))
    fig,ax=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for i,mode in enumerate(datasets):
        a=ax[i,0];b=ax[i,1];a.plot(inv.KNOT_T,truth,'k-',lw=2,label='Generating curve')
        names=['oracle_noisy','oracle_observed_2sigma','zero_proxy_observed_2sigma','original_bestB_continuation' if mode=='original' else 'alt_gn_zero']
        colors=['#4c8e83','#a78b54','#9a7eae','#4c76a0']
        labels=['Oracle elevation + wet mask','Oracle elevation + observed mask','Zero-elevation proxy','Variational inversion']
        for name,color,label in zip(names,colors,labels):a.plot(inv.KNOT_T,curves[mode,name],marker='o',ms=3,lw=1.3,color=color,label=label)
        a.set(xlabel='Time (Ma)',ylabel='Sea level (m)',title=('Original' if i==0 else 'Modified')+' matched twin');a.legend(fontsize=8)
        rr=[next(r for r in rows if r['kernel']==mode and r['case']==n) for n in names]
        b.barh(np.arange(4),[r['knot_rmse_m'] for r in rr],color=colors);b.set_yticks(np.arange(4),['Oracle wet','Oracle observed','Zero proxy','Variational']);b.invert_yaxis();b.set(xlabel='Knot RMSE (m)',title='Reconstruction error')
        for j,r in enumerate(rr):b.text(r['knot_rmse_m'],j,f" {r['knot_rmse_m']:.3f}",va='center',fontsize=8)
        b.margins(x=.20)
    for ext in ('png','pdf'):fig.savefig(out/f'D_baseline.{ext}',dpi=300)
    plt.close(fig)
    log('Experiment D complete: '+str(out))

if __name__=='__main__':main()
